// SPDX-License-Identifier: MIT
// Direct C++ FFI parity & pinned benchmark harness linking libvllm_rattle.so
// alongside unmodified upstream csrc/cpu/float_convert.hpp.

#include <algorithm>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <pmmintrin.h>
#include <random>
#include <vector>
#include <xmmintrin.h>

#include "float_convert.hpp"
#include "vllm_rattle.h"

static double median(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

__attribute__((noinline))
static void conv_upstream(const uint16_t* __restrict__ inp,
                          float* __restrict__ out, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    out[i] = fp16_to_float(inp[i]);
  }
}

int main() {
  // 1. Exhaustive 65,536-value parity: upstream C++ vs Rattle base vs Rattle opt
  std::vector<uint16_t> all_u16(65536);
  std::vector<uint32_t> batch_base(65536), batch_opt(65536);
  for (uint32_t i = 0; i < 65536; ++i) {
    all_u16[i] = static_cast<uint16_t>(i);
  }
  vllm_fp16_to_f32_batch_base(all_u16.data(), all_u16.size(),
                               batch_base.data(), batch_base.size());
  vllm_fp16_to_f32_batch_opt(all_u16.data(), all_u16.size(),
                              batch_opt.data(), batch_opt.size());

  uint32_t diffs = 0;
  for (uint32_t i = 0; i < 65536; ++i) {
    uint16_t h = static_cast<uint16_t>(i);
    uint32_t cpp = std::bit_cast<uint32_t>(fp16_to_float(h));
    uint32_t rb = vllm_fp16_to_f32_bits_base(h);
    uint32_t ro = vllm_fp16_to_f32_bits_opt(h);
    if (cpp != rb || cpp != ro || cpp != batch_base[i] || cpp != batch_opt[i]) {
      if (diffs < 10) {
        std::printf("DIFF h=0x%04x cpp=0x%08x r_base=0x%08x r_opt=0x%08x bb=0x%08x bo=0x%08x\n",
                    h, cpp, rb, ro, batch_base[i], batch_opt[i]);
      }
      ++diffs;
    }
  }
  if (diffs != 0) {
    std::printf("FAIL: %u diffs across 65536 uint16_t inputs\n", diffs);
    return 1;
  }
  std::printf("PASS: 65536/65536 exact 0-bit diff (C++ == rattle_base == rattle_opt == batch_base == batch_opt)\n");

  // 2. Rounding-mode + FTZ/DAZ check for C++ fp16_to_float vs rattle_opt
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
  int modes[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
  for (int m : modes) {
    std::fesetround(m);
    for (uint32_t i = 0; i < 65536; ++i) {
      uint16_t h = static_cast<uint16_t>(i);
      uint32_t cpp = std::bit_cast<uint32_t>(fp16_to_float(h));
      if (cpp != batch_opt[i]) {
        std::printf("FAIL mode=%d h=0x%04x cpp=0x%08x rattle_opt=0x%08x\n", m, h, cpp, batch_opt[i]);
        return 1;
      }
    }
  }
  std::fesetround(FE_TONEAREST);
  std::printf("PASS: 4 IEEE-754 rounding modes x FTZ/DAZ ON = 0-bit diff\n");

  // 3. Interleaved multi-arm benchmark (N=65536, 5 warmup + 25 rounds)
  constexpr size_t N = 65536;
  constexpr int WARMUP = 5, ROUNDS = 25, REPS = 20;
  std::mt19937 rng(42);
  std::vector<uint16_t> in_sub(N), in_rand(N), in_mixed(N), in_norm(N), in_zero(N, 0);
  std::vector<float> out_cpp(N);
  std::vector<uint32_t> out_rb(N), out_ro(N);
  for (size_t i = 0; i < N; ++i) {
    uint16_t mag = static_cast<uint16_t>(1 + (rng() % 0x3ff));
    uint16_t sgn = static_cast<uint16_t>((rng() & 1) << 15);
    in_sub[i] = sgn | mag;
    in_rand[i] = static_cast<uint16_t>(rng() & 0xffff);
    uint16_t nexp = static_cast<uint16_t>(1 + (rng() % 30));
    in_norm[i] = sgn | (nexp << 10) | static_cast<uint16_t>(rng() & 0x3ff);
    in_mixed[i] = (i % 16 == 0) ? in_sub[i] : in_norm[i];
  }

  auto bench = [&](const char* name, const std::vector<uint16_t>& inp) {
    std::vector<double> tc, trb, tro;
    for (int r = -WARMUP; r < ROUNDS; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      for (int k = 0; k < REPS; ++k) conv_upstream(inp.data(), out_cpp.data(), N);
      auto t1 = std::chrono::steady_clock::now();
      for (int k = 0; k < REPS; ++k) vllm_fp16_to_f32_batch_base(inp.data(), N, out_rb.data(), N);
      auto t2 = std::chrono::steady_clock::now();
      for (int k = 0; k < REPS; ++k) vllm_fp16_to_f32_batch_opt(inp.data(), N, out_ro.data(), N);
      auto t3 = std::chrono::steady_clock::now();
      if (r >= 0) {
        tc.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / REPS);
        trb.push_back(std::chrono::duration<double, std::micro>(t2 - t1).count() / REPS);
        tro.push_back(std::chrono::duration<double, std::micro>(t3 - t2).count() / REPS);
      }
    }
    double mc = median(tc), mrb = median(trb), mro = median(tro);
    std::printf("%-10s: cpp=%7.2f us  rattle_base=%7.2f us  rattle_opt=%7.2f us (%.2fx vs cpp, %.2fx vs r_base)\n",
                name, mc, mrb, mro, mc / mro, mrb / mro);
  };
  bench("subnormal", in_sub);
  bench("random", in_rand);
  bench("mixed_1/16", in_mixed);
  bench("normal", in_norm);
  bench("zero", in_zero);
  return 0;
}
