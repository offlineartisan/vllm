# Flow Ledger: `vllm-project/vllm` (`fp16_to_float`)

## Step 1: Repo, Policies, Oracle & Exploration
- Upstream commit: `15ed2a4` (`main`)
- License: root `Apache-2.0`; `csrc/cpu/float_convert.hpp` lines 16-21 `MIT` (Princeton Vision Group `marvin`), compatible with `Apache-2.0`.
- DCO: `Signed-off-by:` required (`git commit -s`).
- AI policy: allowed with disclosure, `Co-authored-by:` trailer, and review/validation (`docs/contributing/README.md:209-231`, `AGENTS.md:45`).
- Overlapping open PRs: none matching `float_convert OR fp16_to_float`.
- Target callers: `csrc/cpu/cpu_types.hpp:30` -> `csrc/cpu/cpu_types_scalar.hpp:199,299` (`FP32Vec8`/`FP32Vec16` constructors). `csrc/cpu/cpu_types_riscv_impl.hpp:18` includes `float_convert.hpp` (calls `bf16_to_float`/`float_to_bf16`, not `fp16_to_float`).
- Sibling `float_to_fp16` check: 0 diffs across all 65,536 FP16 round-trips and boundary ranges (`0x32ffff00..0x33000100`, `0x387ff000..0x38800100`, `0x38fff000..0x39000100`, `0x477fe000..0x47800100`).
- Candidate exploration (`bench3.cpp`, `N=65536`, pinned CPU 0, 30 rounds after 5 warmup, `-O3 -std=c++20`, default x86-64 without `-mf16c`):
  - Exhaustive 65,536 × 4 rounding modes (`FE_TONEAREST`, `FE_DOWNWARD`, `FE_UPWARD`, `FE_TOWARDZERO`) × FTZ/DAZ ON: **0-bit diff** for `clz`, `v3`, `v4`, and `v5` (and `-ffast-math` clean).
  - Note: `v4` uses `denorm = bit_cast<uint32_t>(bit_cast<float>(0x38800000u | (abs_h << 13)) - bit_cast<float>(0x38800000u)) & 0x7fffffffu` (masks off `-0.0` under `FE_DOWNWARD` when `abs_h == 0`). Clang 23.1.5 auto-vectorizes `conv_v4` into straight-line packed SSE2 with zero branches.
  - Note: machine had concurrent load during exploratory `bench3`; final clean benchmark table will be recorded after backport using interleaved multi-arm rounds.

## Step 2: Rattle Proofs (`rattle_opt/`)
- Crates: `//base:vllm_base`, `//opt:vllm_opt`, `//:vllm_bridge` (`libvllm_rattle.so`), all `#![targets("x86_64-linux")]`, `#![total]`, `proved = True`, **0 axioms**, **0 `unsafe {}`**.
- `bazel test --disk_cache="$HOME/.cache/rattle-bazel-disk-cache" --jobs=2 --nocache_test_results //base/... //opt/...`:
  - `//base:vllm_base_test`: PASSED in 0.0s
  - `//opt:vllm_opt_test`: PASSED in 0.0s
- `bazel build --disk_cache="$HOME/.cache/rattle-bazel-disk-cache" --jobs=2 //:vllm_bridge //:libvllm_rattle.so`: succeeded in 1.68s.
- Duplicate scan (`python3 /home/offlineartisan/rattle/docs/dsp/tools/dup_scan.py --min 2 --extra .../rattle_opt`): **0** duplicates.
- Planted-bug checks:
  - `base`: `exponent = 0x71;` -> `exponent = 0x70;` -> `//base:vllm_base_test` FAILED TO BUILD (caught by prover); restored -> PASSED.
  - `opt`: `let shift: u32 = lz - 21;` -> `let shift: u32 = lz - 20;` -> `//opt:vllm_opt_test` FAILED TO BUILD (caught at `man = 1, lz = 31, shift = 11`); restored -> PASSED.
- Codegen check (`objdump -d rattle_opt/build/libvllm_rattle.so`): 2 `ud2` total (`_overflow` and `_panic` stubs only, 0 in kernel bodies), 2 `bsr`/`lzcnt`.
- Direct C++ FFI parity (`rattle_opt/c_harness/verify_and_bench.cpp`):
  - `PASS: 65536/65536 exact 0-bit diff (C++ == rattle_base == rattle_opt == batch_base == batch_opt)`
  - `PASS: 4 IEEE-754 rounding modes x FTZ/DAZ ON = 0-bit diff`
  - Exploratory FFI timing under concurrent machine load (`N=65536`, CPU 0, 25 rounds): `subnormal` `cpp=2327.72 us`, `rattle_base=2155.63 us`, `rattle_opt=522.20 us` (4.46x vs cpp, 4.13x vs r_base); `normal`/`zero` showed `rattle_opt` slower than `rattle_base` (`823 us` vs `323 us`) due to Rattle's emitted `leading_zeros` lowering. (The upstream C++ backport does NOT use Rattle's lowering; it uses branchless IEEE-754 magic-subtract.)
- Cleanroom `dsp_core` candidate (permissive MIT): `fp16_to_f32_spec` + exact `while`-loop / `leading_zeros` binary16->binary32 bit-pattern equivalence theorem (`vllm_base` + `vllm_opt`, 0 axioms).

## Step 3: Native Backport & Verification Matrix
- Pending.
