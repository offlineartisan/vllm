# Target Sheet: `vllm-project/vllm`

## 1. Repository & Policy Rules
- **Upstream repository:** `vllm-project/vllm`
- **Default / PR base branch:** `main`
- **Checkout directory:** `/home/offlineartisan/code/rattle-scratchpad/vllm`
- **Branch layout:**
  - `rattle-opt`: contains `rattle_opt/` (Rattle proofs, C/C++ FFI harness, target sheet, flow ledger). Never merged into upstream PR branch.
  - Topic branch (`perf/fp16-to-float-branchless`): clean native C++ patch branched directly off `upstream/main`.
- **Root license:** `Apache-2.0` (`LICENSE`).
- **Target file license (`csrc/cpu/float_convert.hpp`):**
  - Lines 1–14: repo default (`Apache-2.0`).
  - Lines 16–21: MIT License (`Copyright (c) 2015 Princeton Vision Group`, from `PrincetonVision/marvin`). Compatible with Apache-2.0.
  - Permissive repo: `rattle-opt` may be pushed to our fork for pinned proof URL.
- **DCO / CLA:** DCO 1.1 required (`DCO`, `docs/contributing/README.md`). Every commit MUST include `Signed-off-by:` (`git commit -s`).
- **AI policy (quoted from `docs/contributing/README.md:209-231` and `AGENTS.md:45`):**
  - "Before making an AI assisted contribution, you must: 1. Be involved: Do not submit 'pure agent' PRs. The human submitter is responsible for reviewing all changed lines, validating behavior end-to-end, and running relevant tests. 2. Ensure significance: Avoid one-off 'busywork' PRs."
  - "When AI tools provide non-trivial assistance in generating or modifying code, you must: 1. Review thoroughly ... 2. Disclose in PR ... 3. Mark commits: Add attribution using commit trailers such as `Co-authored-by:`."
  - Note: AI-assisted PRs are allowed with disclosure, `Co-authored-by:`, and `Signed-off-by:`.
- **PR title convention (`docs/contributing/README.md:233-260`):** bracketed tags followed by concise description, e.g. `[Perf][CPU] Make fp16_to_float branchless for subnormal conversion`.
- **PR template:** `.github/PULL_REQUEST_TEMPLATE.md` (`Motivation`, `Modifications`, `Result`, `Details`, `Pull Request Checklist`).
- **C++ / CUDA rules (`csrc/AGENTS.md`):** split on instantiation axis, avoid ODR violations, preserve architecture gates. Here we modify a single `inline` function in an existing header (`csrc/cpu/float_convert.hpp`) with no new translation units or `#define` variations.
- **Open overlapping PRs:** `gh pr list --repo vllm-project/vllm --state open --search "float_convert OR fp16_to_float"` returned `no pull requests match your search in vllm-project/vllm`.

## 2. Target Kernel & Callers
- **File:** `csrc/cpu/float_convert.hpp:80-104`
- **Symbol:** `inline float fp16_to_float(uint16_t fp16)`
- **Shipped callers:**
  - `csrc/cpu/cpu_types.hpp:30` (`#else` scalar fallback path) -> `csrc/cpu/cpu_types_scalar.hpp:5` -> lines `199` (`FP32Vec8(const FP16Vec8&)`) and `299` (`FP32Vec16(const FP16Vec16&)`).
  - `csrc/cpu/cpu_types_riscv_impl.hpp:18` includes `float_convert.hpp` (calls `bf16_to_float` and `float_to_bf16`, does not currently call `fp16_to_float`).
- **Sibling symbol checked:** `float_to_fp16` (`csrc/cpu/float_convert.hpp:22-78`). Exhaustive round-trip over all 65,536 FP16 values and boundary checks around subnormal minimum, subnormal/normal transition, and overflow threshold produced 0 diffs against an IEEE-754 RNE reference.
- **Secondary note:** `csrc/cpu/fp8_quant.cpp:80-100` requires PyTorch/c10 headers (`c10::Float8_e4m3fn`) and is outside standalone header verification.

## 3. Numerical Contract
- **Regime:** `Regime A` — exact 32-bit IEEE-754 bit-pattern equality (`0`-bit diff) over **all 65,536 `uint16_t` inputs** (`0x0000..0xFFFF`):
  - `+0` / `-0` -> `0x00000000` / `0x80000000` (including under `FE_DOWNWARD`)
  - All 2,046 subnormals (`0x0001..0x03ff`, `0x8001..0x83ff`) -> exact normalized binary32 bit pattern
  - All 61,440 normals -> exact exponent-biased (`+0x70`) binary32 bit pattern
  - `+Inf` / `-Inf` (`0x7c00`, `0xfc00`) -> `0x7f800000` / `0xff800000`
  - All 2,046 NaNs (quiet & signaling, both signs) -> `0x7fffffff` (matching upstream line 86)
- **Rounding modes / FTZ-DAZ:** Checked across all 4 IEEE-754 rounding modes (`FE_TONEAREST`, `FE_DOWNWARD`, `FE_UPWARD`, `FE_TOWARDZERO`) and with `_MM_FLUSH_ZERO_ON` + `_MM_DENORMALS_ZERO_ON` (0 diffs).

## 4. Verification Matrix
- **Host:** AMD Ryzen 9 7900X3D (12C/24T), x86-64 Linux.
- **Compilers:** GCC 16.2.1 and Clang 23.1.5 (`-O3 -std=c++20`, default x86-64 without `-mf16c`, plus `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion`, `-ffast-math`, and `-fsanitize=address,undefined`).
- **Full vLLM C++/Python build:** Not run in this environment (requires PyTorch/CUDA build); `csrc/cpu/float_convert.hpp` is self-contained (depends only on `<bit>` and `<cstdint>`).
- **Stack frames:** Checked with `-fstack-usage` on standalone wrapper compilation unit.
- **Emulated cross-arch:** Check `zig cc` aarch64 / wasm32 if available.
- **Rattle proof (`rattle_opt/`):** `#![targets("x86_64-linux")]`, `#![total]`, `proved = True`, 0 axioms, 0 `unsafe`, 0 `dsp_core` duplicates.
  - `//base:vllm_base`: exact `while`-loop subnormal normalization (`fp16_to_f32_bits_base`) + batch loop.
  - `//opt:vllm_opt`: branchless `leading_zeros` subnormal normalization (`fp16_to_f32_bits_opt`) proved equal to `fp16_to_f32_bits_base` for all `fp16 < 65536`, plus batch kernel.
  - Proof scope: separate Rattle integer-bit kernels (x86-64 Linux); NOT the C++ magic-subtract backport directly.
