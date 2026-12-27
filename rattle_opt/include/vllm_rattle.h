/* SPDX-License-Identifier: MIT */
#ifndef VLLM_RATTLE_H
#define VLLM_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Exact scalar IEEE-754 binary16 -> binary32 bit-pattern conversion (while-loop reference). */
uint32_t vllm_fp16_to_f32_bits_base(uint16_t fp16);

/* Exact scalar IEEE-754 binary16 -> binary32 bit-pattern conversion (branchless leading_zeros). */
uint32_t vllm_fp16_to_f32_bits_opt(uint16_t fp16);

/* Batch conversions over disjoint slices (`inp_len == out_len`). */
void vllm_fp16_to_f32_batch_base(const uint16_t* inp_ptr, size_t inp_len,
                                 uint32_t* out_ptr, size_t out_len);
void vllm_fp16_to_f32_batch_opt(const uint16_t* inp_ptr, size_t inp_len,
                                uint32_t* out_ptr, size_t out_len);

#ifdef __cplusplus
}
#endif

#endif /* VLLM_RATTLE_H */
