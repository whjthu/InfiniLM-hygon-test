#pragma once

#include "flash_math.hpp"

namespace infinilm::models::glm5_next {

// All storage belongs to the caller's DCU. The stream is borrowed from InfiniLM Runtime.
void hip_flash_hc_pre(void *stream, const BFloat16 *residual, const BFloat16 *fn,
                      const float *base, const float *scale, HyperMix *mix, BFloat16 *collapsed,
                      std::size_t tokens, std::size_t hidden, std::size_t iterations,
                      float rms_eps, float hc_eps);
void hip_flash_hc_post(void *stream, const BFloat16 *residual, const BFloat16 *block_output,
                       const HyperMix *mix, BFloat16 *output, std::size_t tokens, std::size_t hidden);

// Projected q/k/v follow the causal convolution and activation. Recurrent state is FP32.
void hip_flash_kda(void *stream, const BFloat16 *q, const BFloat16 *k, const BFloat16 *v,
                   const BFloat16 *forget, const BFloat16 *beta, const float *a_log,
                   const float *dt_bias, float *state, BFloat16 *output, std::size_t tokens,
                   std::size_t heads, std::size_t head_dim, float decay_lower_bound);

} // namespace infinilm::models::glm5_next
