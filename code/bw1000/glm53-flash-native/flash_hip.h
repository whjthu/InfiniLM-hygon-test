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

// Select from complete pools and append the visible incomplete tail. Each query receives
// top_k + pool_width - 1 indices, with -1 in spare slots.
void hip_flash_dsa_select(void *stream, const float *scores, std::int32_t *indices,
                          std::size_t first, std::size_t tokens, std::size_t pool_width, std::size_t top_k);
// Keys and gates contain all cached tokens. Scores are [query token, complete pool].
void hip_flash_dsa_scores(void *stream, const BFloat16 *keys, const BFloat16 *gates,
                          const BFloat16 *ape, const BFloat16 *queries, const BFloat16 *head_weights,
                          BFloat16 *pooled_keys, float *scores, std::size_t cached_tokens,
                          std::size_t query_tokens, std::size_t heads, std::size_t dim,
                          std::size_t pool_width);
// Interleaved, expanded KV is [cache token, head, key dim + value dim].
void hip_flash_nope_attention(void *stream, const BFloat16 *q, const BFloat16 *kv,
                               const std::int32_t *indices, BFloat16 *output, std::size_t tokens,
                               std::size_t heads, std::size_t key_dim, std::size_t value_dim,
                               std::size_t index_width);

} // namespace infinilm::models::glm5_next
