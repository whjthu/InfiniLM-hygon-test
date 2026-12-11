#include "flash_hip.h"

#include <hip/hip_runtime.h>

#include <limits>
#include <stdexcept>
#include <string>

namespace infinilm::models::glm5_next {
namespace {

constexpr unsigned threads = 256;

void check_launch(const char *operation) {
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

template <bool maximum = false>
__device__ float reduce(float *scratch, unsigned size) {
    for (auto stride = size / 2; stride; stride /= 2) {
        if (threadIdx.x < stride) {
            const auto next = scratch[threadIdx.x + stride];
            if constexpr (maximum) {
                scratch[threadIdx.x] = ::fmaxf(scratch[threadIdx.x], next);
            } else {
                scratch[threadIdx.x] += next;
            }
        }
        __syncthreads();
    }
    const auto result = scratch[0];
    __syncthreads();
    return result;
}

__global__ void build_pools(const BFloat16 *keys, const BFloat16 *gates, const BFloat16 *ape,
                            BFloat16 *output, std::size_t dim, std::size_t pool_width) {
    const auto row = static_cast<std::size_t>(blockIdx.x);
    const auto col = threadIdx.x;
    if (col >= dim) {
        return;
    }
    const auto offset = row * pool_width * dim + col;
    float accumulator = 0, denominator = 0, maximum = -INFINITY;
    for (std::size_t i = 0; i < pool_width; ++i) {
        maximum = ::fmaxf(maximum, widen(gates[offset + i * dim]) + widen(ape[i * dim + col]));
    }
    for (std::size_t i = 0; i < pool_width; ++i) {
        denominator += ::expf((widen(gates[offset + i * dim]) + widen(ape[i * dim + col])) - maximum);
    }
    for (std::size_t i = 0; i < pool_width; ++i) {
        const float numerator = ::expf((widen(gates[offset + i * dim]) + widen(ape[i * dim + col])) - maximum);
        const auto probability = widen(narrow(numerator / denominator));
        accumulator += widen(narrow(probability * widen(keys[offset + i * dim])));
    }
    output[row * dim + col] = narrow(accumulator);
}

__global__ void index_scores(const BFloat16 *pooled_keys, const BFloat16 *queries, const BFloat16 *head_weights,
                              float *scores, std::size_t pools, std::size_t heads, std::size_t dim) {
    __shared__ float sum[64];
    const auto query = static_cast<std::size_t>(blockIdx.y);
    const auto pool = static_cast<std::size_t>(blockIdx.x);
    const auto head = threadIdx.x;
    float value = 0;
    if (head < heads) {
        for (std::size_t i = 0; i < dim; ++i) {
            value += widen(queries[(query * heads + head) * dim + i]) * widen(pooled_keys[pool * dim + i]);
        }
        value = ::fmaxf(value / ::sqrtf(static_cast<float>(dim)), 0.f) *
                widen(head_weights[query * heads + head]) / ::sqrtf(static_cast<float>(heads));
    }
    sum[head] = value;
    __syncthreads();
    value = reduce(sum, blockDim.x);
    if (head == 0) {
        scores[query * pools + pool] = value;
    }
}

__device__ bool better(const float *scores, std::int32_t a, std::int32_t b) {
    return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
}

__global__ void select_indices(const float *scores, std::int32_t *indices, std::size_t stride,
                               std::size_t first, std::size_t pool_width, std::size_t top_k) {
    // Single query owner keeps a min-heap whose root is the worst selected pool.
    extern __shared__ std::int32_t heap[];
    const auto query = static_cast<std::size_t>(blockIdx.x);
    const auto width = top_k + pool_width - 1;
    const auto visible = first + query + 1;
    const auto complete = visible / pool_width;
    const auto budget = top_k / pool_width;
    auto out = indices + query * width;
    for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
        out[i] = -1;
    }
    __syncthreads();
    if (complete <= budget) {
        // All complete pools fit and the tail completes the causal range.
        for (std::size_t i = threadIdx.x; i < visible; i += blockDim.x) {
            out[i] = static_cast<std::int32_t>(i);
        }
        return;
    }
    if (threadIdx.x != 0) {
        return;
    }
    const auto row = scores + query * stride;
    std::size_t count = 0;
    for (std::size_t pool = 0; pool < complete; ++pool) {
        const auto candidate = static_cast<std::int32_t>(pool);
        if (count < budget) {
            auto child = count++;
            heap[child] = candidate;
            while (child > 0) {
                const auto parent = (child - 1) / 2;
                if (!better(row, heap[parent], heap[child])) {
                    break;
                }
                const auto old = heap[parent];
                heap[parent] = heap[child];
                heap[child] = old;
                child = parent;
            }
        } else if (better(row, candidate, heap[0])) {
            heap[0] = candidate;
            std::size_t parent = 0;
            while (2 * parent + 1 < count) {
                auto child = 2 * parent + 1;
                if (child + 1 < count && better(row, heap[child], heap[child + 1])) {
                    ++child;
                }
                if (!better(row, heap[parent], heap[child])) {
                    break;
                }
                const auto old = heap[parent];
                heap[parent] = heap[child];
                heap[child] = old;
                parent = child;
            }
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        const auto pool_start = heap[i] * pool_width;
        for (std::size_t j = 0; j < pool_width; ++j) {
            out[i * pool_width + j] = static_cast<std::int32_t>(pool_start + j);
        }
    }
    for (std::size_t i = 0; i < visible % pool_width; ++i) {
        out[top_k + i] = static_cast<std::int32_t>(complete * pool_width + i);
    }
}

__global__ void sparse_attention(const BFloat16 *q, const BFloat16 *kv,
                                  const std::int32_t *indices, BFloat16 *output,
                                  std::size_t heads, std::size_t key_dim, std::size_t value_dim,
                                  std::size_t width) {
    extern __shared__ float logits[];
    __shared__ float scratch[threads];
    const auto token = blockIdx.x;
    const auto head = blockIdx.y;
    const auto col = threadIdx.x;
    const auto row = indices + token * width;
    const auto query = q + (token * heads + head) * key_dim;
    const auto kv_width = key_dim + value_dim;
    const auto scale = 1.f / ::sqrtf(static_cast<float>(key_dim));
    for (std::size_t i = 0; i < width; ++i) {
        const auto key = row[i];
        if (key < 0) {
            if (col == 0) {
                logits[i] = -INFINITY;
            }
        } else {
            const auto *entry = kv + (static_cast<std::size_t>(key) * heads + head) * kv_width;
            scratch[col] = col < key_dim ? widen(query[col]) * widen(entry[col]) : 0.f;
            __syncthreads();
            const auto value = reduce(scratch, blockDim.x);
            if (col == 0) {
                logits[i] = widen(narrow(widen(narrow(value)) * scale));
            }
        }
    }
    __syncthreads();
    float max = -INFINITY;
    for (std::size_t i = col; i < width; i += blockDim.x) {
        max = ::fmaxf(max, logits[i]);
    }
    scratch[col] = max;
    __syncthreads();
    max = reduce<true>(scratch, blockDim.x);
    float sum = 0;
    for (std::size_t i = col; i < width; i += blockDim.x) {
        logits[i] = row[i] < 0 ? 0.f : ::expf(logits[i] - max);
        sum += logits[i];
    }
    scratch[col] = sum;
    __syncthreads();
    sum = reduce(scratch, blockDim.x);
    if (col < value_dim) {
        float result = 0;
        for (std::size_t i = 0; i < width; ++i) {
            if (row[i] >= 0) {
                const auto offset = (static_cast<std::size_t>(row[i]) * heads + head) * kv_width + key_dim + col;
                result += widen(narrow(logits[i] / sum)) * widen(kv[offset]);
            }
        }
        output[(token * heads + head) * value_dim + col] = narrow(result);
    }
}

} // namespace

void hip_flash_dsa_select(void *stream, const float *scores, std::int32_t *indices,
                          std::size_t first, std::size_t tokens, std::size_t pool_width, std::size_t top_k) {
    if (!pool_width || !top_k || top_k % pool_width || top_k > 4096 ||
        tokens == 0 || tokens > std::numeric_limits<std::int32_t>::max() ||
        first > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) - tokens ||
        (!scores && (first + tokens) / pool_width > top_k / pool_width)) {
        throw std::invalid_argument("Invalid Flash DSA pooling geometry");
    }
    hipLaunchKernelGGL(select_indices, dim3(tokens), dim3(64), top_k / pool_width * sizeof(std::int32_t),
                       static_cast<hipStream_t>(stream), scores, indices, (first + tokens) / pool_width,
                       first, pool_width, top_k);
    check_launch("Flash DSA select");
}

void hip_flash_dsa_scores(void *stream, const BFloat16 *keys, const BFloat16 *gates,
                          const BFloat16 *ape, const BFloat16 *queries, const BFloat16 *head_weights,
                          BFloat16 *pooled_keys, float *scores, std::size_t cached_tokens,
                          std::size_t query_tokens, std::size_t heads, std::size_t dim, std::size_t pool_width) {
    if (!pool_width || !query_tokens || !heads || heads > 64 || !dim || dim > threads) {
        throw std::invalid_argument("Invalid Flash DSA score geometry");
    }
    const auto pools = cached_tokens / pool_width;
    if (pools == 0) {
        return;
    }
    const auto worker = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(build_pools, dim3(pools), dim3(threads), 0, worker,
                       keys, gates, ape, pooled_keys, dim, pool_width);
    check_launch("Flash DSA build pools");
    hipLaunchKernelGGL(index_scores, dim3(pools, query_tokens), dim3(64), 0, worker,
                       pooled_keys, queries, head_weights, scores, pools, heads, dim);
    check_launch("Flash DSA pool scores");
}

void hip_flash_nope_attention(void *stream, const BFloat16 *q, const BFloat16 *kv,
                               const std::int32_t *indices, BFloat16 *output, std::size_t tokens,
                               std::size_t heads, std::size_t key_dim, std::size_t value_dim,
                               std::size_t index_width) {
    if (!tokens || !heads || !key_dim || !value_dim || key_dim > threads || value_dim > threads ||
        !index_width || index_width > 8192) {
        throw std::invalid_argument("Invalid Flash NoPE attention geometry");
    }
    hipLaunchKernelGGL(sparse_attention, dim3(tokens, heads), dim3(threads), index_width * sizeof(float),
                       static_cast<hipStream_t>(stream), q, kv, indices, output, heads, key_dim, value_dim, index_width);
    check_launch("Flash sparse NoPE attention");
}

} // namespace infinilm::models::glm5_next
