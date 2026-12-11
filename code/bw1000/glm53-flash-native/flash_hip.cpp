#include "flash_hip.h"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace infinilm::models::glm5_next {
namespace {

constexpr unsigned block_threads = 256;

void check_launch(const char *operation) {
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

__device__ void reduce_sum(float *scratch, unsigned lane, unsigned size) {
    for (auto stride = size / 2; stride; stride /= 2) {
        if (lane < stride) {
            scratch[lane] += scratch[lane + stride];
        }
        __syncthreads();
    }
}

__global__ void hc_pre(const BFloat16 *residual, const BFloat16 *fn,
                       const float *base, const float *scale, HyperMix *mix, BFloat16 *collapsed,
                       std::size_t hidden, std::size_t iterations, float rms_eps, float hc_eps) {
    __shared__ float scratch[block_threads], projected[coefficients];
    __shared__ float inverse_rms;
    const auto token = blockIdx.x;
    const auto lane = threadIdx.x;
    const auto width = streams * hidden;
    residual += token * width;
    float squares = 0;
    for (std::size_t col = lane; col < width; col += blockDim.x) {
        const float value = widen(residual[col]);
        squares += value * value;
    }
    scratch[lane] = squares;
    __syncthreads();
    reduce_sum(scratch, lane, blockDim.x);
    if (lane == 0) {
        inverse_rms = ::rsqrtf(scratch[0] / static_cast<float>(width) + rms_eps);
    }
    __syncthreads();
    for (std::size_t row = 0; row < coefficients; ++row) {
        float product = 0;
        for (std::size_t col = lane; col < width; col += blockDim.x) {
            product += (widen(residual[col]) * inverse_rms) * widen(fn[row * width + col]);
        }
        scratch[lane] = product;
        __syncthreads();
        reduce_sum(scratch, lane, blockDim.x);
        if (lane == 0) {
            projected[row] = scratch[0];
        }
        __syncthreads();
    }
    if (lane == 0) {
        mix[token] = hyper_coefficients(projected, base, scale, iterations, hc_eps);
    }
    __syncthreads();
    for (std::size_t col = lane; col < hidden; col += blockDim.x) {
        collapsed[token * hidden + col] = collapse(residual, mix[token], hidden, col);
    }
}

__global__ void hc_post(const BFloat16 *residual, const BFloat16 *block_output,
                        const HyperMix *mix, BFloat16 *output, std::size_t tokens, std::size_t hidden) {
    const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto width = streams * hidden;
    if (index < tokens * width) {
        const auto token = index / width;
        const auto stream = (index % width) / hidden;
        const auto col = index % hidden;
        output[index] = expand(residual + token * width, block_output[token * hidden + col],
                               mix[token], hidden, stream, col);
    }
}

__global__ void kda(const BFloat16 *q, const BFloat16 *k, const BFloat16 *v,
                    const BFloat16 *forget, const BFloat16 *beta, const float *a_log, const float *dt_bias,
                    float *state, BFloat16 *output, std::size_t tokens, std::size_t heads,
                    std::size_t dim, float lower) {
    __shared__ float query[128], key[128], decay[128], norms[128], scale_q, scale_k;
    const auto head = blockIdx.x;
    const auto lane = threadIdx.x;
    state += head * dim * dim;
    const auto decay_rate = ::expf(a_log[head]);
    for (std::size_t token = 0; token < tokens; ++token) {
        const auto offset = (token * heads + head) * dim + lane;
        const float qi = lane < dim ? widen(q[offset]) : 0;
        const float ki = lane < dim ? widen(k[offset]) : 0;
        norms[lane] = qi * qi;
        __syncthreads();
        reduce_sum(norms, lane, blockDim.x);
        if (lane == 0) {
            scale_q = 1.f / ::sqrtf((norms[0] + 1e-6f) * static_cast<float>(dim));
        }
        __syncthreads();
        norms[lane] = ki * ki;
        __syncthreads();
        reduce_sum(norms, lane, blockDim.x);
        if (lane == 0) {
            scale_k = 1.f / ::sqrtf(norms[0] + 1e-6f);
        }
        __syncthreads();
        if (lane < dim) {
            query[lane] = qi * scale_q;
            key[lane] = ki * scale_k;
            const auto g = widen(forget[offset]) + dt_bias[head * dim + lane];
            decay[lane] = ::expf(lower * sigmoid(decay_rate * g));
        }
        __syncthreads();
        if (lane < dim) {
            const auto b = widen(narrow(sigmoid(widen(beta[token * heads + head]))));
            output[offset] = narrow(kda_column(state, query, key, decay, widen(v[offset]), b, dim, lane));
        }
        __syncthreads();
    }
}

} // namespace

void hip_flash_hc_pre(void *stream, const BFloat16 *residual, const BFloat16 *fn,
                      const float *base, const float *scale, HyperMix *mix, BFloat16 *collapsed,
                      std::size_t tokens, std::size_t hidden, std::size_t iterations,
                      float rms_eps, float hc_eps) {
    if (!tokens || !hidden || !iterations || rms_eps <= 0 || hc_eps <= 0) {
        throw std::invalid_argument("Invalid Flash mHC geometry");
    }
    hipLaunchKernelGGL(hc_pre, dim3(tokens), dim3(block_threads), 0, static_cast<hipStream_t>(stream),
                       residual, fn, base, scale, mix, collapsed, hidden, iterations, rms_eps, hc_eps);
    check_launch("Flash mHC pre");
}

void hip_flash_hc_post(void *stream, const BFloat16 *residual, const BFloat16 *block_output,
                       const HyperMix *mix, BFloat16 *output, std::size_t tokens, std::size_t hidden) {
    if (!tokens || !hidden) {
        throw std::invalid_argument("Invalid Flash mHC geometry");
    }
    const auto blocks = (tokens * streams * hidden + block_threads - 1) / block_threads;
    hipLaunchKernelGGL(hc_post, dim3(blocks), dim3(block_threads), 0, static_cast<hipStream_t>(stream),
                       residual, block_output, mix, output, tokens, hidden);
    check_launch("Flash mHC post");
}

void hip_flash_kda(void *stream, const BFloat16 *q, const BFloat16 *k, const BFloat16 *v,
                   const BFloat16 *forget, const BFloat16 *beta, const float *a_log,
                   const float *dt_bias, float *state, BFloat16 *output, std::size_t tokens,
                   std::size_t heads, std::size_t head_dim, float decay_lower_bound) {
    if (!tokens || !heads || !head_dim || head_dim > 128 || !std::isfinite(decay_lower_bound) ||
        decay_lower_bound >= 0) {
        throw std::invalid_argument("Invalid Flash KDA geometry");
    }
    hipLaunchKernelGGL(kda, dim3(heads), dim3(128), 0, static_cast<hipStream_t>(stream),
                       q, k, v, forget, beta, a_log, dt_bias, state, output, tokens, heads, head_dim,
                       decay_lower_bound);
    check_launch("Flash FP32 recurrent KDA");
}

} // namespace infinilm::models::glm5_next
