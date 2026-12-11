#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __HIPCC__
#define FLASH_HD __host__ __device__
#else
#define FLASH_HD
#endif

namespace infinilm::models::glm5_next {

using BFloat16 = std::uint16_t;
constexpr std::size_t streams = 4;
constexpr std::size_t coefficients = 2 * streams + streams * streams;

FLASH_HD inline float widen(BFloat16 value) {
    const auto bits = static_cast<std::uint32_t>(value) << 16;
    float result;
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_memcpy(&result, &bits, sizeof(result));
#else
    std::memcpy(&result, &bits, sizeof(result));
#endif
    return result;
}

FLASH_HD inline BFloat16 narrow(float value) {
    std::uint32_t bits;
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_memcpy(&bits, &value, sizeof(bits));
#else
    std::memcpy(&bits, &value, sizeof(bits));
#endif
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<BFloat16>((bits >> 16) | 0x40U);
    }
    return static_cast<BFloat16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

FLASH_HD inline float sigmoid(float value) { return 1.f / (1.f + ::expf(-value)); }

struct HyperMix {
    float pre[streams]{};
    float post[streams]{};
    // Projection output is [input stream, output stream].
    float comb[streams][streams]{};
};

FLASH_HD inline HyperMix hyper_coefficients(const float *projection, const float *base,
                                             const float *scale, std::size_t iterations, float eps) {
    HyperMix mix{};
    for (std::size_t row = 0; row < streams; ++row) {
        mix.pre[row] = sigmoid(projection[row] * scale[0] + base[row]) + eps;
        mix.post[row] = 2 * sigmoid(projection[streams + row] * scale[1] + base[streams + row]);
        float maximum = -INFINITY;
        for (std::size_t col = 0; col < streams; ++col) {
            const auto at = 2 * streams + streams * row + col;
            mix.comb[row][col] = projection[at] * scale[2] + base[at];
            maximum = ::fmaxf(maximum, mix.comb[row][col]);
        }
        float sum = 0;
        for (std::size_t col = 0; col < streams; ++col) {
            mix.comb[row][col] = ::expf(mix.comb[row][col] - maximum);
            sum += mix.comb[row][col];
        }
        for (std::size_t col = 0; col < streams; ++col) {
            mix.comb[row][col] = mix.comb[row][col] / sum + eps;
        }
    }
    for (std::size_t it = 0; it < iterations; ++it) {
        if (it > 0) {
            for (std::size_t row = 0; row < streams; ++row) {
                float sum = eps;
                for (std::size_t col = 0; col < streams; ++col) {
                    sum += mix.comb[row][col];
                }
                for (std::size_t col = 0; col < streams; ++col) {
                    mix.comb[row][col] /= sum;
                }
            }
        }
        for (std::size_t col = 0; col < streams; ++col) {
            float sum = eps;
            for (std::size_t row = 0; row < streams; ++row) {
                sum += mix.comb[row][col];
            }
            for (std::size_t row = 0; row < streams; ++row) {
                mix.comb[row][col] /= sum;
            }
        }
    }
    return mix;
}

FLASH_HD inline BFloat16 collapse(const BFloat16 *residual, const HyperMix &mix,
                                  std::size_t hidden, std::size_t channel) {
    float value = 0;
    for (std::size_t row = 0; row < streams; ++row) {
        value += mix.pre[row] * widen(residual[row * hidden + channel]);
    }
    return narrow(value);
}

FLASH_HD inline BFloat16 expand(const BFloat16 *residual, BFloat16 block_output,
                                const HyperMix &mix, std::size_t hidden,
                                std::size_t stream, std::size_t channel) {
    float mixed = 0;
    for (std::size_t row = 0; row < streams; ++row) {
        mixed += widen(narrow(mix.comb[row][stream])) * widen(residual[row * hidden + channel]);
    }
    const float post = widen(narrow(mix.post[stream])) * widen(block_output);
    return narrow(widen(narrow(post)) + widen(narrow(mixed)));
}

// One output column of the recurrent state, stored [key channel, value channel].
FLASH_HD inline float kda_column(float *state, const float *q, const float *k, const float *decay,
                                  float value, float beta, std::size_t dim, std::size_t column) {
    float recall = 0;
    for (std::size_t row = 0; row < dim; ++row) {
        const auto index = row * dim + column;
        state[index] *= decay[row];
        recall += state[index] * k[row];
    }
    const float delta = (value - recall) * beta;
    float result = 0;
    for (std::size_t row = 0; row < dim; ++row) {
        const auto index = row * dim + column;
        state[index] += k[row] * delta;
        result += state[index] * q[row];
    }
    return result;
}

} // namespace infinilm::models::glm5_next

#undef FLASH_HD
