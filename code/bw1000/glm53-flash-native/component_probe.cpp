#include "flash_hip.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infinilm::models::glm5_next;

namespace {

void check(hipError_t status) {
    if (status != hipSuccess) {
        throw std::runtime_error(hipGetErrorString(status));
    }
}

template <class T>
class DeviceArray {
public:
    explicit DeviceArray(std::size_t size) : size_(size) { check(hipMalloc(&data_, size_ * sizeof(T))); }
    explicit DeviceArray(const std::vector<T> &host) : DeviceArray(host.size()) { write(host); }
    ~DeviceArray() { hipFree(data_); }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
    void write(const std::vector<T> &host) {
        if (size_ != host.size()) {
            throw std::logic_error("Device size mismatch");
        }
        check(hipMemcpy(data_, host.data(), size_ * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> data(size_);
        check(hipMemcpy(data.data(), data_, size_ * sizeof(T), hipMemcpyDeviceToHost));
        return data;
    }
    T *get() { return data_; }
private:
    std::size_t size_;
    T *data_ = nullptr;
};

void close(float got, float expected, float tolerance) {
    if (!std::isfinite(got) || std::fabs(got - expected) > tolerance) {
        throw std::runtime_error("Observed " + std::to_string(got) + ", expected " + std::to_string(expected));
    }
}

void check_hc(hipStream_t stream) {
    constexpr std::size_t hidden = 16;
    const std::vector<BFloat16> residual(streams * hidden, narrow(1.f));
    // Zero projected logits and scales give pre .5 + eps, post 1 and a uniform mix.
    const std::vector<BFloat16> projection(coefficients * streams * hidden, narrow(0.f));
    const std::vector<float> base(coefficients, 0.f), scale(3, 0.f);
    const std::vector<BFloat16> block(hidden, narrow(2.f));
    DeviceArray<BFloat16> x(residual), fn(projection), collapsed(hidden), y(block), output(residual.size());
    DeviceArray<float> b(base), s(scale);
    DeviceArray<HyperMix> mix(1);
    hip_flash_hc_pre(stream, x.get(), fn.get(), b.get(), s.get(), mix.get(), collapsed.get(),
                     1, hidden, 20, 1e-5f, 1e-6f);
    hip_flash_hc_post(stream, x.get(), y.get(), mix.get(), output.get(), 1, hidden);
    check(hipStreamSynchronize(stream));
    for (auto value : collapsed.read()) {
        close(widen(value), 2.f, 0.f);
    }
    for (auto value : output.read()) {
        close(widen(value), 3.f, 0.f);
    }
    const auto weights = mix.read()[0];
    for (std::size_t i = 0; i < streams; ++i) {
        float sum = 0;
        for (std::size_t j = 0; j < streams; ++j) {
            sum += weights.comb[j][i];
        }
        close(sum, 1.f, 2e-6f);
    }
}

void check_kda(hipStream_t stream) {
    constexpr std::size_t tokens = 6, heads = 2, dim = 4;
    const std::vector<BFloat16> q(tokens * heads * dim, narrow(1.f));
    auto k = q;
    auto v = q;
    for (std::size_t i = 0; i < k.size(); ++i) {
        k[i] = narrow(.25f * static_cast<float>(i % 8));
        v[i] = narrow(.25f * static_cast<float>(i % 6));
    }
    const std::vector<BFloat16> forget(q.size(), narrow(0.f)), beta(tokens * heads, narrow(0.f));
    const std::vector<float> a(heads, 0.f), dt(heads * dim, 0.f), zero(heads * dim * dim, 0.f);
    DeviceArray<BFloat16> dq(q), dk(k), dv(v), df(forget), db(beta), whole(q.size()), split(q.size());
    DeviceArray<float> a_log(a), bias(dt), state(zero), cache(zero);
    const auto launch = [&](std::size_t start, std::size_t len, float *s, BFloat16 *out) {
        const auto offset = start * heads * dim;
        hip_flash_kda(stream, dq.get() + offset, dk.get() + offset, dv.get() + offset, df.get() + offset,
                      db.get() + start * heads, a_log.get(), bias.get(), s, out + offset, len, heads, dim, -5.f);
    };
    launch(0, tokens, state.get(), whole.get());
    launch(0, 4, cache.get(), split.get());
    launch(4, 1, cache.get(), split.get());
    launch(5, 1, cache.get(), split.get());
    check(hipStreamSynchronize(stream));
    const auto logits = whole.read();
    const auto history = state.read();
    if (split.read() != logits || cache.read() != history ||
        std::all_of(logits.begin(), logits.end(), [](auto v) { return widen(v) == 0.f; })) {
        throw std::runtime_error("KDA prefill/decode state continuation failed");
    }
    const auto qi = 1.f / std::sqrt((dim + 1e-6f) * dim);
    float key_norm_sq = 0, key_sum = 0;
    for (std::size_t i = 0; i < dim; ++i) {
        key_norm_sq += widen(k[i]) * widen(k[i]);
        key_sum += widen(k[i]);
    }
    // The first zero-state update reduces to beta * v * sum(q * k).
    close(widen(logits[1]), widen(narrow(.5f * widen(v[1]) * qi * key_sum /
                                       std::sqrt(key_norm_sq + 1e-6f))), .001f);
}

void check_dsa(hipStream_t stream) {
    const std::vector<BFloat16> keys{narrow(0.f), narrow(2.f), narrow(4.f), narrow(6.f)};
    const std::vector<BFloat16> zeros(4, narrow(0.f)), ape(2, narrow(0.f)), ones(1, narrow(1.f));
    DeviceArray<BFloat16> k(keys), gate(zeros), a(ape), q(ones), weights(ones), pools(2);
    DeviceArray<float> pool_scores(2);
    hip_flash_dsa_scores(stream, k.get(), gate.get(), a.get(), q.get(), weights.get(),
                          pools.get(), pool_scores.get(), 4, 1, 1, 1, 2);
    check(hipStreamSynchronize(stream));
    const auto observed = pool_scores.read();
    close(observed[0], 1.f, 0.f);
    close(observed[1], 5.f, 0.f);

    DeviceArray<float> scores(std::vector<float>{1, 3, 2, 0, 1, 3, 2, 4});
    DeviceArray<std::int32_t> indices(10);
    hip_flash_dsa_select(stream, scores.get(), indices.get(), 6, 2, 2, 4);
    check(hipStreamSynchronize(stream));
    auto selected = indices.read();
    std::sort(selected.begin(), selected.begin() + 5);
    std::sort(selected.begin() + 5, selected.end());
    if (selected != std::vector<std::int32_t>{2, 3, 4, 5, 6, -1, 2, 3, 6, 7}) {
        throw std::runtime_error("Native DSA pool selection or visible tail mismatch");
    }
    std::vector<BFloat16> expanded;
    for (int i = 0; i < 8; ++i) {
        expanded.push_back(narrow(0.f));
        expanded.push_back(narrow(static_cast<float>(i)));
    }
    DeviceArray<BFloat16> query(std::vector<BFloat16>(2, narrow(0.f))), kv(expanded), result(2);
    hip_flash_nope_attention(stream, query.get(), kv.get(), indices.get(), result.get(), 2, 1, 1, 1, 5);
    check(hipStreamSynchronize(stream));
    const auto values = result.read();
    close(widen(values[0]), 4.f, .02f);
    close(widen(values[1]), 4.5f, 0.f);
}

} // namespace

int main(int argc, char **argv) {
    try {
        const int device = argc == 2 ? std::stoi(argv[1]) : 0;
        check(hipSetDevice(device));
        hipStream_t stream = nullptr;
        check(hipStreamCreate(&stream));
        try {
            check_hc(stream);
            check_kda(stream);
            check_dsa(stream);
        } catch (...) {
            hipStreamDestroy(stream);
            throw;
        }
        check(hipStreamDestroy(stream));
        std::cout << "device=" << device
                  << " native_hip_components=passed hc_pre_post=passed kda_fp32_prefill_decode=passed"
                  << " nope_dsa_pool_tail_attention=passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
