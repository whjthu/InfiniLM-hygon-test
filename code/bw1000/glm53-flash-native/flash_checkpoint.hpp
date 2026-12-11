#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace infinilm::models::glm5_next {

enum class Storage { bf16, f32 };
enum class Attention { kda, nope_dsa };

struct FlashConfig {
    std::size_t hidden, vocab, dense_width, expert_width, experts, top_k;
    std::size_t shared, heads, query_rank, kv_rank, query_dim, value_dim;
    std::size_t kda_heads, kda_dim, conv_width, hc_streams, hc_iters;
    std::size_t index_dim, index_heads, index_pool, index_top_k, max_context;
    float rms_eps, hc_eps, decay_lower_bound, expert_scale, swiglu_limit;
    std::vector<Attention> attention;
    std::vector<bool> use_moe;
};

struct Parameter {
    std::string name;
    Storage type;
    std::vector<std::size_t> shape;
    std::uint64_t bytes() const;
};

struct TensorSlice {
    std::filesystem::path shard;
    std::uint64_t offset, bytes;
};

FlashConfig load_config(const std::filesystem::path &path);
std::vector<Parameter> stage_parameters(const FlashConfig &cfg, std::size_t begin,
                                        std::size_t end, bool first, bool last);

class FlashCheckpoint {
public:
    explicit FlashCheckpoint(std::filesystem::path directory);
    std::vector<TensorSlice> validate(const std::vector<Parameter> &expected) const;
    static void read(const TensorSlice &slice, void *buffer, std::size_t size);

private:
    std::filesystem::path directory_;
    std::unordered_map<std::string, std::string> shards_;
};

} // namespace infinilm::models::glm5_next
