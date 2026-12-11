#include "flash_checkpoint.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace infinilm::models::glm5_next {
namespace {

using json = nlohmann::json;
namespace fs = std::filesystem;

json read_json(const fs::path &path) {
    auto file = std::ifstream(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open " + path.string());
    }
    return json::parse(file);
}

std::size_t dim(const json &cfg, const char *key) {
    const auto &value = cfg.at(key);
    if (!value.is_number_integer() || value.get<std::int64_t>() <= 0) {
        throw std::invalid_argument(std::string("Invalid Flash dimension: ") + key);
    }
    return value.get<std::size_t>();
}

std::uint64_t checked_product(std::uint64_t lhs, std::uint64_t rhs) {
    if (!rhs || lhs > std::numeric_limits<std::uint64_t>::max() / rhs) {
        throw std::invalid_argument("Invalid Flash tensor extent");
    }
    return lhs * rhs;
}

struct ShardHeader {
    fs::path path;
    json entries;
    std::uint64_t offset, payload;
};

ShardHeader open_shard(const fs::path &path) {
    auto file = std::ifstream(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open Flash shard " + path.string());
    }
    unsigned char prefix[8]{};
    file.read(reinterpret_cast<char *>(prefix), sizeof(prefix));
    std::uint64_t length = 0;
    for (std::size_t i = 0; i < sizeof(prefix); ++i) {
        length |= static_cast<std::uint64_t>(prefix[i]) << (8 * i);
    }
    const auto bytes = fs::file_size(path);
    if (!file || !length || length > 100'000'000 || bytes < 8 || length > bytes - 8) {
        throw std::runtime_error("Invalid Flash safetensors header in " + path.string());
    }
    std::string header(length, '\0');
    file.read(header.data(), header.size());
    if (!file) {
        throw std::runtime_error("Truncated Flash safetensors header in " + path.string());
    }
    return {path, json::parse(header), 8 + length, bytes - (8 + length)};
}

} // namespace

std::uint64_t Parameter::bytes() const {
    std::uint64_t count = type == Storage::bf16 ? 2 : 4;
    for (auto n : shape) {
        count = checked_product(count, n);
    }
    return count;
}

FlashConfig load_config(const fs::path &path) {
    const auto raw = read_json(path);
    const auto &text = raw.at("text_config");
    const auto &lin = text.at("linear_attn_config");
    const auto layers = dim(text, "num_hidden_layers");
    if (raw.at("model_type") != "glm5_next" || text.at("model_type") != "glm5_next_text" ||
        (raw.contains("quantization_config") && !raw.at("quantization_config").is_null()) ||
        text.at("dtype") != "bfloat16" || text.at("qk_rope_head_dim") != 0 || !text.at("mla_use_nope").get<bool>() ||
        text.at("n_group") != 1 || text.at("scoring_func") != "sigmoid" || text.at("attention_bias") != false ||
        !text.at("norm_topk_prob").get<bool>() || !text.at("mhc").get<bool>() ||
        !text.at("index_kpool_compress").get<bool>() || !text.at("index_kpool_always_select_tail").get<bool>()) {
        throw std::invalid_argument("Expected the unquantized NoPE GLM-5.3-Flash text checkpoint");
    }
    FlashConfig c{
        dim(text, "hidden_size"), dim(text, "vocab_size"), dim(text, "intermediate_size"),
        dim(text, "moe_intermediate_size"), dim(text, "n_routed_experts"), dim(text, "num_experts_per_tok"),
        dim(text, "n_shared_experts"), dim(text, "num_attention_heads"), dim(text, "q_lora_rank"),
        dim(text, "kv_lora_rank"), dim(text, "qk_nope_head_dim"), dim(text, "v_head_dim"),
        dim(lin, "num_heads"), dim(lin, "head_dim"), dim(lin, "short_conv_kernel_size"),
        dim(text, "hc_mult"), dim(text, "hc_sinkhorn_iters"), dim(text, "index_head_dim"),
        dim(text, "index_n_heads"), dim(text, "index_kpool"), dim(text, "index_topk"),
        dim(text, "max_position_embeddings"), text.at("rms_norm_eps").get<float>(),
        text.at("hc_eps").get<float>(), lin.at("gate_lower_bound").get<float>(),
        text.at("routed_scaling_factor").get<float>(), text.at("swiglu_limit").get<float>(), {}, {}};
    const auto &attention = text.at("layer_types");
    const auto &mlp = text.at("mlp_layer_types");
    const auto &index = text.at("indexer_types");
    if (attention.size() != layers || mlp.size() != layers || index.size() != layers ||
        c.index_top_k % c.index_pool || c.top_k > c.experts ||
        text.at("num_key_value_heads") != c.heads || !std::isfinite(c.rms_eps) || c.rms_eps <= 0 ||
        !std::isfinite(c.hc_eps) || c.hc_eps <= 0 || !std::isfinite(c.decay_lower_bound) ||
        c.decay_lower_bound >= 0 || !std::isfinite(c.expert_scale) || c.expert_scale <= 0 ||
        !std::isfinite(c.swiglu_limit) || c.swiglu_limit <= 0) {
        throw std::invalid_argument("Invalid Flash hybrid geometry");
    }
    for (std::size_t i = 0; i < layers; ++i) {
        if ((attention[i] != "linear_attention" && attention[i] != "deepseek_sparse_attention") ||
            (mlp[i] != "dense" && mlp[i] != "sparse") || index[i] != "full") {
            throw std::invalid_argument("Unsupported Flash layer layout at " + std::to_string(i));
        }
        c.attention.push_back(attention[i] == "linear_attention" ? Attention::kda : Attention::nope_dsa);
        c.use_moe.push_back(mlp[i] == "sparse");
    }
    return c;
}

std::vector<Parameter> stage_parameters(const FlashConfig &c, std::size_t begin, std::size_t end,
                                        bool first, bool last) {
    if (begin >= end || end > c.attention.size() || c.use_moe.size() != c.attention.size() ||
        first != (begin == 0) || last != (end == c.attention.size())) {
        throw std::invalid_argument("Invalid Flash text stage");
    }
    const std::string text = "model.language_model.";
    std::vector<Parameter> out;
    const auto add = [&](const std::string &name, std::vector<std::size_t> shape,
                         Storage type = Storage::bf16) { out.push_back({name, type, std::move(shape)}); };
    const auto mlp = [&](const std::string &prefix, std::size_t width) {
        add(prefix + "gate_proj.weight", {width, c.hidden});
        add(prefix + "up_proj.weight", {width, c.hidden});
        add(prefix + "down_proj.weight", {c.hidden, width});
    };
    if (first) {
        add(text + "embed_tokens.weight", {c.vocab, c.hidden});
    }
    for (auto i = begin; i < end; ++i) {
        const std::string prefix = text + "layers." + std::to_string(i) + ".";
        const auto hc = c.hc_streams * (2 + c.hc_streams);
        for (const auto *block : {"hc_attn_", "hc_ffn_"}) {
            add(prefix + block + "fn", {hc, c.hc_streams * c.hidden});
            add(prefix + block + "base", {hc}, Storage::f32);
            add(prefix + block + "scale", {3}, Storage::f32);
        }
        add(prefix + "input_layernorm.weight", {c.hidden});
        add(prefix + "post_attention_layernorm.weight", {c.hidden});
        const auto attn = prefix + "self_attn.";
        if (c.attention[i] == Attention::kda) {
            const auto width = c.kda_heads * c.kda_dim;
            for (const auto *qkv : {"q", "k", "v"}) {
                add(attn + qkv + "_proj.weight", {width, c.hidden});
                add(attn + qkv + "_conv1d.weight", {width, 1, c.conv_width});
            }
            for (const auto *name : {"f", "g"}) {
                add(attn + name + "_a_proj.weight", {c.kda_dim, c.hidden});
                add(attn + name + "_b_proj.weight", {width, c.kda_dim});
            }
            add(attn + "A_log", {c.kda_heads}, Storage::f32);
            add(attn + "dt_bias", {width}, Storage::f32);
            add(attn + "b_proj.weight", {c.kda_heads, c.hidden});
            add(attn + "o_norm.weight", {c.kda_dim});
            add(attn + "o_proj.weight", {c.hidden, width});
        } else {
            add(attn + "q_a_proj.weight", {c.query_rank, c.hidden});
            add(attn + "q_a_layernorm.weight", {c.query_rank});
            add(attn + "q_b_proj.weight", {c.heads * c.query_dim, c.query_rank});
            add(attn + "kv_a_proj_with_mqa.weight", {c.kv_rank, c.hidden});
            add(attn + "kv_a_layernorm.weight", {c.kv_rank});
            add(attn + "kv_b_proj.weight", {c.heads * (c.query_dim + c.value_dim), c.kv_rank});
            add(attn + "o_proj.weight", {c.hidden, c.heads * c.value_dim});
            add(attn + "indexer.index_kpool_compress_ape", {c.index_pool, c.index_dim});
            add(attn + "indexer.index_kpool_compress_gate", {c.index_dim, c.hidden});
            add(attn + "indexer.k_norm.bias", {c.index_dim});
            add(attn + "indexer.k_norm.weight", {c.index_dim});
            add(attn + "indexer.weights_proj.weight", {c.index_heads, c.hidden});
            add(attn + "indexer.wk.weight", {c.index_dim, c.hidden});
            add(attn + "indexer.wq_b.weight", {c.index_heads * c.index_dim, c.query_rank});
        }
        if (c.use_moe[i]) {
            const auto ff = prefix + "mlp.";
            add(ff + "gate.weight", {c.experts, c.hidden});
            add(ff + "gate.e_score_correction_bias", {c.experts}, Storage::f32);
            mlp(ff + "shared_experts.", c.shared * c.expert_width);
            for (std::size_t expert = 0; expert < c.experts; ++expert) {
                mlp(ff + "experts." + std::to_string(expert) + ".", c.expert_width);
            }
        } else {
            mlp(prefix + "mlp.", c.dense_width);
        }
    }
    if (last) {
        add(text + "norm.weight", {c.hidden});
        add("lm_head.weight", {c.vocab, c.hidden});
    }
    return out;
}

FlashCheckpoint::FlashCheckpoint(fs::path directory)
    : directory_(fs::canonical(directory)),
      shards_(read_json(directory_ / "model.safetensors.index.json").at("weight_map")
                  .get<decltype(shards_)>()) {}

std::vector<TensorSlice> FlashCheckpoint::validate(const std::vector<Parameter> &expected) const {
    std::unordered_map<std::string, ShardHeader> headers;
    std::vector<TensorSlice> slices;
    slices.reserve(expected.size());
    for (const auto &parameter : expected) {
        const auto &file = shards_.at(parameter.name);
        auto found = headers.find(file);
        if (found == headers.end()) {
            const auto path = fs::canonical(directory_ / file);
            if (path.parent_path() != directory_) {
                throw std::runtime_error("Flash shard is outside the checkpoint directory: " + file);
            }
            found = headers.emplace(file, open_shard(path)).first;
        }
        const auto &shard = found->second;
        const auto &tensor = shard.entries.at(parameter.name);
        const auto shape = tensor.at("shape").get<std::vector<std::size_t>>();
        const auto offsets = tensor.at("data_offsets").get<std::vector<std::uint64_t>>();
        const auto bytes = parameter.bytes();
        if (shape != parameter.shape || tensor.at("dtype") != (parameter.type == Storage::bf16 ? "BF16" : "F32") ||
            offsets.size() != 2 || offsets[0] > offsets[1] || offsets[1] > shard.payload ||
            offsets[1] - offsets[0] != bytes) {
            throw std::runtime_error("Checkpoint layout mismatch for " + parameter.name);
        }
        slices.push_back({shard.path, shard.offset + offsets[0], bytes});
    }
    return slices;
}

void FlashCheckpoint::read(const TensorSlice &slice, void *buffer, std::size_t bytes) {
    if (!buffer || slice.bytes != bytes || bytes > std::numeric_limits<std::streamsize>::max() ||
        slice.offset > std::numeric_limits<std::streamoff>::max()) {
        throw std::invalid_argument("Invalid Flash tensor read");
    }
    auto file = std::ifstream(slice.shard, std::ios::binary);
    file.seekg(static_cast<std::streamoff>(slice.offset));
    if (!file.read(static_cast<char *>(buffer), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Truncated Flash tensor in " + slice.shard.string());
    }
}

} // namespace infinilm::models::glm5_next
