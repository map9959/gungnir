#include "dflash2_gguf.hpp"

#include <algorithm>
#include <stdexcept>

namespace gungnir {

GGUFFile load_qwen4_dflash2(const std::string & path) {
    GGUFFile file(path);
    auto     require = [](bool ok, const std::string & field) {
        if (!ok) {
            throw std::runtime_error("incompatible Qwen4 DFlash2 GGUF: " + field);
        }
    };
    // The converter uses the draft transformer's architecture, not qwen4exp.
    require(file.version() == 3 && file.kv_string("general.architecture") == "qwen3_dflash2", "architecture");
    require(file.kv_int("split.count", 1) == 1 && file.tensors().size() == 81, "expected one file with 81 tensors");
    auto check = [&](const char * key, auto expected) {
        const auto & value  = std::get<GGUFValue::Scalar>(file.kv(key).data);
        const auto * actual = std::get_if<decltype(expected)>(&value);
        require(actual && *actual == expected, key);
    };
    check("general.alignment", 32u);
    check("qwen3.block_count", 5u);
    check("qwen3.embedding_length", 2048u);
    check("qwen3.feed_forward_length", 6144u);
    check("qwen3.attention.head_count", 16u);
    check("qwen3.attention.head_count_kv", 2u);
    check("qwen3.attention.key_length", 128u);
    check("qwen3.attention.value_length", 128u);
    check("qwen3.attention.sliding_window", 2048u);
    check("qwen3.rope.freq_base", 10000000.0f);
    check("qwen3.attention.layer_norm_rms_epsilon", 1.e-6f);
    check("dflash2.block_size", 8u);
    check("dflash2.mask_token_id", 248077u);
    check("dflash2.selector_rank", 256u);
    check("dflash2.selector_top_k", 16u);
    check("dflash2.conv_kernel_size", 2u);
    check("dflash2.conv_group_size", 16u);
    check("dflash2.is_causal", 1u);

    auto tensor = [&](const std::string & name, std::vector<uint64_t> dims, GGMLType type = GGML_TYPE_Q8_0) {
        const auto & t = file.tensor(name);
        require(t.type == type && t.dims == dims, name);
    };
    tensor("fc.weight", { 10240, 2048 });
    tensor("enc.output_norm.weight", { 2048 }, GGML_TYPE_F32);
    tensor("output_norm.weight", { 2048 }, GGML_TYPE_F32);
    tensor("selector_hidden.weight", { 2048, 256 });
    tensor("selector_predecessor.weight", { 256, 248320 });
    tensor("selector_successor.weight", { 256, 248320 });
    for (int layer = 0; layer < 5; ++layer) {
        const auto p = "blk." + std::to_string(layer) + ".";
        for (const auto & sub : { p + "attn_", p + "ffn_" }) {
            tensor(sub + "norm.weight", { 2048 }, GGML_TYPE_F32);
            tensor(sub + "conv_proj.weight", { 2048, 512 });
            tensor(sub + "conv_base", { 2048, 2, 2 }, GGML_TYPE_F32);
        }
        tensor(p + "attn_q.weight", { 2048, 2048 });
        tensor(p + "attn_k.weight", { 2048, 256 });
        tensor(p + "attn_v.weight", { 2048, 256 });
        tensor(p + "attn_output.weight", { 2048, 2048 });
        tensor(p + "attn_q_norm.weight", { 128 }, GGML_TYPE_F32);
        tensor(p + "attn_k_norm.weight", { 128 }, GGML_TYPE_F32);
        tensor(p + "ffn_gate.weight", { 2048, 6144 });
        tensor(p + "ffn_up.weight", { 2048, 6144 });
        tensor(p + "ffn_down.weight", { 6144, 2048 });
    }

    // All 81 sizes are multiples of 32. Require a compact uploadable bank
    // even if the directory is in a different order from the payload.
    auto tensors = file.tensors();
    std::sort(tensors.begin(), tensors.end(), [](const auto & a, const auto & b) { return a.offset < b.offset; });
    uint64_t end = 0;
    for (const auto & t : tensors) {
        require(t.offset == end, "offset of " + t.name);
        end += t.nbytes;
    }
    require(file.file_size() == file.tensor_data_offset() + end, "payload length");
    return file;
}

}  // namespace gungnir
