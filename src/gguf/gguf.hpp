#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace gungnir {

// GGML tensor quantization types used in GGUF.
enum GGMLType : uint32_t {
    GGML_TYPE_F32    = 0,
    GGML_TYPE_F16    = 1,
    GGML_TYPE_Q4_0   = 2,
    GGML_TYPE_Q4_1   = 3,
    GGML_TYPE_Q5_0   = 6,
    GGML_TYPE_Q5_1   = 7,
    GGML_TYPE_Q8_0   = 8,
    GGML_TYPE_Q8_1   = 9,
    GGML_TYPE_Q2_K   = 10,
    GGML_TYPE_Q3_K   = 11,
    GGML_TYPE_Q4_K   = 12,
    GGML_TYPE_Q5_K   = 13,
    GGML_TYPE_Q6_K   = 14,
    GGML_TYPE_Q8_K   = 15,
    GGML_TYPE_IQ4_NL = 20,
    GGML_TYPE_BF16   = 30,
};

struct GGUFValue {
    using Scalar = std::variant<uint8_t,
                                int8_t,
                                uint16_t,
                                int16_t,
                                uint32_t,
                                int32_t,
                                float,
                                bool,
                                std::string,
                                uint64_t,
                                int64_t,
                                double>;
    using Array  = std::variant<std::vector<uint8_t>,
                                std::vector<int8_t>,
                                std::vector<uint16_t>,
                                std::vector<int16_t>,
                                std::vector<uint32_t>,
                                std::vector<int32_t>,
                                std::vector<float>,
                                std::vector<bool>,
                                std::vector<std::string>,
                                std::vector<uint64_t>,
                                std::vector<int64_t>,
                                std::vector<double>>;

    uint32_t                    type            = 0;
    uint32_t                    array_elem_type = 0;
    std::variant<Scalar, Array> data;

    int64_t             as_int() const;
    uint64_t            as_uint() const;
    double              as_double() const;
    bool                as_bool() const;
    const std::string & as_string() const;

    const std::vector<std::string> & as_string_array() const;
    const std::vector<int32_t> &     as_int32_array() const;
    const std::vector<uint32_t> &    as_uint32_array() const;
    const std::vector<uint64_t> &    as_uint64_array() const;
    const std::vector<int64_t> &     as_int64_array() const;
    const std::vector<bool> &        as_bool_array() const;
};

struct GGUFTensor {
    std::string           name;
    std::vector<uint64_t> dims;        // GGML order: ne[0] = cols, ne[1] = rows, ne[2] = experts
    uint32_t              type   = 0;  // GGMLType
    uint64_t              offset = 0;
    uint64_t              nbytes = 0;
    uint32_t              shard  = 0;
};

// Block size and byte size per block for supported GGML quantization formats.
void ggml_type_info(uint32_t type, uint64_t & block_elems, uint64_t & block_bytes);

// Read exactly `nbytes` from `fd` starting at `file_offset` using pread(2),
// retrying on EINTR and short reads.
void pread_exact(int fd, void * dst, size_t nbytes, uint64_t file_offset);

class GGUFFile {
  public:
    GGUFFile() = default;
    explicit GGUFFile(const std::string & path);
    ~GGUFFile();

    GGUFFile(const GGUFFile &)             = delete;
    GGUFFile & operator=(const GGUFFile &) = delete;
    GGUFFile(GGUFFile && other) noexcept;
    GGUFFile & operator=(GGUFFile && other) noexcept;

    uint32_t version() const { return version_; }

    uint64_t file_size() const { return file_size_; }

    uint64_t tensor_data_offset() const { return data_offset_; }

    uint64_t payload_span_bytes() const { return payload_span_; }

    // A single GPU bank uses offsets relative to shard 0 only.
    bool is_single_file() const { return kv_int("split.count", 1) == 1 && kv_int("split.no", 0) == 0; }

    const uint8_t * mapped_data() const { return mapped_; }

    const uint8_t * tensor_bytes(const GGUFTensor & t) const;

    // Borrowed until close_fd, assignment or destruction; unmapping alone preserves it.
    int      shard_fd(uint32_t shard) const;
    uint64_t tensor_file_offset(const GGUFTensor & t) const;

    // Unmap a shard's mmap region; optionally advise the kernel to drop clean
    // page-cache pages and/or close the underlying file descriptor.
    void unmap_shard(uint32_t shard, bool drop_cache = true, bool close_fd = false);

    // Unmap Shard 0, advise POSIX_FADV_DONTNEED, and close its fd after GPU upload.
    void release_shard0() { unmap_shard(0, true, true); }

    bool              has_kv(const std::string & key) const;
    const GGUFValue & kv(const std::string & key) const;
    int64_t           kv_int(const std::string & key, int64_t fallback) const;
    double            kv_double(const std::string & key, double fallback) const;
    std::string       kv_string(const std::string & key, const std::string & fallback = "") const;

    bool               has_tensor(const std::string & name) const;
    const GGUFTensor & tensor(const std::string & name) const;

    const std::vector<GGUFTensor> & tensors() const { return tensors_; }

    // Synthesize a HuggingFace tokenizer.json buffer from GGUF tokenizer.ggml.* metadata
    // so actual-computer/toks can load directly via toks_load_mem_copy().
    std::string synthesize_tokenizer_json() const;

  private:
    struct Shard {
        int       fd           = -1;
        uint8_t * mapped       = nullptr;
        uint64_t  file_size    = 0;
        uint64_t  data_offset  = 0;
        uint64_t  payload_span = 0;
    };

    int                                        fd_           = -1;
    uint8_t *                                  mapped_       = nullptr;
    uint64_t                                   file_size_    = 0;
    uint32_t                                   version_      = 0;
    uint64_t                                   alignment_    = 32;
    uint64_t                                   data_offset_  = 0;
    uint64_t                                   payload_span_ = 0;
    std::vector<Shard>                         extra_shards_;
    std::unordered_map<std::string, GGUFValue> kv_;
    std::vector<GGUFTensor>                    tensors_;
    std::unordered_map<std::string, size_t>    tensor_index_;

    void load_extra_shard(const std::string & path, uint32_t shard_idx);
    void close();
};

}  // namespace gungnir
