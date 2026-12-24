#include "gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace gungnir {
namespace {

enum GGUFType : uint32_t {
    GGUF_UINT8   = 0,
    GGUF_INT8    = 1,
    GGUF_UINT16  = 2,
    GGUF_INT16   = 3,
    GGUF_UINT32  = 4,
    GGUF_INT32   = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL    = 7,
    GGUF_STRING  = 8,
    GGUF_ARRAY   = 9,
    GGUF_UINT64  = 10,
    GGUF_INT64   = 11,
    GGUF_FLOAT64 = 12,
};

struct Cursor {
    const uint8_t * data;
    uint64_t        size;
    uint64_t        pos = 0;

    void require_bytes(uint64_t n) const {
        if (n > size - pos) {
            throw std::runtime_error("GGUF truncated unexpectedly");
        }
    }

    template <typename T> T read() {
        require_bytes(sizeof(T));
        T v{};
        std::memcpy(&v, data + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }

    std::string read_string() {
        const uint64_t len = read<uint64_t>();
        require_bytes(len);
        std::string s(reinterpret_cast<const char *>(data + pos), static_cast<size_t>(len));
        pos += len;
        return s;
    }
};

GGUFValue::Scalar read_scalar(Cursor & c, uint32_t type) {
    switch (type) {
        case GGUF_UINT8:
            return c.read<uint8_t>();
        case GGUF_INT8:
            return c.read<int8_t>();
        case GGUF_UINT16:
            return c.read<uint16_t>();
        case GGUF_INT16:
            return c.read<int16_t>();
        case GGUF_UINT32:
            return c.read<uint32_t>();
        case GGUF_INT32:
            return c.read<int32_t>();
        case GGUF_FLOAT32:
            return c.read<float>();
        case GGUF_BOOL:
            return c.read<uint8_t>() != 0;
        case GGUF_STRING:
            return c.read_string();
        case GGUF_UINT64:
            return c.read<uint64_t>();
        case GGUF_INT64:
            return c.read<int64_t>();
        case GGUF_FLOAT64:
            return c.read<double>();
        default:
            throw std::runtime_error("unsupported GGUF scalar type: " + std::to_string(type));
    }
}

template <typename T> std::vector<T> read_pod_array(Cursor & c, uint64_t count) {
    c.require_bytes(count * sizeof(T));
    std::vector<T> out(static_cast<size_t>(count));
    if (count > 0) {
        std::memcpy(out.data(), c.data + c.pos, static_cast<size_t>(count * sizeof(T)));
        c.pos += count * sizeof(T);
    }
    return out;
}

GGUFValue read_value(Cursor & c, uint32_t type) {
    GGUFValue v;
    v.type = type;
    if (type != GGUF_ARRAY) {
        v.data = read_scalar(c, type);
        return v;
    }
    const uint32_t elem_type = c.read<uint32_t>();
    const uint64_t count     = c.read<uint64_t>();
    v.array_elem_type        = elem_type;
    switch (elem_type) {
        case GGUF_UINT8:
            v.data = read_pod_array<uint8_t>(c, count);
            break;
        case GGUF_INT8:
            v.data = read_pod_array<int8_t>(c, count);
            break;
        case GGUF_UINT16:
            v.data = read_pod_array<uint16_t>(c, count);
            break;
        case GGUF_INT16:
            v.data = read_pod_array<int16_t>(c, count);
            break;
        case GGUF_UINT32:
            v.data = read_pod_array<uint32_t>(c, count);
            break;
        case GGUF_INT32:
            v.data = read_pod_array<int32_t>(c, count);
            break;
        case GGUF_FLOAT32:
            v.data = read_pod_array<float>(c, count);
            break;
        case GGUF_UINT64:
            v.data = read_pod_array<uint64_t>(c, count);
            break;
        case GGUF_INT64:
            v.data = read_pod_array<int64_t>(c, count);
            break;
        case GGUF_FLOAT64:
            v.data = read_pod_array<double>(c, count);
            break;
        case GGUF_BOOL:
            {
                c.require_bytes(count);
                std::vector<bool> out(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    out[static_cast<size_t>(i)] = c.data[c.pos++] != 0;
                }
                v.data = std::move(out);
                break;
            }
        case GGUF_STRING:
            {
                std::vector<std::string> out;
                out.reserve(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    out.push_back(c.read_string());
                }
                v.data = std::move(out);
                break;
            }
        default:
            throw std::runtime_error("unsupported GGUF array element type: " + std::to_string(elem_type));
    }
    return v;
}

void append_json_escaped(std::string & out, const std::string & s) {
    out.push_back('"');
    for (unsigned char ch : s) {
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\b':
                out += "\\b";
                break;
            case '\f':
                out += "\\f";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (ch < 0x20) {
                    static const char hex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(ch >> 4) & 0xF]);
                    out.push_back(hex[ch & 0xF]);
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    out.push_back('"');
}

}  // namespace

void ggml_type_info(uint32_t type, uint64_t & block_elems, uint64_t & block_bytes) {
    switch (type) {
        case GGML_TYPE_F32:
            block_elems = 1;
            block_bytes = 4;
            return;
        case GGML_TYPE_F16:
            block_elems = 1;
            block_bytes = 2;
            return;
        case GGML_TYPE_BF16:
            block_elems = 1;
            block_bytes = 2;
            return;
        case GGML_TYPE_Q4_0:
            block_elems = 32;
            block_bytes = 18;
            return;
        case GGML_TYPE_Q4_1:
            block_elems = 32;
            block_bytes = 20;
            return;
        case GGML_TYPE_Q5_0:
            block_elems = 32;
            block_bytes = 22;
            return;
        case GGML_TYPE_Q5_1:
            block_elems = 32;
            block_bytes = 24;
            return;
        case GGML_TYPE_Q8_0:
            block_elems = 32;
            block_bytes = 34;
            return;
        case GGML_TYPE_Q8_1:
            block_elems = 32;
            block_bytes = 36;
            return;
        case GGML_TYPE_Q2_K:
            block_elems = 256;
            block_bytes = 84;
            return;
        case GGML_TYPE_Q3_K:
            block_elems = 256;
            block_bytes = 110;
            return;
        case GGML_TYPE_Q4_K:
            block_elems = 256;
            block_bytes = 144;
            return;
        case GGML_TYPE_Q5_K:
            block_elems = 256;
            block_bytes = 176;
            return;
        case GGML_TYPE_Q6_K:
            block_elems = 256;
            block_bytes = 210;
            return;
        case GGML_TYPE_Q8_K:
            block_elems = 256;
            block_bytes = 292;
            return;
        case GGML_TYPE_IQ4_NL:
            block_elems = 32;
            block_bytes = 18;
            return;
        default:
            throw std::runtime_error("unsupported GGML tensor type: " + std::to_string(type));
    }
}

int64_t GGUFValue::as_int() const {
    const auto & s = std::get<Scalar>(data);
    return std::visit(
        [](const auto & x) -> int64_t {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_integral_v<T> || std::is_floating_point_v<T>) {
                return static_cast<int64_t>(x);
            } else {
                throw std::runtime_error("GGUF value is not numeric");
            }
        },
        s);
}

uint64_t GGUFValue::as_uint() const {
    const auto & s = std::get<Scalar>(data);
    return std::visit(
        [](const auto & x) -> uint64_t {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_integral_v<T> || std::is_floating_point_v<T>) {
                return static_cast<uint64_t>(x);
            } else {
                throw std::runtime_error("GGUF value is not numeric");
            }
        },
        s);
}

double GGUFValue::as_double() const {
    const auto & s = std::get<Scalar>(data);
    return std::visit(
        [](const auto & x) -> double {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_integral_v<T> || std::is_floating_point_v<T>) {
                return static_cast<double>(x);
            } else {
                throw std::runtime_error("GGUF value is not numeric");
            }
        },
        s);
}

bool GGUFValue::as_bool() const {
    return std::get<bool>(std::get<Scalar>(data));
}

const std::string & GGUFValue::as_string() const {
    return std::get<std::string>(std::get<Scalar>(data));
}

const std::vector<std::string> & GGUFValue::as_string_array() const {
    return std::get<std::vector<std::string>>(std::get<Array>(data));
}

const std::vector<int32_t> & GGUFValue::as_int32_array() const {
    return std::get<std::vector<int32_t>>(std::get<Array>(data));
}

const std::vector<uint32_t> & GGUFValue::as_uint32_array() const {
    return std::get<std::vector<uint32_t>>(std::get<Array>(data));
}

const std::vector<uint64_t> & GGUFValue::as_uint64_array() const {
    return std::get<std::vector<uint64_t>>(std::get<Array>(data));
}

const std::vector<int64_t> & GGUFValue::as_int64_array() const {
    return std::get<std::vector<int64_t>>(std::get<Array>(data));
}

const std::vector<bool> & GGUFValue::as_bool_array() const {
    return std::get<std::vector<bool>>(std::get<Array>(data));
}

GGUFFile::GGUFFile(const std::string & path) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("failed to open GGUF: " + path);
    }

    struct stat st {};

    if (::fstat(fd_, &st) != 0 || st.st_size < 24) {
        close();
        throw std::runtime_error("invalid GGUF file size: " + path);
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    void * ptr = ::mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        close();
        throw std::runtime_error("mmap failed for GGUF: " + path);
    }
    mapped_ = static_cast<uint8_t *>(ptr);

    try {
        Cursor c{ mapped_, file_size_, 0 };
        c.require_bytes(4);
        if (std::memcmp(mapped_, "GGUF", 4) != 0) {
            throw std::runtime_error("bad GGUF magic in: " + path);
        }
        c.pos    = 4;
        version_ = c.read<uint32_t>();
        if (version_ != 2 && version_ != 3) {
            throw std::runtime_error("unsupported GGUF version: " + std::to_string(version_));
        }
        const uint64_t n_tensors = c.read<uint64_t>();
        const uint64_t n_kv      = c.read<uint64_t>();

        kv_.reserve(static_cast<size_t>(n_kv));
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key  = c.read_string();
            uint32_t    type = c.read<uint32_t>();
            kv_.emplace(std::move(key), read_value(c, type));
        }
        if (has_kv("general.alignment")) {
            alignment_ = kv("general.alignment").as_uint();
            if (alignment_ == 0) {
                alignment_ = 32;
            }
        }

        tensors_.reserve(static_cast<size_t>(n_tensors));
        tensor_index_.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GGUFTensor t;
            t.name               = c.read_string();
            const uint32_t ndims = c.read<uint32_t>();
            if (ndims == 0 || ndims > 4) {
                throw std::runtime_error("invalid tensor rank in GGUF: " + t.name);
            }
            t.dims.resize(ndims);
            uint64_t rows = 1;
            for (uint32_t d = 0; d < ndims; ++d) {
                t.dims[d] = c.read<uint64_t>();
                if (d > 0) {
                    rows *= t.dims[d];
                }
            }
            t.type               = c.read<uint32_t>();
            t.offset             = c.read<uint64_t>();
            uint64_t block_elems = 0, block_bytes = 0;
            ggml_type_info(t.type, block_elems, block_bytes);
            if (t.dims[0] % block_elems != 0) {
                throw std::runtime_error("tensor row width not divisible by quant block size: " + t.name);
            }
            t.nbytes = (t.dims[0] / block_elems) * block_bytes * rows;
            tensor_index_.emplace(t.name, tensors_.size());
            tensors_.push_back(std::move(t));
        }

        const uint64_t rem = c.pos % alignment_;
        data_offset_       = rem ? (c.pos + (alignment_ - rem)) : c.pos;
        payload_span_      = 0;
        for (const auto & t : tensors_) {
            const uint64_t end = t.offset + t.nbytes;
            if (data_offset_ + end > file_size_) {
                throw std::runtime_error("GGUF tensor exceeds file size: " + t.name);
            }
            payload_span_ = std::max(payload_span_, end);
        }

        // Auto-discover and mmap additional GGUF split shards (e.g., -00002-of-00002.gguf).
        const int64_t split_count = kv_int("split.count", 1);
        const int64_t split_no    = kv_int("split.no", 0);
        if (split_count > 1 && split_no == 0) {
            const std::string tag = "-00001-of-";
            const size_t      pos = path.rfind(tag);
            if (pos != std::string::npos) {
                const std::string prefix = path.substr(0, pos);
                const std::string suffix = path.substr(pos + tag.size());
                for (int64_t s = 1; s < split_count; ++s) {
                    char num[16];
                    std::snprintf(num, sizeof(num), "-%05lld-of-", static_cast<long long>(s + 1));
                    load_extra_shard(prefix + num + suffix, static_cast<uint32_t>(s));
                }
            }
        }
    } catch (...) {
        close();
        throw;
    }
}

void GGUFFile::load_extra_shard(const std::string & path, uint32_t shard_idx) {
    Shard sh{};
    sh.fd = ::open(path.c_str(), O_RDONLY);
    if (sh.fd < 0) {
        throw std::runtime_error("failed to open GGUF split shard: " + path);
    }

    struct stat st {};

    if (::fstat(sh.fd, &st) != 0 || st.st_size < 24) {
        ::close(sh.fd);
        throw std::runtime_error("invalid GGUF split shard size: " + path);
    }
    sh.file_size = static_cast<uint64_t>(st.st_size);
    void * ptr   = ::mmap(nullptr, static_cast<size_t>(sh.file_size), PROT_READ, MAP_PRIVATE, sh.fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(sh.fd);
        throw std::runtime_error("mmap failed for GGUF split shard: " + path);
    }
    sh.mapped = static_cast<uint8_t *>(ptr);
    extra_shards_.push_back(sh);

    Cursor c{ sh.mapped, sh.file_size, 0 };
    c.require_bytes(4);
    if (std::memcmp(sh.mapped, "GGUF", 4) != 0) {
        throw std::runtime_error("bad GGUF magic in split shard: " + path);
    }
    c.pos              = 4;
    const uint32_t ver = c.read<uint32_t>();
    if (ver != 2 && ver != 3) {
        throw std::runtime_error("unsupported GGUF version in split shard: " + std::to_string(ver));
    }
    const uint64_t n_tensors = c.read<uint64_t>();
    const uint64_t n_kv      = c.read<uint64_t>();
    uint64_t       align     = alignment_;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key  = c.read_string();
        uint32_t    type = c.read<uint32_t>();
        GGUFValue   val  = read_value(c, type);
        if (key == "general.alignment") {
            const uint64_t a = val.as_uint();
            if (a != 0) {
                align = a;
            }
        }
    }
    const size_t first_idx = tensors_.size();
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensor t;
        t.name               = c.read_string();
        const uint32_t ndims = c.read<uint32_t>();
        if (ndims == 0 || ndims > 4) {
            throw std::runtime_error("invalid tensor rank in GGUF split shard: " + t.name);
        }
        t.dims.resize(ndims);
        uint64_t rows = 1;
        for (uint32_t d = 0; d < ndims; ++d) {
            t.dims[d] = c.read<uint64_t>();
            if (d > 0) {
                rows *= t.dims[d];
            }
        }
        t.type               = c.read<uint32_t>();
        t.offset             = c.read<uint64_t>();
        t.shard              = shard_idx;
        uint64_t block_elems = 0, block_bytes = 0;
        ggml_type_info(t.type, block_elems, block_bytes);
        if (t.dims[0] % block_elems != 0) {
            throw std::runtime_error("tensor row width not divisible by quant block size: " + t.name);
        }
        t.nbytes = (t.dims[0] / block_elems) * block_bytes * rows;
        tensor_index_.emplace(t.name, tensors_.size());
        tensors_.push_back(std::move(t));
    }
    const uint64_t rem               = c.pos % align;
    extra_shards_.back().data_offset = rem ? (c.pos + (align - rem)) : c.pos;
    uint64_t span                    = 0;
    for (size_t i = first_idx; i < tensors_.size(); ++i) {
        const uint64_t end = tensors_[i].offset + tensors_[i].nbytes;
        if (extra_shards_.back().data_offset + end > sh.file_size) {
            throw std::runtime_error("GGUF split tensor exceeds file size: " + tensors_[i].name);
        }
        span = std::max(span, end);
    }
    extra_shards_.back().payload_span = span;
}

GGUFFile::~GGUFFile() {
    close();
}

GGUFFile::GGUFFile(GGUFFile && other) noexcept :
    fd_(other.fd_),
    mapped_(other.mapped_),
    file_size_(other.file_size_),
    version_(other.version_),
    alignment_(other.alignment_),
    data_offset_(other.data_offset_),
    payload_span_(other.payload_span_),
    extra_shards_(std::move(other.extra_shards_)),
    kv_(std::move(other.kv_)),
    tensors_(std::move(other.tensors_)),
    tensor_index_(std::move(other.tensor_index_)) {
    other.fd_     = -1;
    other.mapped_ = nullptr;
}

GGUFFile & GGUFFile::operator=(GGUFFile && other) noexcept {
    if (this != &other) {
        close();
        fd_           = other.fd_;
        mapped_       = other.mapped_;
        file_size_    = other.file_size_;
        version_      = other.version_;
        alignment_    = other.alignment_;
        data_offset_  = other.data_offset_;
        payload_span_ = other.payload_span_;
        extra_shards_ = std::move(other.extra_shards_);
        kv_           = std::move(other.kv_);
        tensors_      = std::move(other.tensors_);
        tensor_index_ = std::move(other.tensor_index_);
        other.fd_     = -1;
        other.mapped_ = nullptr;
    }
    return *this;
}

void GGUFFile::close() {
    for (auto & sh : extra_shards_) {
        if (sh.mapped) {
            ::munmap(sh.mapped, static_cast<size_t>(sh.file_size));
            sh.mapped = nullptr;
        }
        if (sh.fd >= 0) {
            ::close(sh.fd);
            sh.fd = -1;
        }
    }
    extra_shards_.clear();
    if (mapped_) {
        ::munmap(mapped_, static_cast<size_t>(file_size_));
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

const uint8_t * GGUFFile::tensor_bytes(const GGUFTensor & t) const {
    if (t.shard == 0) {
        if (!mapped_) {
            throw std::runtime_error("GGUF shard 0 is unmapped: " + t.name);
        }
        return mapped_ + data_offset_ + t.offset;
    }
    const Shard & sh = extra_shards_.at(t.shard - 1);
    if (!sh.mapped) {
        throw std::runtime_error("GGUF split shard is unmapped: " + t.name);
    }
    return sh.mapped + sh.data_offset + t.offset;
}

int GGUFFile::shard_fd(uint32_t shard) const {
    if (shard == 0) {
        return fd_;
    }
    return extra_shards_.at(shard - 1).fd;
}

uint64_t GGUFFile::tensor_file_offset(const GGUFTensor & t) const {
    if (t.shard == 0) {
        return data_offset_ + t.offset;
    }
    const Shard & sh = extra_shards_.at(t.shard - 1);
    return sh.data_offset + t.offset;
}

void GGUFFile::unmap_shard(uint32_t shard, bool drop_cache, bool close_fd) {
    if (shard == 0) {
        if (mapped_) {
            ::munmap(mapped_, static_cast<size_t>(file_size_));
            mapped_ = nullptr;
        }
        if (drop_cache && fd_ >= 0) {
            (void) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        }
        if (close_fd && fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        return;
    }
    Shard & sh = extra_shards_.at(shard - 1);
    if (sh.mapped) {
        ::munmap(sh.mapped, static_cast<size_t>(sh.file_size));
        sh.mapped = nullptr;
    }
    if (drop_cache && sh.fd >= 0) {
        (void) ::posix_fadvise(sh.fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (close_fd && sh.fd >= 0) {
        ::close(sh.fd);
        sh.fd = -1;
    }
}

void pread_exact(int fd, void * dst, size_t nbytes, uint64_t file_offset) {
    auto *   out = static_cast<uint8_t *>(dst);
    size_t   rem = nbytes;
    uint64_t off = file_offset;
    while (rem > 0) {
        const ssize_t got = ::pread(fd, out, rem, static_cast<off_t>(off));
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("pread failed: ") + std::strerror(errno));
        }
        if (got == 0) {
            throw std::runtime_error("unexpected EOF in pread");
        }
        out += static_cast<size_t>(got);
        off += static_cast<uint64_t>(got);
        rem -= static_cast<size_t>(got);
    }
}

bool GGUFFile::has_kv(const std::string & key) const {
    return kv_.find(key) != kv_.end();
}

const GGUFValue & GGUFFile::kv(const std::string & key) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) {
        throw std::runtime_error("missing GGUF key: " + key);
    }
    return it->second;
}

int64_t GGUFFile::kv_int(const std::string & key, int64_t fallback) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? fallback : it->second.as_int();
}

double GGUFFile::kv_double(const std::string & key, double fallback) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? fallback : it->second.as_double();
}

std::string GGUFFile::kv_string(const std::string & key, const std::string & fallback) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? fallback : it->second.as_string();
}

bool GGUFFile::has_tensor(const std::string & name) const {
    return tensor_index_.find(name) != tensor_index_.end();
}

const GGUFTensor & GGUFFile::tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) {
        throw std::runtime_error("missing GGUF tensor: " + name);
    }
    return tensors_[it->second];
}

std::string GGUFFile::synthesize_tokenizer_json() const {
    const std::string model_type = kv_string("tokenizer.ggml.model");
    if (model_type != "gpt2") {
        throw std::runtime_error("GGUF tokenizer synthesis currently supports byte-level BPE (gpt2), found: " +
                                 model_type + "; pass --tokenizer /path/to/tokenizer.json instead");
    }
    const auto &                 tokens = kv("tokenizer.ggml.tokens").as_string_array();
    const auto &                 merges = kv("tokenizer.ggml.merges").as_string_array();
    const std::vector<int32_t> * types =
        has_kv("tokenizer.ggml.token_type") ? &kv("tokenizer.ggml.token_type").as_int32_array() : nullptr;

    // Qwen2 / Qwen3 / Qwen3.5 byte-level BPE pre-tokenizer regex (runs on toks compiled AVX2 scanner).
    const std::string qwen_regex =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
        " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

    std::string json;
    json.reserve(tokens.size() * 24 + merges.size() * 20 + 4096);
    json += "{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[";

    bool first_added = true;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t tt = types ? (*types)[i] : 1;
        // GGML token types: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
        if (tt == 3 || tt == 4) {
            if (tokens[i].empty()) {
                continue;
            }
            if (!first_added) {
                json.push_back(',');
            }
            first_added = false;
            json += "{\"id\":";
            json += std::to_string(i);
            json += ",\"content\":";
            append_json_escaped(json, tokens[i]);
            json += ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":";
            json += (tt == 3 ? "true" : "false");
            json.push_back('}');
        }
    }

    json += "],\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[";
    json += "{\"type\":\"Split\",\"pattern\":{\"Regex\":";
    append_json_escaped(json, qwen_regex);
    json += "},\"behavior\":\"Isolated\",\"invert\":false},";
    json += "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false}";
    json += "]},\"post_processor\":null,";
    json += "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":true,\"trim_offsets\":true,\"use_regex\":true},";
    json += "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,\"continuing_subword_prefix\":\"\",";
    json += "\"end_of_word_suffix\":\"\",\"fuse_unk\":false,\"byte_fallback\":false,\"ignore_merges\":false,";
    json += "\"vocab\":{";

    bool first_vocab = true;
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int32_t tt = types ? (*types)[i] : 1;
        if (tt == 3 || tt == 4 || tt == 5) {
            continue;
        }
        if (!first_vocab) {
            json.push_back(',');
        }
        first_vocab = false;
        append_json_escaped(json, tokens[i]);
        json.push_back(':');
        json += std::to_string(i);
    }

    json += "},\"merges\":[";
    for (size_t i = 0; i < merges.size(); ++i) {
        if (i > 0) {
            json.push_back(',');
        }
        append_json_escaped(json, merges[i]);
    }
    json += "]}}";
    return json;
}

}  // namespace gungnir
