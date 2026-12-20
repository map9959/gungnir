#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace gungnir::npu {

struct XdnaDeviceInfo {
    bool        available = false;
    std::string device_path;
    uint32_t    aie_major    = 0;
    uint32_t    aie_minor    = 0;
    uint16_t    cols         = 0;
    uint16_t    rows         = 0;
    uint16_t    core_rows    = 0;
    uint16_t    mem_rows     = 0;
    uint16_t    shim_rows    = 0;
    uint32_t    fw_major     = 0;
    uint32_t    fw_minor     = 0;
    uint32_t    fw_patch     = 0;
    uint32_t    fw_build     = 0;
    uint32_t    mp_npu_mhz   = 0;
    uint32_t    h_clock_mhz  = 0;
    uint64_t    npu_tops_max = 0;
    uint64_t    npu_clk_max  = 0;
    uint64_t    npu_task_max = 0;
};

struct SharedBo {
    uint32_t handle     = 0;
    size_t   size       = 0;
    uint64_t map_offset = 0;
    uint64_t xdna_addr  = 0;
    void *   mapped     = nullptr;
};

struct OffloadDecision {
    bool         use_npu = false;
    const char * reason  = "gpu_default";
};

// Native Linux amdxdna DRM (/dev/accel/accel0) interface for Strix Halo XDNA2 NPU.
// Provides hardware discovery, coherent shared BO allocation/sync, and prefill offload planning
// with clean fallback to the GPU BF16 WMMA path when no AIE2P kernel binary is loaded.
class XdnaNpu {
  public:
    XdnaNpu() = default;
    ~XdnaNpu();

    XdnaNpu(const XdnaNpu &)             = delete;
    XdnaNpu & operator=(const XdnaNpu &) = delete;

    static XdnaDeviceInfo probe(const char * device_path = "/dev/accel/accel0");

    bool open(const char * device_path = "/dev/accel/accel0");
    void close();

    bool is_open() const { return fd_ >= 0; }

    const XdnaDeviceInfo & info() const { return info_; }

    // Allocate/free/sync a host-mappable AMDXDNA_BO_SHARE buffer in unified LPDDR5X memory.
    bool alloc_shared_bo(size_t bytes, SharedBo & out) const;
    void free_shared_bo(SharedBo & bo) const;
    bool sync_bo(const SharedBo & bo, bool to_device) const;

    // Evaluate whether a prefill projection [M, K] x [N, K]^T can be dispatched to XDNA2 NPU.
    OffloadDecision plan_prefill_gemm(int m, int k, int n, bool has_aie_binary = false) const;

  private:
    int            fd_ = -1;
    XdnaDeviceInfo info_{};
};

}  // namespace gungnir::npu
