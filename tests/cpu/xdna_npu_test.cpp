#include "xdna_npu.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>

int main() {
    using namespace gungnir::npu;

    const XdnaDeviceInfo info = XdnaNpu::probe();
    if (!info.available) {
        std::printf("xdna-npu-test: /dev/accel/accel0 not available on this host; verifying graceful fallback.\n");
        XdnaNpu npu;
        auto    dec = npu.plan_prefill_gemm(2048, 2048, 4096, true);
        if (dec.use_npu) {
            throw std::runtime_error("expected GPU fallback when XDNA2 device is absent");
        }
        std::printf("xdna-npu-test: PASS (fallback=%s)\n", dec.reason);
        return 0;
    }

    std::printf(
        "xdna-npu-test: XDNA2 detected at %s | AIE v%u.%u (%ux%u, core=%u mem=%u shim=%u) | "
        "FW %u.%u.%u.%u | MP-NPU=%u MHz HCLK=%u MHz | max_TOPS=%llu\n",
        info.device_path.c_str(), info.aie_major, info.aie_minor, info.cols, info.rows, info.core_rows, info.mem_rows,
        info.shim_rows, info.fw_major, info.fw_minor, info.fw_patch, info.fw_build, info.mp_npu_mhz, info.h_clock_mhz,
        static_cast<unsigned long long>(info.npu_tops_max));

    XdnaNpu npu;
    if (!npu.open()) {
        throw std::runtime_error("failed to open live /dev/accel/accel0");
    }

    // Verify coherent AMDXDNA_BO_SHARE allocation, mmap read/write, sync, and teardown.
    SharedBo bo{};
    if (!npu.alloc_shared_bo(65536, bo)) {
        throw std::runtime_error("AMDXDNA_BO_SHARE allocation failed on live XDNA2 device");
    }
    auto * bytes = static_cast<uint8_t *>(bo.mapped);
    for (size_t i = 0; i < 4096; ++i) {
        bytes[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }
    if (!npu.sync_bo(bo, true) || !npu.sync_bo(bo, false)) {
        npu.free_shared_bo(bo);
        throw std::runtime_error("DRM_IOCTL_AMDXDNA_SYNC_BO failed");
    }
    for (size_t i = 0; i < 4096; ++i) {
        if (bytes[i] != static_cast<uint8_t>((i * 37u + 13u) & 0xFFu)) {
            npu.free_shared_bo(bo);
            throw std::runtime_error("AMDXDNA_BO_SHARE coherency mismatch");
        }
    }
    npu.free_shared_bo(bo);

    // Verify offload planner: falls back to GPU without loaded AIE2P xclbin, eligible once binary is provided.
    const auto d_no_bin = npu.plan_prefill_gemm(2048, 2048, 4096, false);
    const auto d_small  = npu.plan_prefill_gemm(32, 2048, 4096, true);
    const auto d_ready  = npu.plan_prefill_gemm(2048, 2048, 4096, true);
    if (d_no_bin.use_npu || d_small.use_npu || !d_ready.use_npu) {
        throw std::runtime_error("unexpected XDNA2 prefill offload planner decision");
    }

    std::printf("xdna-npu-test: PASS (shared BO 64 KiB coherent sync verified; planner=%s)\n", d_ready.reason);
    return 0;
}
