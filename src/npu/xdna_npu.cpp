#include "xdna_npu.hpp"

#include <cstring>

#if defined(__linux__) && __has_include(<drm/amdxdna_accel.h>) && __has_include(<drm/drm.h>)
#    define GUNGNIR_HAS_AMDXDNA 1
#    include <drm/amdxdna_accel.h>
#    include <drm/drm.h>
#    include <fcntl.h>
#    include <sys/ioctl.h>
#    include <sys/mman.h>
#    include <unistd.h>
#else
#    define GUNGNIR_HAS_AMDXDNA 0
#endif

namespace gungnir::npu {

namespace {

#if GUNGNIR_HAS_AMDXDNA
template <typename T> bool query_xdna_info(int fd, uint32_t param, T & out) {
    std::memset(&out, 0, sizeof(T));
    amdxdna_drm_get_info req{};
    req.param       = param;
    req.buffer_size = static_cast<uint32_t>(sizeof(T));
    req.buffer      = reinterpret_cast<uint64_t>(&out);
    return ::ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &req) == 0;
}

XdnaDeviceInfo query_fd(int fd, const char * path) {
    XdnaDeviceInfo info{};
    info.device_path = path ? path : "";
    if (fd < 0) {
        return info;
    }

    amdxdna_drm_query_aie_metadata aie{};
    if (query_xdna_info(fd, DRM_AMDXDNA_QUERY_AIE_METADATA, aie)) {
        info.available = true;
        info.aie_major = aie.version.major;
        info.aie_minor = aie.version.minor;
        info.cols      = aie.cols;
        info.rows      = aie.rows;
        info.core_rows = aie.core.row_count;
        info.mem_rows  = aie.mem.row_count;
        info.shim_rows = aie.shim.row_count;
    }

    amdxdna_drm_query_firmware_version fw{};
    if (query_xdna_info(fd, DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, fw)) {
        info.available = true;
        info.fw_major  = fw.major;
        info.fw_minor  = fw.minor;
        info.fw_patch  = fw.patch;
        info.fw_build  = fw.build;
    }

    amdxdna_drm_query_clock_metadata clk{};
    if (query_xdna_info(fd, DRM_AMDXDNA_QUERY_CLOCK_METADATA, clk)) {
        info.mp_npu_mhz  = clk.mp_npu_clock.freq_mhz;
        info.h_clock_mhz = clk.h_clock.freq_mhz;
    }

    amdxdna_drm_get_resource_info res{};
    if (query_xdna_info(fd, DRM_AMDXDNA_QUERY_RESOURCE_INFO, res)) {
        info.npu_tops_max = res.npu_tops_max;
        info.npu_clk_max  = res.npu_clk_max;
        info.npu_task_max = res.npu_task_max;
    }

    return info;
}
#endif

}  // namespace

XdnaNpu::~XdnaNpu() {
    close();
}

XdnaDeviceInfo XdnaNpu::probe(const char * device_path) {
#if GUNGNIR_HAS_AMDXDNA
    const char * path = (device_path && device_path[0]) ? device_path : "/dev/accel/accel0";
    const int    fd   = ::open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        return XdnaDeviceInfo{};
    }
    XdnaDeviceInfo info = query_fd(fd, path);
    ::close(fd);
    return info;
#else
    (void) device_path;
    return XdnaDeviceInfo{};
#endif
}

bool XdnaNpu::open(const char * device_path) {
    close();
#if GUNGNIR_HAS_AMDXDNA
    const char * path = (device_path && device_path[0]) ? device_path : "/dev/accel/accel0";
    fd_               = ::open(path, O_RDWR | O_CLOEXEC);
    if (fd_ < 0) {
        return false;
    }
    info_ = query_fd(fd_, path);
    if (!info_.available) {
        close();
        return false;
    }
    return true;
#else
    (void) device_path;
    return false;
#endif
}

void XdnaNpu::close() {
#if GUNGNIR_HAS_AMDXDNA
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    info_ = XdnaDeviceInfo{};
}

bool XdnaNpu::alloc_shared_bo(size_t bytes, SharedBo & out) const {
    out = SharedBo{};
#if GUNGNIR_HAS_AMDXDNA
    if (fd_ < 0 || bytes == 0) {
        return false;
    }
    const size_t          aligned = (bytes + 4095u) & ~size_t(4095u);
    amdxdna_drm_create_bo cbo{};
    cbo.size = aligned;
    cbo.type = AMDXDNA_BO_SHARE;
    if (::ioctl(fd_, DRM_IOCTL_AMDXDNA_CREATE_BO, &cbo) != 0) {
        return false;
    }
    amdxdna_drm_get_bo_info binfo{};
    binfo.handle = cbo.handle;
    if (::ioctl(fd_, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &binfo) != 0) {
        drm_gem_close gc{};
        gc.handle = cbo.handle;
        (void) ::ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &gc);
        return false;
    }
    void * ptr =
        ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, static_cast<off_t>(binfo.map_offset));
    if (ptr == MAP_FAILED) {
        drm_gem_close gc{};
        gc.handle = cbo.handle;
        (void) ::ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &gc);
        return false;
    }
    out.handle     = cbo.handle;
    out.size       = aligned;
    out.map_offset = binfo.map_offset;
    out.xdna_addr  = binfo.xdna_addr;
    out.mapped     = ptr;
    return true;
#else
    (void) bytes;
    return false;
#endif
}

void XdnaNpu::free_shared_bo(SharedBo & bo) const {
#if GUNGNIR_HAS_AMDXDNA
    if (bo.mapped && bo.mapped != MAP_FAILED && bo.size > 0) {
        ::munmap(bo.mapped, bo.size);
    }
    if (fd_ >= 0 && bo.handle != 0) {
        drm_gem_close gc{};
        gc.handle = bo.handle;
        (void) ::ioctl(fd_, DRM_IOCTL_GEM_CLOSE, &gc);
    }
#endif
    bo = SharedBo{};
}

bool XdnaNpu::sync_bo(const SharedBo & bo, bool to_device) const {
#if GUNGNIR_HAS_AMDXDNA
    if (fd_ < 0 || bo.handle == 0 || bo.size == 0) {
        return false;
    }
    amdxdna_drm_sync_bo sbo{};
    sbo.handle    = bo.handle;
    sbo.direction = to_device ? SYNC_DIRECT_TO_DEVICE : SYNC_DIRECT_FROM_DEVICE;
    sbo.offset    = 0;
    sbo.size      = bo.size;
    return ::ioctl(fd_, DRM_IOCTL_AMDXDNA_SYNC_BO, &sbo) == 0;
#else
    (void) bo;
    (void) to_device;
    return false;
#endif
}

OffloadDecision XdnaNpu::plan_prefill_gemm(int m, int k, int n, bool has_aie_binary) const {
    if (!info_.available || !is_open()) {
        return { false, "xdna2_unavailable_fallback_gpu" };
    }
    if (!has_aie_binary) {
        return { false, "no_aie2p_xclbin_loaded_fallback_gpu" };
    }
    if (m < 256 || k < 256 || n < 256 || (k % 64) != 0 || (n % 64) != 0) {
        return { false, "shape_below_npu_tile_threshold_fallback_gpu" };
    }
    return { true, "xdna2_prefill_gemm_eligible" };
}

}  // namespace gungnir::npu
