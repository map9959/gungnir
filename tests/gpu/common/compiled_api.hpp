#pragma once
// Keep the existing white-box fixture/oracle, but execute public operations
// inside the compiled shared library, even when the executable defines them too.
#if defined(GUNGNIR_COMPILED_TRUNK) || defined(GUNGNIR_COMPILED_MTP)
#    include <dlfcn.h>

template <class T> T compiled_api(const char * name) {
    static void * library = dlopen(GUNGNIR_TEST_LIBRARY, RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        throw std::runtime_error(dlerror());
    }
    auto p = dlsym(library, name);
    if (!p) {
        throw std::runtime_error(dlerror());
    }
    return reinterpret_cast<T>(p);
}
#endif
#ifdef GUNGNIR_COMPILED_TRUNK
void compiled_reset(MK4Handle * h, int origin = 0) {
    compiled_api<decltype(&mk4_reset)>("_ZN7gungnir9mk4_resetEPNS_9MK4HandleEi")(h, origin);
}

#    define mk4_create  compiled_api<decltype(&mk4_create)>("_ZN7gungnir10mk4_createEi")
#    define mk4_verify  compiled_api<decltype(&mk4_verify)>("_ZN7gungnir10mk4_verifyEPNS_9MK4HandleEPKiiiiPfPiS4_")
#    define mk4_destroy compiled_api<decltype(&mk4_destroy)>("_ZN7gungnir11mk4_destroyEPNS_9MK4HandleE")
#    define mk4_finalize \
        compiled_api<decltype(&mk4_finalize)>("_ZN7gungnir12mk4_finalizeEPNS_9MK4HandleENS_6MatrixES2_PKf")
#    define mk4_set_layer compiled_api<decltype(&mk4_set_layer)>("_ZN7gungnir13mk4_set_layerEPNS_9MK4HandleEib")
#    define mk4_set_matrix \
        compiled_api<decltype(&mk4_set_matrix)>("_ZN7gungnir14mk4_set_matrixEPNS_9MK4HandleEiiNS_6MatrixE")
#    define mk4_set_vector   compiled_api<decltype(&mk4_set_vector)>("_ZN7gungnir14mk4_set_vectorEPNS_9MK4HandleEiiPv")
#    define mk4_sync         compiled_api<decltype(&mk4_sync)>("_ZN7gungnir8mk4_syncEPNS_9MK4HandleE")
#    define mk4_reset        compiled_reset
#    define mk4_stats        compiled_api<decltype(&mk4_stats)>("_ZN7gungnir9mk4_statsEPNS_9MK4HandleE")
#    define g_m4_trunk_stats compiled_api<decltype(&g_m4_trunk_stats)>("g_m4_trunk_stats")
#endif
#ifdef GUNGNIR_COMPILED_MTP
void compiled_reset(MTPHandle * h, int origin = 0) {
    compiled_api<decltype(&mtp_reset)>("_ZN7gungnir9mtp_resetEPNS_9MTPHandleEi")(h, origin);
}

#    define mtp_create compiled_api<decltype(&mtp_create)>("_ZN7gungnir10mtp_createEi")
#    define mtp_finalize \
        compiled_api<decltype(&mtp_finalize)>("_ZN7gungnir12mtp_finalizeEPNS_9MTPHandleENS_6MatrixES2_PKf")
#    define mtp_set_matrix \
        compiled_api<decltype(&mtp_set_matrix)>("_ZN7gungnir14mtp_set_matrixEPNS_9MTPHandleEiNS_6MatrixE")
#    define mtp_set_vector compiled_api<decltype(&mtp_set_vector)>("_ZN7gungnir14mtp_set_vectorEPNS_9MTPHandleEiPKf")
#    define mtp_step       compiled_api<decltype(&mtp_step)>("_ZN7gungnir8mtp_stepEPNS_9MTPHandleEiiPKfPfS4_Pi")
#    define mtp_step_device \
        compiled_api<decltype(&mtp_step_device)>("_ZN7gungnir15mtp_step_deviceEPNS_9MTPHandleEPKiiPKfPfS6_Pi")
#    define mtp_batch_device                       \
        compiled_api<decltype(&mtp_batch_device)>( \
            "_ZN7gungnir16mtp_batch_deviceEPNS_9MTPHandleEPKiiPKfiPfS6_PiNS_11MTPHeadModeE")
#    define mtp_reset       compiled_reset
#    define mtp_rewind      compiled_api<decltype(&mtp_rewind)>("_ZN7gungnir10mtp_rewindEPNS_9MTPHandleEi")
#    define mtp_sync        compiled_api<decltype(&mtp_sync)>("_ZN7gungnir8mtp_syncEPNS_9MTPHandleE")
#    define mtp_stats_count compiled_api<decltype(&mtp_stats_count)>("_ZN7gungnir15mtp_stats_countEPKNS_9MTPHandleE")
#    define mtp_stats_read \
        compiled_api<decltype(&mtp_stats_read)>("_ZN7gungnir14mtp_stats_readEPNS_9MTPHandleEPNS_8MTPStatsEm")
#    define mtp_batch_resources compiled_api<decltype(&mtp_batch_resources)>("_ZN7gungnir19mtp_batch_resourcesEv")
#    define g_mtp_batch_device  compiled_api<decltype(&g_mtp_batch_device)>("g_mtp_batch_device")
#    define g_mtp_step          compiled_api<decltype(&g_mtp_step)>("g_mtp_step")
#    define g_mtp_rewind        compiled_api<decltype(&g_mtp_rewind)>("g_mtp_rewind")
#    define g_mtp_stats_read    compiled_api<decltype(&g_mtp_stats_read)>("g_mtp_stats_read")
#endif
