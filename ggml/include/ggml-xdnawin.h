//
// ggml-xdnawin: AMD AI-attached NPU (XDNA1 / XDNA2) backend
//
// The compute side of this backend is an offline AOT artifact (xclbin for the XRT
// runtime, xmlc for XAERERT): operand extents are compile-time template arguments
// of the generated kernels (super_gemm<4096, 0>), so a node that misses the
// geometry table has no NPU plan and must not be offloaded.
//

#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// handles are plain ggml handles; the aliases only name them for this backend
typedef ggml_backend_dev_t         ggml_backend_xdnawin_device_t;
typedef ggml_backend_buffer_t      ggml_backend_xdnawin_buffer_t;
typedef ggml_backend_buffer_type_t ggml_backend_xdnawin_buffer_type_t;

// one kernel slot baked into an offline artifact
struct ggml_xdnawin_geom {
    int32_t M;       // rows per submission (compile-time, 0 = runtime M)
    int32_t N;       // output features
    int32_t K;       // reduction depth
    int32_t variant; // 0 = int16 operand family, 1 = int8 operand family
    char    fn[GGML_MAX_NAME]; // kernel name in the artifact
};

// buffers
GGML_BACKEND_API ggml_backend_xdnawin_buffer_t ggml_backend_xdnawin_buffer_alloc(ggml_backend_xdnawin_buffer_type_t buft, size_t size);
GGML_BACKEND_API ggml_backend_xdnawin_buffer_t ggml_backend_xdnawin_buffer_alloc_n(ggml_backend_xdnawin_buffer_type_t buft, size_t n, size_t size);
GGML_BACKEND_API size_t ggml_backend_xdnawin_buffer_get_alignment(ggml_backend_xdnawin_buffer_type_t buft);
GGML_BACKEND_API size_t ggml_backend_xdnawin_buffer_get_alignment_n(ggml_backend_xdnawin_buffer_type_t buft, size_t n);
GGML_BACKEND_API size_t ggml_backend_xdnawin_buffer_get_max_size(ggml_backend_xdnawin_buffer_type_t buft);
GGML_BACKEND_API size_t ggml_backend_xdnawin_buffer_get_alloc_size(ggml_backend_xdnawin_buffer_type_t buft, const struct ggml_tensor * tensor);
GGML_BACKEND_API size_t ggml_backend_xdnawin_buffer_get_alloc_size_n(ggml_backend_xdnawin_buffer_type_t buft, size_t n, const struct ggml_tensor * tensor);

// device
GGML_BACKEND_API uint32_t ggml_backend_xdnawin_get_device_count();
GGML_BACKEND_API ggml_backend_xdnawin_device_t ggml_backend_xdnawin_get_device(uint32_t i);
GGML_BACKEND_API ggml_backend_xdnawin_device_t ggml_backend_xdnawin_init(const char * artifact, uint32_t device);
GGML_BACKEND_API void ggml_backend_xdnawin_free(ggml_backend_xdnawin_device_t device);
GGML_BACKEND_API ggml_backend_xdnawin_buffer_type_t ggml_backend_xdnawin_get_buffer_type(ggml_backend_xdnawin_device_t device);

// micro-batch policy (process-wide, set before the first graph is built)
GGML_BACKEND_API void ggml_backend_xdnawin_set_micro_batch(const int * sizes, int n);
GGML_BACKEND_API void ggml_backend_xdnawin_set_geom_mode(bool exact_only, float max_pad_waste, int min_tokens);
// the backend is an inline co-processor: submissions run on the calling thread
// and the process spawns no lanes of its own
enum ggml_xdnawin_mode {
    GGML_XDNAWIN_MODE_OFF    = 0,   // claim nothing: no device and no hw_context
    GGML_XDNAWIN_MODE_ACCEL  = 1,   // inline submissions on the calling thread
    GGML_XDNAWIN_MODE_DEVICE = 2,   // the NPU is a compute device of its own: it
                                     // hosts its own buffers and the sched offloads
                                     // to it, so --device XDNAWIN and --ngl work
};
GGML_BACKEND_API void ggml_backend_xdnawin_set_mode(enum ggml_xdnawin_mode mode);
// soft min-shape thresholds: a node smaller than any of these stays on the CPU
GGML_BACKEND_API void ggml_backend_xdnawin_set_min_shape(int min_m, int min_n, int min_k);
GGML_BACKEND_API void ggml_backend_xdnawin_perf_report();

// registration
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_xdnawin_reg();

#ifdef __cplusplus
}
#endif
