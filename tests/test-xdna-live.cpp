// live NPU run on the artifact's own geometry
//
// xdna_make_plan declines a node whose extents do not map onto a kernel slot or
// under the soft min-shape floors, so the inline ring only ever runs for the
// node the artifact was compiled for. this file builds that one node and
// nothing else, which is what makes the hardware path observable:
//
//   slot   64 x 32 x 64          M x N x K, the artifact's only kernel
//   src0   q8_0 [K=64, N=32]    on a host buffer: the NPU reads the bytes llama
//                                keeps there, and the repacked sidecar it stages
//                                from is built on first use and reused after
//   src1   f32  [K=64, T=128]   128 tokens: two chunks of the slot's M, so the
//                                ring walks them; the default floors (64/128/256)
//                                decline the node, set_min_shape(1, 32, 64)
//                                claims it
//
// the file then repeats the slot for MUL_MAT_ID: stacked q8_0 experts [K, N, 4]
// with ids [2, 7] on host, one broadcast [K, 1, 7] batch and one per-slot,
// per-token [K, 2, 7] batch, so the routed bucket / scatter path runs on the
// same kernel
//
// and, under --device, once more under --xdna-mode device in place of the accel
// run: there the weights sit in the buffer type the device hands out, the device
// is presented as a compute device (--list-devices shows it), the matmul the
// default floors decline is claimed without setting any floor, an ADD behind the
// NPU node runs on the host runner the device carries in the same graph, and the
// device's events work. the XDNA1 runtime opens one hw_context per process and
// a closed one is never reopened, so a process runs one mode: --device runs the
// device pass and stops there
//
// run it on an AI-attached machine. off the hardware the backend registers no
// device and the test skips itself.
//
// the accel run does not call ggml_backend_xdna_free: its closing set_mode(OFF)
// call releases the device, and a test that never reaches it leaves the device to
// the atexit hook in ggml-xdna.cpp, which is what releases the hw_context and the
// device at process exit. the device pass frees its device by hand, so its
// teardown is on the path the test proves


#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-xdna.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

static const int K = 64;    // the slot's reduction depth
static const int N = 32;    // the slot's output width
static const int T = 128;   // tokens: the policy floor, two chunks of the slot's M

// the offline gate: with the mode off the backend must open nothing, and the
// band requantization the staging feeds the packet must still track a direct
// fp32 matmul within the requantization error. runs on any machine
static int xdna_test_offline() {
    ggml_backend_xdna_set_mode(GGML_XDNA_MODE_OFF);
    if (ggml_backend_xdna_init(nullptr, 0)) {
        std::printf("FAIL: the off mode still opened an XDNA device\n");
        return 1;
    }
    std::printf("--xdna-mode off: no device, no hw_context\n");

    // --xdna-mode device on a machine with no NPU opens nothing either: the mode
    // changes what the device is, not whether one exists. on the hardware the
    // gate then checks the device is presented as a compute device of its own
    ggml_backend_xdna_set_mode(GGML_XDNA_MODE_DEVICE);
    ggml_backend_xdna_device_t dev_device = ggml_backend_xdna_init(nullptr, 0);
    if (!dev_device) {
        std::printf("--xdna-mode device off the hardware: no device, no hw_context\n");
    } else if (ggml_backend_dev_type(dev_device) != GGML_BACKEND_DEVICE_TYPE_IGPU
        || std::strcmp(ggml_backend_dev_name(dev_device), "XDNA") != 0) {
        std::printf("FAIL: --xdna-mode device did not present an XDNA compute device\n");
        return 1;
    } else {
        std::printf("--xdna-mode device: %s is a compute device\n", ggml_backend_dev_name(dev_device));
    }
    // the gate owns the device it opened on an AI-attached machine: it goes back
    // through the public free here, so the exit hook has nothing left to tear down
    if (dev_device) {
        ggml_backend_xdna_free(dev_device);
    }

    const struct ggml_type_traits * q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t w_row = ggml_row_size(GGML_TYPE_Q8_0, K);

    std::vector<uint8_t> wbytes(w_row * N);
    std::vector<float>   wref((size_t) K * N);
    std::vector<float>   row(K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            row[k] = (float) ((k + 3 * n) % 13 - 6) / 6.0f;
        }
        q8->from_float_ref(row.data(), wbytes.data() + (size_t) n * w_row, K);
        q8->to_float(wbytes.data() + (size_t) n * w_row, wref.data() + (size_t) n * K, K);
    }

    std::vector<float> xdata((size_t) K * T);
    for (size_t i = 0; i < xdata.size(); ++i) {
        xdata[i] = (float) ((int) (i * 37) % 211 - 105) / 105.0f;
    }

    // the requantization model the cached staging applies: weights per 8-output
    // band, activations per 4-token band, the int dot undone by both scales
    std::vector<float>   sw(N / 8, 0.0f);
    std::vector<float>   sa(T / 4, 0.0f);
    std::vector<int8_t>  qw((size_t) K * N);
    std::vector<int8_t>  qa((size_t) K * T);

    for (int b = 0; b < T / 4; ++b) {
        float mx = 0.0f;
        for (int r = 0; r < 4; ++r) {
            const int t = b * 4 + r;
            for (int k = 0; k < K; ++k) {
                const float v = xdata[(size_t) t * K + k];
                if (v < 0.0f ? -v > mx : v > mx) {
                    mx = v < 0.0f ? -v : v;
                }
            }
        }
        const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
        sa[b] = s;
        for (int r = 0; r < 4; ++r) {
            const int t = b * 4 + r;
            for (int k = 0; k < K; ++k) {
                const float q = xdata[(size_t) t * K + k] * s;
                qa[(size_t) t * K + k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
            }
        }
    }
    for (int b = 0; b < N / 8; ++b) {
        float mx = 0.0f;
        for (int t = 0; t < 8; ++t) {
            const int n = b * 8 + t;
            for (int k = 0; k < K; ++k) {
                const float v = wref[(size_t) n * K + k];
                if (v < 0.0f ? -v > mx : v > mx) {
                    mx = v < 0.0f ? -v : v;
                }
            }
        }
        const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
        sw[b] = s;
        for (int t = 0; t < 8; ++t) {
            const int n = b * 8 + t;
            for (int k = 0; k < K; ++k) {
                const float q = wref[(size_t) n * K + k] * s;
                qw[(size_t) n * K + k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
            }
        }
    }

    double worst_rel = 0.0;
    size_t off = 0;
    for (int t = 0; t < T; ++t) {
        const int mi = t / 4;
        for (int n = 0; n < N; ++n) {
            const int ni = n / 8;
            float exact = 0.0f;
            for (int k = 0; k < K; ++k) {
                exact += wref[(size_t) n * K + k] * xdata[(size_t) t * K + k];
            }
            long long acc = 0;
            for (int k = 0; k < K; ++k) {
                acc += (int) qw[(size_t) n * K + k] * (int) qa[(size_t) t * K + k];
            }
            const float sd = sw[ni] * sa[mi];
            const float got = sd > 0.0f ? (float) acc / sd : 0.0f;
            const double err = std::fabs((double) got - (double) exact);
            const double tol = std::fabs((double) exact) * 0.05 + 0.5;
            if (err > tol) {
                ++off;
            }
            if (err > worst_rel) {
                worst_rel = err;
            }
        }
    }

    if (off != 0) {
        std::printf("FAIL: the requantization drifted past tolerance on %zu of %d elements\n",
                    off, N * T);
        return 1;
    }
    std::printf("OK: offline gate, requantizing staging within %.4f of the fp32 node\n", worst_rel);
    return 0;
}

// one pass of the oracle against what the ring wrote back
static void xdna_check_pass(const float * got, const std::vector<float> & ref, size_t n,
                            size_t & missing, size_t & off, double & worst) {
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(got[i])) {
            ++missing;
            continue;
        }
        const double tol = std::fabs((double) ref[i]) * 1e-3 + 1e-2;
        const double err = std::fabs((double) got[i] - (double) ref[i]);
        if (err > worst) {
            worst = err;
        }
        if (err > tol) {
            ++off;
        }
    }
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--offline") == 0) {
        return xdna_test_offline();
    }

    // the mode defaults to accel, so the live run asks for nothing: the way the
    // server's --xdna-mode default does. --device asks for the other mode instead:
    // the XDNA1 runtime opens one hw_context per process and a closed one is never
    // retried, so a process runs one mode, not both in sequence
    const char * artifact = NULL;
    bool         device_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0) {
            device_mode = true;
        } else if (argv[i][0] != '-') {
            artifact = argv[i];
        }
    }

    // --xdna-mode device: the NPU is a compute device of its own. the weights
    // sit in the buffer type the device hands out, the batch and the results
    // stay on the host, and the add behind the matmul runs on the host runner
    // the device carries, in the same graph, so the scheduler never splits it
    // across devices. the mode is read when the device is created and the runtime
    // keeps one context per process, so this pass ends the run
    ggml_backend_xdna_set_mode(GGML_XDNA_MODE_DEVICE);
    if (device_mode) {
        enum ggml_status std_d = GGML_STATUS_FAILED;
        size_t   missing_d = 0;
        size_t   off_d     = 0;
        double   worst_d   = 0.0;
        size_t   missing_g = 0;
        size_t   off_g     = 0;
        double   worst_g   = 0.0;

        ggml_backend_xdna_device_t dev_d = ggml_backend_xdna_init(artifact, 0);
        if (!dev_d) {
            std::printf("SKIP: no XDNA device for --xdna-mode device\n");
            std_d = GGML_STATUS_SUCCESS;
        } else {
            if (ggml_backend_dev_type(dev_d) != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                std::printf("FAIL: --xdna-mode device is not a compute device\n");
                return 1;
            }
            if (!ggml_backend_dev_supports_buft(dev_d, ggml_backend_cpu_buffer_type())) {
                std::printf("FAIL: the device-mode device refused the host buffer type\n");
                return 1;
            }

            ggml_backend_buffer_type_t buft_d = ggml_backend_xdna_get_buffer_type(dev_d);
            if (!buft_d || !ggml_backend_dev_supports_buft(dev_d, buft_d)) {
                std::printf("FAIL: the device-mode device has no buffer type of its own\n");
                return 1;
            }
            std::printf("--xdna-mode device: %s, buffer type %s\n",
                        ggml_backend_dev_name(dev_d), ggml_backend_buft_name(buft_d));

            // the weights land in the device's own buffer: the load path writes
            // the raw ggml bytes and the tile-packed copy next to them
            struct ggml_init_params wdb{
                /* .mem_size   = */ ggml_tensor_overhead()*2,
                /* .mem_buffer = */ NULL,
                /* .no_data    = */ true,
            };
            struct ggml_context * ctx_wd = ggml_init(wdb);
            ggml_tensor * w_d = ggml_new_tensor_2d(ctx_wd, GGML_TYPE_Q8_0, K, N);

            ggml_backend_buffer_t buf_wd = ggml_backend_alloc_ctx_tensors_from_buft(ctx_wd, buft_d);
            if (!buf_wd) {
                std::printf("FAIL: the XDNA buffer refused the weights\n");
                return 1;
            }

            const struct ggml_type_traits * q8d = ggml_get_type_traits(GGML_TYPE_Q8_0);
            const size_t w_row = ggml_row_size(GGML_TYPE_Q8_0, K);

            std::vector<uint8_t> wbytes(w_row * N);
            std::vector<float>   wrow(K);
            for (int n = 0; n < N; ++n) {
                for (int k = 0; k < K; ++k) {
                    wrow[k] = (float) ((k + 3 * n) % 13 - 6) / 6.0f;
                }
                q8d->from_float_ref(wrow.data(), wbytes.data() + (size_t) n * w_row, K);
            }
            ggml_backend_tensor_set(w_d, wbytes.data(), 0, wbytes.size());

            // the buffer round-trips the bytes the loader handed it: the repack
            // is a sidecar, it never re-lays the ggml bytes themselves
            std::vector<uint8_t> back(wbytes.size());
            ggml_backend_tensor_get(w_d, back.data(), 0, back.size());
            if (back != wbytes) {
                std::printf("FAIL: the XDNA buffer did not round-trip the weight bytes\n");
                return 1;
            }

            struct ggml_init_params hdb{
                /* .mem_size   = */ ggml_tensor_overhead()*4 + ggml_graph_overhead(),
                /* .mem_buffer = */ NULL,
                /* .no_data    = */ true,
            };
            struct ggml_context * ctx_hd = ggml_init(hdb);
            ggml_tensor * x_d = ggml_new_tensor_2d(ctx_hd, GGML_TYPE_F32, K, T);
            ggml_tensor * b_d = ggml_new_tensor_2d(ctx_hd, GGML_TYPE_F32, N, T);
            ggml_tensor * y_d = ggml_mul_mat(ctx_hd, w_d, x_d);
            ggml_tensor * s_d = ggml_add(ctx_hd, y_d, b_d);

            ggml_backend_buffer_t buf_hd = ggml_backend_alloc_ctx_tensors_from_buft(ctx_hd, ggml_backend_cpu_buffer_type());
            if (!buf_hd) {
                std::printf("FAIL: the host buffer refused the device-mode batch\n");
                return 1;
            }

            // the floors are 1 in device mode unless the caller set them, so both
            // the matmul the default accel floors decline and the glue behind it
            // are claimed by this device
            if (!ggml_backend_dev_supports_op(dev_d, y_d) || !ggml_backend_dev_supports_op(dev_d, s_d)) {
                std::printf("FAIL: --xdna-mode device declined the 128 x 32 x 64 matmul or its glue\n");
                return 1;
            }

            struct ggml_cgraph * gf_d = ggml_new_graph(ctx_hd);
            ggml_build_forward_expand(gf_d, s_d);

            std::vector<float> xdata((size_t) K * T);
            for (size_t i = 0; i < xdata.size(); ++i) {
                xdata[i] = (float) ((int) (i * 37) % 211 - 105) / 105.0f;
            }
            std::vector<float> bdata((size_t) N * T);
            for (size_t i = 0; i < bdata.size(); ++i) {
                bdata[i] = (float) ((int) (i * 11) % 17 - 8) / 8.0f;
            }
            ggml_backend_tensor_set(x_d, xdata.data(), 0, xdata.size() * sizeof(float));
            ggml_backend_tensor_set(b_d, bdata.data(), 0, bdata.size() * sizeof(float));
            {
                float * ydata = (float *) y_d->data;
                for (int i = 0; i < N * T; ++i) {
                    ydata[i] = NAN;
                }
                ydata = (float *) s_d->data;
                for (int i = 0; i < N * T; ++i) {
                    ydata[i] = NAN;
                }
            }

            ggml_backend_t backend_d = ggml_backend_dev_init(dev_d, "");

            // the events the device mode advertises: the ring drains every
            // submission before graph_compute returns, so a recorded event is
            // already in the past and the wait holds nothing
            ggml_backend_event_t ev = ggml_backend_event_new(dev_d);
            if (!ev) {
                std::printf("FAIL: the device-mode device made no event\n");
                return 1;
            }
            ggml_backend_event_record(ev, backend_d);
            std_d = ggml_backend_graph_compute(backend_d, gf_d);
            ggml_backend_event_synchronize(ev);
            ggml_backend_event_free(ev);
            std::printf("graph_compute (device mode, through an event): %d\n", (int) std_d);

            // the same oracle the accel run uses: weights requantized per 8-output
            // band, activations per 4-token band, the int dot undone by both scales
            std::vector<float>   ref((size_t) N * T);
            std::vector<float>   wval(K);
            std::vector<int8_t>  qw((size_t) K * N);
            std::vector<int8_t>  qa((size_t) K * T);
            std::vector<float>   sw(N / 8, 0.0f);
            std::vector<float>   sa(T / 4, 0.0f);

            for (int b = 0; b < T / 4; ++b) {
                float mx = 0.0f;
                for (int r = 0; r < 4; ++r) {
                    const int t = b * 4 + r;
                    for (int k = 0; k < K; ++k) {
                        const float v = xdata[(size_t) t * K + k];
                        if (v < 0.0f ? -v > mx : v > mx) {
                            mx = v < 0.0f ? -v : v;
                        }
                    }
                }
                const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
                sa[b] = s;
                for (int r = 0; r < 4; ++r) {
                    const int t = b * 4 + r;
                    for (int k = 0; k < K; ++k) {
                        const float q = xdata[(size_t) t * K + k] * s;
                        qa[(size_t) t * K + k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
                    }
                }
            }
            for (int b = 0; b < N / 8; ++b) {
                float mx = 0.0f;
                for (int t = 0; t < 8; ++t) {
                    const int n = b * 8 + t;
                    q8d->to_float(wbytes.data() + (size_t) n * w_row, wval.data(), K);
                    for (int k = 0; k < K; ++k) {
                        const float v = wval[k];
                        if (v < 0.0f ? -v > mx : v > mx) {
                            mx = v < 0.0f ? -v : v;
                        }
                    }
                }
                const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
                sw[b] = s;
                for (int t = 0; t < 8; ++t) {
                    const int n = b * 8 + t;
                    q8d->to_float(wbytes.data() + (size_t) n * w_row, wval.data(), K);
                    for (int k = 0; k < K; ++k) {
                        const float q = wval[k] * s;
                        qw[(size_t) n * K + k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
                    }
                }
            }

            for (int t = 0; t < T; ++t) {
                const int mi = t / 4;
                for (int n = 0; n < N; ++n) {
                    const int ni = n / 8;
                    long long acc = 0;
                    for (int k = 0; k < K; ++k) {
                        acc += (int) qw[(size_t) n * K + k] * (int) qa[(size_t) t * K + k];
                    }
                    const float sd = sw[ni] * sa[mi];
                    ref[(size_t) n + (size_t) t * N] = sd > 0.0f ? (float) acc / sd : 0.0f;
                }
            }

            xdna_check_pass((const float *) y_d->data, ref, (size_t) N * T, missing_d, off_d, worst_d);
            std::printf("device mode, MUL_MAT in the XDNA buffer: elements: %d, unwritten: %zu, outside tolerance: %zu, worst abs err: %.6f\n",
                        N * T, missing_d, off_d, worst_d);

            std::vector<float> ref_s((size_t) N * T);
            for (size_t i = 0; i < ref_s.size(); ++i) {
                ref_s[i] = ref[i] + bdata[i];
            }
            xdna_check_pass((const float *) s_d->data, ref_s, (size_t) N * T, missing_g, off_g, worst_g);
            std::printf("device mode, ADD after the NPU node: elements: %d, unwritten: %zu, outside tolerance: %zu, worst abs err: %.6f\n",
                        N * T, missing_g, off_g, worst_g);
            ggml_backend_xdna_perf_report();

            ggml_backend_free(backend_d);
            ggml_backend_buffer_free(buf_hd);
            ggml_backend_buffer_free(buf_wd);
            ggml_free(ctx_hd);
            ggml_free(ctx_wd);
        }

        // the device goes back through the public free, which takes its rings,
        // its buffer type and its host runner down with it
        ggml_backend_xdna_free(dev_d);

        if (std_d != GGML_STATUS_SUCCESS || missing_d != 0 || off_d != 0
            || missing_g != 0 || off_g != 0) {
            std::printf("FAIL: a device-mode pass did not produce the node\n");
            return 1;
        }
        std::printf("OK: the device-mode graph ran on the NPU and its glue on the host runner\n");
        return 0;
    }

    ggml_backend_xdna_set_mode(GGML_XDNA_MODE_ACCEL);

    ggml_backend_xdna_device_t dev = ggml_backend_xdna_init(artifact, 0);
    if (!dev) {
        std::printf("SKIP: no XDNA device (no NPU, no runtime, or no artifact)\n");
        return 0;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_get_buffer_type(dev);

    enum ggml_status st     = GGML_STATUS_FAILED;
    enum ggml_status st2    = GGML_STATUS_FAILED;
    enum ggml_status st3    = GGML_STATUS_FAILED;
    enum ggml_status st4    = GGML_STATUS_FAILED;
    size_t   missing  = 0;
    size_t   off      = 0;
    double   worst    = 0.0;
    size_t   missing2 = 0;
    size_t   off2     = 0;
    double   worst2   = 0.0;
    size_t   missing3 = 0;
    size_t   off3     = 0;
    double   worst3   = 0.0;
    size_t   missing4 = 0;
    size_t   off4     = 0;
    double   worst4   = 0.0;
    size_t   missing5 = 0;
    size_t   off5     = 0;
    double   worst5   = 0.0;

    // the weights sit on the host buffer the device hands out: the co-processor
    // reads the bytes llama.cpp keeps there, and the repacked sidecar it stages
    // from is built on first use and reused after
    {
        struct ggml_init_params wp{
            /* .mem_size   = */ ggml_tensor_overhead()*2,
            /* .mem_buffer = */ NULL,
            /* .no_data    = */ true,
        };
        struct ggml_context * ctx_w = ggml_init(wp);
        ggml_tensor * w = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q8_0, K, N);

        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
        if (!buf_w) {
            std::printf("FAIL: the XDNA buffer refused the weights\n");
            return 1;
        }

        const struct ggml_type_traits * q8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
        const size_t w_row = ggml_row_size(GGML_TYPE_Q8_0, K);

        std::vector<uint8_t> wbytes(w_row * N);
        std::vector<float>   row(K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                row[k] = (float) ((k + 3 * n) % 13 - 6) / 6.0f;
            }
            q8->from_float_ref(row.data(), wbytes.data() + (size_t) n * w_row, K);
        }
        ggml_backend_tensor_set(w, wbytes.data(), 0, wbytes.size());

        // the batch and the result stay on the host: the plan gate lets both
        // engines read a contiguous host activation grid and write back into a
        // host node
        // the batch and the result sit on a host buffer: the plan gate lets
        // either engine read a contiguous host activation grid and write back
        // into a host node
        struct ggml_init_params hp{
            /* .mem_size   = */ ggml_tensor_overhead()*4 + ggml_graph_overhead(),
            /* .mem_buffer = */ NULL,
            /* .no_data    = */ true,
        };
        struct ggml_context * ctx_h = ggml_init(hp);
        ggml_tensor * x = ggml_new_tensor_2d(ctx_h, GGML_TYPE_F32, K, T);
        ggml_tensor * y = ggml_mul_mat(ctx_h, w, x);

        ggml_backend_buffer_t buf_h = ggml_backend_alloc_ctx_tensors_from_buft(ctx_h, ggml_backend_cpu_buffer_type());
        if (!buf_h) {
            std::printf("FAIL: the host buffer refused the batch\n");
            return 1;
        }

        struct ggml_cgraph * gf = ggml_new_graph(ctx_h);
        ggml_build_forward_expand(gf, y);

        std::vector<float> xdata((size_t) K * T);
        for (size_t i = 0; i < xdata.size(); ++i) {
            xdata[i] = (float) ((int) (i * 37) % 211 - 105) / 105.0f;
        }
        ggml_backend_tensor_set(x, xdata.data(), 0, xdata.size() * sizeof(float));

        // a node the ring never retired leaves this sentinel behind
        {
            float * ydata = (float *) y->data;
            for (int i = 0; i < N * T; ++i) {
                ydata[i] = NAN;
            }
        }

        // the default floors decline the node: K=64 is under min_k and N=32 is
        // under min_n, so the sched keeps it on the CPU track
        if (ggml_backend_dev_supports_op(dev, y)) {
            std::printf("FAIL: the default floors accepted the 128 x 32 x 64 node\n");
            return 1;
        }
        std::printf("default floors 64/128/256: the 128 x 32 x 64 node stays on the CPU\n");

        // the floors that claim it: the node's own extents
        ggml_backend_xdna_set_min_shape(1, 32, 64);
        if (!ggml_backend_dev_supports_op(dev, y)) {
            std::printf("FAIL: set_min_shape(1, 32, 64) still declined the node\n");
            return 1;
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, "");
        st = ggml_backend_graph_compute(backend, gf);
        std::printf("graph_compute: %d\n", (int) st);

        // the universal core requantizes both operands per band, because its
        // deferred scales carry no k axis: weights dequantized then requantized
        // per 8-output band, activations requantized per 4-token band, the raw
        // int dot scaled by the two band scales. the four multicast compute rows
        // add and the host folds the 4x out, so the answer is the dot times the
        // two scales. the band quantization mirrors the host staging: the scale
        // is 127 over the band's widest value and the code truncates value*scale
        std::vector<float>   ref((size_t) N * T);
        std::vector<float>   wval(K);
        std::vector<int8_t>  qw((size_t) K * N);
        std::vector<int8_t>  qa((size_t) K * T);
        std::vector<float>   sw(N / 8, 0.0f);
        std::vector<float>   sa(T / 4, 0.0f);

        for (int b = 0; b < T / 4; ++b) {
            float mx = 0.0f;
            for (int r = 0; r < 4; ++r) {
                const int t = b * 4 + r;
                for (int k = 0; k < K; ++k) {
                    const float v = xdata[(size_t) t * K + k];
                    if (v < 0.0f ? -v > mx : v > mx) {
                        mx = v < 0.0f ? -v : v;
                    }
                }
            }
            const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
            sa[b] = s;
            for (int r = 0; r < 4; ++r) {
                const int t = b * 4 + r;
                for (int k = 0; k < K; ++k) {
                    const float q = xdata[(size_t) t * K + k] * s;
                    qa[(size_t) t * K + k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
                }
            }
        }
        for (int b = 0; b < N / 8; ++b) {
            float mx = 0.0f;
            for (int t = 0; t < 8; ++t) {
                const int n = b * 8 + t;
                q8->to_float(wbytes.data() + (size_t) n * w_row, wval.data(), K);
                for (int k = 0; k < K; ++k) {
                    const float v = wval[k];
                    if (v < 0.0f ? -v > mx : v > mx) {
                        mx = v < 0.0f ? -v : v;
                    }
                }
            }
            const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
            sw[b] = s;
            for (int t = 0; t < 8; ++t) {
                const int n = b * 8 + t;
                q8->to_float(wbytes.data() + (size_t) n * w_row, wval.data(), K);
                for (int k = 0; k < K; ++k) {
                    const float q = wval[k] * s;
                    qw[(size_t) n * K + k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
                }
            }
        }

        for (int t = 0; t < T; ++t) {
            const int mi = t / 4;
            for (int n = 0; n < N; ++n) {
                const int ni = n / 8;
                long long acc = 0;
                for (int k = 0; k < K; ++k) {
                    acc += (int) qw[(size_t) n * K + k] * (int) qa[(size_t) t * K + k];
                }
                // a code is value*scale, so the dot of the codes carries the
                // reciprocal of both band scales
                const float sd = sw[ni] * sa[mi];
                ref[(size_t) n + (size_t) t * N] = sd > 0.0f ? (float) acc / sd : 0.0f;
            }
        }

        const float * got = (const float *) y->data;
        xdna_check_pass(got, ref, (size_t) N * T, missing, off, worst);
        std::printf("pass 1 (the sidecar is built here): elements: %d, unwritten: %zu, outside tolerance: %zu, worst abs err: %.6f\n",
                    N * T, missing, off, worst);

        // the second pass is the cached fast path: staging copies the block the
        // first pass left in the sidecar rather than re-encoding the tensor, so
        // the same oracle has to hold again
        st2 = ggml_backend_graph_compute(backend, gf);
        xdna_check_pass(got, ref, (size_t) N * T, missing2, off2, worst2);
        std::printf("pass 2 (the sidecar is copied): elements: %d, unwritten: %zu, outside tolerance: %zu, worst abs err: %.6f\n",
                    N * T, missing2, off2, worst2);
        ggml_backend_xdna_perf_report();

        // the min_m floor at 1 also claims a single-token node: one submission,
        // one live row, the rest of the band stays zero
        {
            struct ggml_init_params h2{
                /* .mem_size   = */ ggml_tensor_overhead()*3 + ggml_graph_overhead(),
                /* .mem_buffer = */ NULL,
                /* .no_data    = */ true,
            };
            struct ggml_context * ctx_h2 = ggml_init(h2);
            ggml_tensor * x2 = ggml_new_tensor_2d(ctx_h2, GGML_TYPE_F32, K, 1);
            ggml_tensor * y2 = ggml_mul_mat(ctx_h2, w, x2);

            ggml_backend_buffer_t buf_h2 = ggml_backend_alloc_ctx_tensors_from_buft(ctx_h2, ggml_backend_cpu_buffer_type());
            if (!buf_h2) {
                std::printf("FAIL: the host buffer refused the single-token batch\n");
                return 1;
            }
            struct ggml_cgraph * gf2 = ggml_new_graph(ctx_h2);
            ggml_build_forward_expand(gf2, y2);

            std::vector<float> x2data(K);
            for (int k = 0; k < K; ++k) {
                x2data[k] = (float) ((int) (k * 53) % 199 - 99) / 99.0f;
            }
            ggml_backend_tensor_set(x2, x2data.data(), 0, x2data.size() * sizeof(float));
            {
                float * y2data = (float *) y2->data;
                for (int i = 0; i < N; ++i) {
                    y2data[i] = NAN;
                }
            }

            st3 = ggml_backend_graph_compute(backend, gf2);

            // staging scales the four-token band that carries the single live
            // row: rows past it stay zero and the max is over the live row only
            float mx = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float v = x2data[k] < 0.0f ? -x2data[k] : x2data[k];
                if (v > mx) {
                    mx = v;
                }
            }
            const float s2 = mx > 0.0f ? 127.0f / mx : 0.0f;
            std::vector<float> ref2(N);
            for (int n = 0; n < N; ++n) {
                long long acc2 = 0;
                for (int k = 0; k < K; ++k) {
                    const float q = x2data[k] * s2;
                    const int8_t qa2 = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
                    acc2 += (int) qw[(size_t) n * K + k] * (int) qa2;
                }
                const float sd = sw[n / 8] * s2;
                ref2[n] = sd > 0.0f ? (float) acc2 / sd : 0.0f;
            }
            xdna_check_pass((const float *) y2->data, ref2, N, missing3, off3, worst3);
            std::printf("T=1 node (min_m = 1): elements: %d, unwritten: %zu, outside tolerance: %zu, worst abs err: %.6f\n",
                        N, missing3, off3, worst3);

            ggml_backend_buffer_free(buf_h2);
            ggml_free(ctx_h2);
        }

        // MUL_MAT_ID: stacked expert weights [K, N, n_experts] on a host
        // buffer, ids [n_expert_used, n_tokens] on a host buffer, and both
        // activation layouts the MoE experts use: gate / up experts broadcast
        // one row per token (src1 [K, 1, T]), down experts carry one row per
        // slot and per token (src1 [K, S, T]). the token count is unaligned
        // and every expert receives several routed pairs
        {
            const int E = 4;      // stacked experts
            const int S = 2;      // routed experts per token
            const int TID = 7;    // unaligned token count

            struct ggml_init_params w3{
                /* .mem_size   = */ ggml_tensor_overhead()*2,
                /* .mem_buffer = */ NULL,
                /* .no_data    = */ true,
            };
            struct ggml_context * ctx_w3 = ggml_init(w3);
            ggml_tensor * we = ggml_new_tensor_3d(ctx_w3, GGML_TYPE_Q8_0, K, N, E);

            ggml_backend_buffer_t buf_w3 = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w3, buft);
            if (!buf_w3) {
                std::printf("FAIL: the XDNA buffer refused the expert stack\n");
                return 1;
            }

            const size_t w_row_e = ggml_row_size(GGML_TYPE_Q8_0, K);
            std::vector<uint8_t> webytes(w_row_e * (size_t) N * E);
            std::vector<std::vector<float>> wref((size_t) E);
            std::vector<float> erow(K);
            for (int e = 0; e < E; ++e) {
                wref[e].resize((size_t) K * N);
                for (int n = 0; n < N; ++n) {
                    for (int k = 0; k < K; ++k) {
                        erow[k] = (float) ((k + 3 * n + 7 * e) % 13 - 6) / 6.0f;
                    }
                    q8->from_float_ref(erow.data(), webytes.data() + ((size_t) e * N + n) * w_row_e, K);
                    q8->to_float(webytes.data() + ((size_t) e * N + n) * w_row_e, wref[e].data() + (size_t) n * K, K);
                }
            }
            ggml_backend_tensor_set(we, webytes.data(), 0, webytes.size());

            struct ggml_init_params h3{
                /* .mem_size   = */ ggml_tensor_overhead()*5 + ggml_graph_overhead(),
                /* .mem_buffer = */ NULL,
                /* .no_data    = */ true,
            };
            struct ggml_context * ctx_h3 = ggml_init(h3);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx_h3, GGML_TYPE_I32, S, TID);
            ggml_tensor * xb  = ggml_new_tensor_3d(ctx_h3, GGML_TYPE_F32, K, 1, TID);
            ggml_tensor * xs  = ggml_new_tensor_3d(ctx_h3, GGML_TYPE_F32, K, S, TID);
            ggml_tensor * yb  = ggml_mul_mat_id(ctx_h3, we, xb, ids);
            ggml_tensor * ys  = ggml_mul_mat_id(ctx_h3, we, xs, ids);

            ggml_backend_buffer_t buf_h3 = ggml_backend_alloc_ctx_tensors_from_buft(ctx_h3, ggml_backend_cpu_buffer_type());
            if (!buf_h3) {
                std::printf("FAIL: the host buffer refused the routed batch\n");
                return 1;
            }

            std::vector<int32_t> idsel((size_t) S * TID);
            for (int t = 0; t < TID; ++t) {
                for (int s = 0; s < S; ++s) {
                    idsel[(size_t) s + (size_t) t * S] = (t + s) % E;
                }
            }
            ggml_backend_tensor_set(ids, idsel.data(), 0, idsel.size() * sizeof(int32_t));

            std::vector<float> xbdata((size_t) K * TID);
            for (size_t i = 0; i < xbdata.size(); ++i) {
                xbdata[i] = (float) ((int) (i * 41) % 199 - 99) / 99.0f;
            }
            ggml_backend_tensor_set(xb, xbdata.data(), 0, xbdata.size() * sizeof(float));

            std::vector<float> xsdata((size_t) K * S * TID);
            for (size_t i = 0; i < xsdata.size(); ++i) {
                xsdata[i] = (float) ((int) (i * 29) % 197 - 98) / 98.0f;
            }
            ggml_backend_tensor_set(xs, xsdata.data(), 0, xsdata.size() * sizeof(float));

            if (!ggml_backend_dev_supports_op(dev, yb) || !ggml_backend_dev_supports_op(dev, ys)) {
                std::printf("FAIL: the floors rejected the routed nodes\n");
                return 1;
            }

            struct ggml_cgraph * gf3 = ggml_new_graph(ctx_h3);
            ggml_build_forward_expand(gf3, yb);
            ggml_build_forward_expand(gf3, ys);

            {
                float * ydata = (float *) yb->data;
                for (size_t i = 0; i < (size_t) N * S * TID; ++i) {
                    ydata[i] = NAN;
                }
                ydata = (float *) ys->data;
                for (size_t i = 0; i < (size_t) N * S * TID; ++i) {
                    ydata[i] = NAN;
                }
            }

            st4 = ggml_backend_graph_compute(backend, gf3);

            // the oracle reproduces what the staging does: pairs bucketed by
            // expert in scan order (token outer, slot inner), activation rows
            // gathered and band-quantized per 4-row band of the GATHERED rows,
            // weights band-quantized per 8-output band of the expert slice,
            // the raw int dot undone by both scales
            std::vector<std::pair<int, int>> bucket[E];
            for (int t = 0; t < TID; ++t) {
                for (int s = 0; s < S; ++s) {
                    bucket[idsel[(size_t) s + (size_t) t * S]].push_back({ s, t });
                }
            }

            auto oracle = [&](const float * xbytes, int slots_x, int toks_x, std::vector<float> & out) {
                for (int e = 0; e < E; ++e) {
                    const std::vector<std::pair<int, int>> & rows = bucket[e];
                    const int rows_e = (int) rows.size();
                    std::vector<float> sw(N / 8, 0.0f);
                    std::vector<int8_t> qw((size_t) K * N);
                    for (int b = 0; b < N / 8; ++b) {
                        float mx = 0.0f;
                        for (int t8 = 0; t8 < 8; ++t8) {
                            const int n = b * 8 + t8;
                            for (int k = 0; k < K; ++k) {
                                const float v = wref[e][(size_t) n * K + k];
                                const float a = v < 0.0f ? -v : v;
                                if (a > mx) {
                                    mx = a;
                                }
                            }
                        }
                        const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
                        sw[b] = s;
                        for (int t8 = 0; t8 < 8; ++t8) {
                            const int n = b * 8 + t8;
                            for (int k = 0; k < K; ++k) {
                                const float q = wref[e][(size_t) n * K + k] * s;
                                qw[(size_t) n * K + k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
                            }
                        }
                    }
                    std::vector<float> sa((rows_e + 3) / 4, 0.0f);
                    std::vector<int8_t> qa((size_t) K * rows_e);
                    for (int mi = 0; mi * 4 < rows_e; ++mi) {
                        float mx = 0.0f;
                        for (int r = 0; r < 4; ++r) {
                            const int m = mi * 4 + r;
                            if (m >= rows_e) {
                                continue;
                            }
                            const int row = (rows[m].first % slots_x) + (rows[m].second % toks_x) * slots_x;
                            for (int k = 0; k < K; ++k) {
                                const float v = xbytes[(size_t) row * K + k];
                                const float a = v < 0.0f ? -v : v;
                                if (a > mx) {
                                    mx = a;
                                }
                            }
                        }
                        const float s = mx > 0.0f ? 127.0f / mx : 0.0f;
                        sa[mi] = s;
                        for (int r = 0; r < 4; ++r) {
                            const int m = mi * 4 + r;
                            if (m >= rows_e) {
                                continue;
                            }
                            const int row = (rows[m].first % slots_x) + (rows[m].second % toks_x) * slots_x;
                            for (int k = 0; k < K; ++k) {
                                const float q = xbytes[(size_t) row * K + k] * s;
                                qa[(size_t) m * K + k] = (int8_t) (q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q));
                            }
                        }
                    }
                    for (int m = 0; m < rows_e; ++m) {
                        const int s = rows[m].first;
                        const int t = rows[m].second;
                        for (int n = 0; n < N; ++n) {
                            long long acc = 0;
                            for (int k = 0; k < K; ++k) {
                                acc += (int) qw[(size_t) n * K + k] * (int) qa[(size_t) m * K + k];
                            }
                            const float sd = sw[n / 8] * sa[m / 4];
                            // the core scales the int dot by the deferred
                            // reciprocal 0.25 / (sa * sw) and the four multicast
                            // rows add, so the oracle multiplies rather than
                            // divides to stay bit-exact with the kernel
                            out[(size_t) n + (size_t) s * N + (size_t) t * S * N] =
                                sd > 0.0f ? ((float) acc) * (0.25f / sd) * 4.0f : 0.0f;
                        }
                    }
                }
            };

            const size_t y_elems = (size_t) N * S * TID;
            std::vector<float> refb(y_elems), refs(y_elems);
            oracle(xbdata.data(), 1, TID, refb);   // broadcast: one row per token
            oracle(xsdata.data(), S, TID, refs);   // one row per slot, per token

            xdna_check_pass((const float *) yb->data, refb, y_elems, missing4, off4, worst4);
            std::printf("MUL_MAT_ID broadcast src1 [K, 1, T]: elements: %d, unwritten: %zu, outside tolerance: %zu, worst abs err: %.6f\n",
                        (int) y_elems, missing4, off4, worst4);
            xdna_check_pass((const float *) ys->data, refs, y_elems, missing5, off5, worst5);
            std::printf("MUL_MAT_ID per-slot src1 [K, S]: elements: %d, unwritten: %zu, outside tolerance: %zu, worst abs err: %.6f\n",
                        (int) y_elems, missing5, off5, worst5);
            ggml_backend_xdna_perf_report();

            ggml_backend_buffer_free(buf_h3);
            ggml_free(ctx_h3);
            ggml_backend_buffer_free(buf_w3);
            ggml_free(ctx_w3);
        }

        ggml_backend_free(backend);
        ggml_backend_buffer_free(buf_w);
        ggml_backend_buffer_free(buf_h);
        ggml_free(ctx_h);
        ggml_free(ctx_w);
    }

    // the off mode takes any device that is still up down and opens nothing
    ggml_backend_xdna_set_mode(GGML_XDNA_MODE_OFF);
    if (ggml_backend_xdna_init(nullptr, 0)) {
        std::printf("FAIL: the off mode still opened an XDNA device\n");
        return 1;
    }
    std::printf("--xdna-mode off: no device, no hw_context\n");

    if (st != GGML_STATUS_SUCCESS || st2 != GGML_STATUS_SUCCESS || st3 != GGML_STATUS_SUCCESS
        || st4 != GGML_STATUS_SUCCESS
        || missing != 0 || off != 0 || missing2 != 0 || off2 != 0 || missing3 != 0 || off3 != 0
        || missing4 != 0 || off4 != 0 || missing5 != 0 || off5 != 0) {
        std::printf("FAIL: an NPU pass did not produce the node\n");
        return 1;
    }
    std::printf("OK: the 64 x 32 x 64 slot ran the node inline on the NPU\n");
    return 0;
}

