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
// run it on an AI-attached machine. off the hardware the backend registers no
// device and the test skips itself.
//
// the test does not call ggml_backend_xdna_free: the closing set_mode(OFF) call
// releases the device, and a test that never reaches it leaves the device to the
// atexit hook in ggml-xdna.cpp, which is what releases the hw_context and the
// device at process exit

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-xdna.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    // server's --xdna-mode default does
    const char * artifact = NULL;
    for (int i = 1; i < argc; ++i) {
        if (argv[i][0] != '-') {
            artifact = argv[i];
        }
    }

    ggml_backend_xdna_device_t dev = ggml_backend_xdna_init(artifact, 0);
    if (!dev) {
        std::printf("SKIP: no XDNA device (no NPU, no runtime, or no artifact)\n");
        return 0;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_get_buffer_type(dev);

    enum ggml_status st     = GGML_STATUS_FAILED;
    enum ggml_status st2    = GGML_STATUS_FAILED;
    enum ggml_status st3    = GGML_STATUS_FAILED;
    size_t   missing  = 0;
    size_t   off      = 0;
    double   worst    = 0.0;
    size_t   missing2 = 0;
    size_t   off2     = 0;
    double   worst2   = 0.0;
    size_t   missing3 = 0;
    size_t   off3     = 0;
    double   worst3   = 0.0;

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
        || missing != 0 || off != 0 || missing2 != 0 || off2 != 0 || missing3 != 0 || off3 != 0) {
        std::printf("FAIL: an NPU pass did not produce the node\n");
        return 1;
    }
    std::printf("OK: the 64 x 32 x 64 slot ran the node inline on the NPU\n");
    return 0;
}

