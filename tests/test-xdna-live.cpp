// live NPU run on the artifact's own geometry
//
// xdna_make_plan declines a node whose extents do not map onto a kernel slot,
// so the ring, the submit, the read and the auto-restart queue only ever run
// for the node the artifact was compiled for. this file builds that one node
// and nothing else, which is what makes the hardware path observable:
//
//   slot   64 x 32 x 64          M x N x K, the artifact's only kernel
//   src0   q8_0 [K=64, N=32]    on a host buffer: the NPU reads the bytes llama
//                                keeps there, and the repacked sidecar it stages
//                                from is built on first use and reused after
//   src1   f32  [K=64, T=128]   128 tokens: the policy floor, and two chunks
//                                of the slot's M, so one counted auto-restart
//                                launch covers the node
//
// run it on an AI-attached machine. off the hardware the backend registers no
// device and the test skips itself.
//
// the test does not call ggml_backend_xdna_free: the device is left to the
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

// the offline gate: with the zero lane budget the backend must open nothing, and
// the band requantization the staging feeds the packet must still track a direct
// fp32 matmul within the requantization error. runs on any machine
static int xdna_test_offline() {
    ggml_backend_xdna_set_threads(0);
    if (ggml_backend_xdna_init(nullptr, 0)) {
        std::printf("FAIL: the zero lane budget still opened an XDNA device\n");
        return 1;
    }
    std::printf("--xdna-threads 0: no device, no hw_context\n");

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

    // the lane budget defaults to zero, which leaves the backend off: the live
    // run asks for lanes explicitly, the way --xdna-threads N does in the server
    int         threads  = 8;
    const char * artifact = NULL;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (argv[i][0] != '-') {
            artifact = argv[i];
        }
    }
    ggml_backend_xdna_set_threads(threads);

    ggml_backend_xdna_device_t dev = ggml_backend_xdna_init(artifact, 0);
    if (!dev) {
        std::printf("SKIP: no XDNA device (no NPU, no runtime, or no artifact)\n");
        return 0;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_get_buffer_type(dev);

    // the weights sit on the NPU buffer, so ggml_backend_tensor_set runs the
    // buffer's set path and the device keeps its own copy of the container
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

        ggml_backend_t backend = ggml_backend_dev_init(dev, "");
        const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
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
        size_t   missing = 0;
        size_t   off     = 0;
        double   worst   = 0.0;
        xdna_check_pass(got, ref, (size_t) N * T, missing, off, worst);
        std::printf("pass 1 (the sidecar is built here): elements: %d, unwritten: %zu, outside tolerance: %zu, worst abs err: %.6f\n",
                    N * T, missing, off, worst);

        // the second pass is the cached fast path: staging copies the block the
        // first pass left in the sidecar rather than re-encoding the tensor, so
        // the same oracle has to hold again
        const enum ggml_status st2 = ggml_backend_graph_compute(backend, gf);
        size_t   missing2 = 0;
        size_t   off2     = 0;
        double   worst2   = 0.0;
        xdna_check_pass(got, ref, (size_t) N * T, missing2, off2, worst2);
        std::printf("pass 2 (the sidecar is copied): elements: %d, unwritten: %zu, outside tolerance: %zu, worst abs err: %.6f\n",
                    N * T, missing2, off2, worst2);
        ggml_backend_xdna_perf_report();

        ggml_backend_free(backend);
        ggml_backend_buffer_free(buf_w);
        ggml_backend_buffer_free(buf_h);
        ggml_free(ctx_h);
        ggml_free(ctx_w);

        if (st != GGML_STATUS_SUCCESS || st2 != GGML_STATUS_SUCCESS || missing != 0 || off != 0
            || missing2 != 0 || off2 != 0) {
            std::printf("FAIL: an NPU pass did not produce the node\n");
            return 1;
        }
        std::printf("OK: the 64 x 32 x 64 slot ran the node on the NPU\n");
        return 0;
    }
}

