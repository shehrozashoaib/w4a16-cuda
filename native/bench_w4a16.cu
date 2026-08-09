#include "w4a16_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK_CUBLAS(call) do { \
    cublasStatus_t err__ = (call); \
    if (err__ != CUBLAS_STATUS_SUCCESS) { \
        std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, static_cast<int>(err__)); \
        std::exit(1); \
    } \
} while (0)

struct Quantized {
    std::vector<unsigned int> qweight;
    std::vector<__half> scales;
    std::vector<__half> zeros;
};

struct DeviceBuffers {
    unsigned int* qweight = nullptr;
    __half* scales = nullptr;
    __half* zeros = nullptr;
    __half* x = nullptr;
    __half* y = nullptr;
    __half* W = nullptr;
};

struct KernelSpec {
    const char* name;
    int rows_per_block;
    bool shared_x;
    void (*launch)(const unsigned int*, const __half*, const __half*, const __half*, __half*, int, int, int, int);
};

static float half_to_float(__half h) {
    return __half2float(h);
}

static __half float_to_half(float x) {
    return __float2half(x);
}

static std::vector<__half> make_random_half(size_t n, float scale, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<__half> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = float_to_half(dist(rng));
    }
    return out;
}

static Quantized quantize_w4_cpu(const std::vector<__half>& W, int N, int K, int G) {
    Quantized q;
    const int K8 = K / 8;
    const int groups = K / G;
    q.qweight.resize(static_cast<size_t>(N) * K8);
    q.scales.resize(static_cast<size_t>(N) * groups);
    q.zeros.resize(static_cast<size_t>(N) * groups);

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < groups; ++g) {
            float wmin = std::numeric_limits<float>::infinity();
            float wmax = -std::numeric_limits<float>::infinity();
            const int k_start = g * G;
            for (int j = 0; j < G; ++j) {
                float w = half_to_float(W[static_cast<size_t>(n) * K + k_start + j]);
                wmin = std::min(wmin, w);
                wmax = std::max(wmax, w);
            }

            float scale = std::max(wmax - wmin, 1.0e-8f) / 15.0f;
            float zero = std::round(-wmin / scale);
            zero = std::min(15.0f, std::max(0.0f, zero));
            q.scales[static_cast<size_t>(n) * groups + g] = float_to_half(scale);
            q.zeros[static_cast<size_t>(n) * groups + g] = float_to_half(zero);

            for (int kk = k_start; kk < k_start + G; kk += 8) {
                unsigned int packed = 0;
                for (int j = 0; j < 8; ++j) {
                    float w = half_to_float(W[static_cast<size_t>(n) * K + kk + j]);
                    int qi = static_cast<int>(std::round(w / scale + zero));
                    qi = std::min(15, std::max(0, qi));
                    packed |= static_cast<unsigned int>(qi) << (4 * j);
                }
                q.qweight[static_cast<size_t>(n) * K8 + kk / 8] = packed;
            }
        }
    }
    return q;
}

static std::vector<float> dequant_gemv_ref(const Quantized& q, const std::vector<__half>& x,
                                           int N, int K, int G) {
    const int K8 = K / 8;
    const int groups = K / G;
    std::vector<float> y(N, 0.0f);
    for (int n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int kk = 0; kk < K8; ++kk) {
            unsigned int packed = q.qweight[static_cast<size_t>(n) * K8 + kk];
            int k0 = kk * 8;
            int g = k0 / G;
            float s = half_to_float(q.scales[static_cast<size_t>(n) * groups + g]);
            float z = half_to_float(q.zeros[static_cast<size_t>(n) * groups + g]);
            for (int j = 0; j < 8; ++j) {
                int qi = (packed >> (4 * j)) & 0xF;
                acc += (static_cast<float>(qi) - z) * s * half_to_float(x[k0 + j]);
            }
        }
        y[n] = acc;
    }
    return y;
}

static float rel_l2(const std::vector<__half>& got, const std::vector<float>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        double diff = static_cast<double>(half_to_float(got[i])) - ref[i];
        num += diff * diff;
        den += static_cast<double>(ref[i]) * ref[i];
    }
    return static_cast<float>(std::sqrt(num / std::max(den, 1.0e-30)));
}

template <typename Fn>
static float median_ms(Fn&& fn, int iters, int warmup, void* flush_buf, size_t flush_bytes) {
    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> times;
    times.reserve(iters);
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    for (int i = 0; i < iters; ++i) {
        if (flush_buf && flush_bytes) {
            CHECK_CUDA(cudaMemset(flush_buf, 0, flush_bytes));
        }
        CHECK_CUDA(cudaEventRecord(start));
        fn();
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms);
    }
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static int blocks_for(int N, int rows_per_block) {
    return (N + rows_per_block - 1) / rows_per_block;
}

static void launch_v1(const unsigned int* qw, const __half* s, const __half* z,
                      const __half* x, __half* y, int N, int K, int G, int blocks) {
    w4a16_v1_naive<<<blocks, W4A16_THREADS>>>(qw, s, z, x, y, N, K, G);
}

static void launch_v2(const unsigned int* qw, const __half* s, const __half* z,
                      const __half* x, __half* y, int N, int K, int G, int blocks) {
    w4a16_v2_warp_row<<<blocks, W4A16_THREADS>>>(qw, s, z, x, y, N, K, G);
}

static void launch_v3(const unsigned int* qw, const __half* s, const __half* z,
                      const __half* x, __half* y, int N, int K, int G, int blocks) {
    w4a16_v3_int4<<<blocks, W4A16_THREADS>>>(qw, s, z, x, y, N, K, G);
}

static void launch_v4(const unsigned int* qw, const __half* s, const __half* z,
                      const __half* x, __half* y, int N, int K, int G, int blocks) {
    w4a16_v4_shared_x<<<blocks, W4A16_THREADS, static_cast<size_t>(K) * sizeof(__half)>>>(qw, s, z, x, y, N, K, G);
}

static int parse_arg(int argc, char** argv, const char* name, int fallback) {
    std::string needle = std::string("--") + name + "=";
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.rfind(needle, 0) == 0) {
            return std::stoi(arg.substr(needle.size()));
        }
    }
    return fallback;
}

int main(int argc, char** argv) {
    int K = parse_arg(argc, argv, "K", 4096);
    int N = parse_arg(argc, argv, "N", 4096);
    int iters = parse_arg(argc, argv, "iters", 20);
    int warmup = parse_arg(argc, argv, "warmup", 5);
    int G = W4A16_GROUP_SIZE;

    if (K % G != 0 || K % 32 != 0) {
        std::fprintf(stderr, "K must be divisible by %d and 32\n", G);
        return 1;
    }

    std::printf("native W4A16 benchmark: N=%d K=%d G=%d\n", N, K, G);

    auto W = make_random_half(static_cast<size_t>(N) * K, 0.02f, 0);
    auto x = make_random_half(K, 1.0f, 1);
    Quantized q = quantize_w4_cpu(W, N, K, G);
    auto ref = dequant_gemv_ref(q, x, N, K, G);

    DeviceBuffers d;
    CHECK_CUDA(cudaMalloc(&d.qweight, q.qweight.size() * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&d.scales, q.scales.size() * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d.zeros, q.zeros.size() * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d.x, x.size() * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d.y, static_cast<size_t>(N) * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d.W, W.size() * sizeof(__half)));
    CHECK_CUDA(cudaMemcpy(d.qweight, q.qweight.data(), q.qweight.size() * sizeof(unsigned int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d.scales, q.scales.data(), q.scales.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d.zeros, q.zeros.data(), q.zeros.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d.x, x.data(), x.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d.W, W.data(), W.size() * sizeof(__half), cudaMemcpyHostToDevice));

    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    void* flush_buf = nullptr;
    size_t flush_bytes = static_cast<size_t>(prop.l2CacheSize) * 3 / 2;
    CHECK_CUDA(cudaMalloc(&flush_buf, flush_bytes));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    const __half alpha = float_to_half(1.0f);
    const __half beta = float_to_half(0.0f);
    auto cublas_fn = [&]() {
        CHECK_CUBLAS(cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            N, 1, K,
            &alpha,
            d.W, CUDA_R_16F, K,
            d.x, CUDA_R_16F, K,
            &beta,
            d.y, CUDA_R_16F, N,
            CUDA_R_16F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    std::vector<KernelSpec> kernels = {
        {"cuBLAS FP16", 0, false, nullptr},
        {"v1 naive", W4A16_ROWS_PER_BLOCK_V1, false, launch_v1},
        {"v2 warp/row", W4A16_ROWS_PER_BLOCK_WARP, false, launch_v2},
        {"v3 int4", W4A16_ROWS_PER_BLOCK_WARP, false, launch_v3},
        {"v4 shared-x", W4A16_ROWS_PER_BLOCK_WARP, true, launch_v4},
    };

    float base_ms = median_ms([&]() { cublas_fn(); }, iters, warmup, flush_buf, flush_bytes);

    const double fp16_bytes = static_cast<double>(N) * K * 2 + K * 2 + N * 2;
    const double w4_bytes = static_cast<double>(q.qweight.size()) * 4 +
                            static_cast<double>(q.scales.size()) * 2 +
                            static_cast<double>(q.zeros.size()) * 2 +
                            K * 2 + N * 2;

    std::printf("%-18s %10s %10s %10s %10s\n", "implementation", "rel_err", "ms", "GB/s", "speedup");
    std::printf("%-18s %10s %10.4f %10.1f %10.2f\n",
                "cuBLAS FP16", "-", base_ms, fp16_bytes / (base_ms * 1e-3) / 1e9, 1.0);

    std::vector<__half> y_host(N);
    for (const auto& spec : kernels) {
        if (!spec.launch) continue;
        int blocks = blocks_for(N, spec.rows_per_block);
        auto fn = [&]() {
            spec.launch(d.qweight, d.scales, d.zeros, d.x, d.y, N, K, G, blocks);
        };
        fn();
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(y_host.data(), d.y, static_cast<size_t>(N) * sizeof(__half), cudaMemcpyDeviceToHost));
        float err = rel_l2(y_host, ref);
        float ms = median_ms(fn, iters, warmup, flush_buf, flush_bytes);

        std::printf("%-18s %10.2e %10.4f %10.1f %10.2f\n",
                    spec.name, err, ms, w4_bytes / (ms * 1e-3) / 1e9, base_ms / ms);
    }

    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaFree(d.qweight));
    CHECK_CUDA(cudaFree(d.scales));
    CHECK_CUDA(cudaFree(d.zeros));
    CHECK_CUDA(cudaFree(d.x));
    CHECK_CUDA(cudaFree(d.y));
    CHECK_CUDA(cudaFree(d.W));
    CHECK_CUDA(cudaFree(flush_buf));
    return 0;
}
