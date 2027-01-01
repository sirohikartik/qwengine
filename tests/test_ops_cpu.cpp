#include "../engine/tensor.hpp"
#include "../engine/ops_cpu.hpp"
#include <cassert>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

static inline uint16_t f32_to_bf16_trunc(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(float));
    return static_cast<uint16_t>(bits >> 16);
}

static void print_perf(const char* name, double secs, double flops, double bytes = 0.0) {
    double gflops = flops / (secs * 1e9);
    std::cout << std::left << std::setw(24) << name
              << std::fixed << std::setprecision(4) << (secs * 1e3) << " ms"
              << " | " << std::setprecision(2) << gflops << " GFLOP/s";
    if (bytes > 0.0) {
        double gbs = bytes / (secs * 1e9);
        std::cout << " | " << std::setprecision(2) << gbs << " GB/s";
    }
    std::cout << "\n";
}

class tests_matmul {
    public:
    Tensor m1;
    Tensor m2;

    size_t rows1,cols1,rows2,cols2;


    tests_matmul(size_t rows1, size_t cols1, size_t rows2, size_t cols2) : rows1(rows1), cols1(cols1), rows2(rows2), cols2(cols2) {
        float* data1 = new float[rows1*cols1];
        for(size_t i=0;i<rows1;i++) 
            for(size_t j=0;j<cols1;j++) 
                data1[i*cols1+j] = (i+j)/(float)rows1;

     float* data2 = new float[rows2*cols2];
        for(size_t i=0;i<rows2;i++) 
            for(size_t j=0;j<cols2;j++) 
                data2[i*cols2+j] = (i+j)/(float)rows2;

        m1 = Tensor(data1,rows1,cols1);
        m2 = Tensor(data2,rows2,cols2);
    }


    void validate(Tensor& out) {

        const float* data_out = out.f32();
        const float* d1 = m1.f32();
        const float* d2 = m2.f32();

        for(size_t i=0;i<rows1;i++) 
            for(size_t j=0;j<cols2;j++) {

                float sum = 0.0f;
                for(size_t k =0;k<cols1;k++) {

                    sum+= d1[i*cols1+k] * d2[k*cols2+j];

                }

                assert(std::fabs(data_out[cols2*i + j]-sum)<1e-3f);

            }

    }

};


class tests_matadd {

  public:
    Tensor m1;
    Tensor m2;

    size_t rows1,cols1,rows2,cols2;


    tests_matadd(size_t rows1, size_t cols1, size_t rows2, size_t cols2) : rows1(rows1), cols1(cols1), rows2(rows2), cols2(cols2) {
        float* data1 = new float[rows1*cols1];
        for(size_t i=0;i<rows1;i++) 
            for(size_t j=0;j<cols1;j++) 
                data1[i*cols1+j] = (i+j)/(float)rows1;

     float* data2 = new float[rows2*cols2];
        for(size_t i=0;i<rows2;i++) 
            for(size_t j=0;j<cols2;j++) 
                data2[i*cols2+j] = (i+j)/(float)rows2;

        m1 = Tensor(data1,rows1,cols1);
        m2 = Tensor(data2,rows2,cols2);
    }

    void validate(Tensor& out)  {
        const float* data_out = out.f32();
        const float* d1 = m1.f32();
        const float* d2 = m2.f32();
        
        for(size_t i=0;i<rows1;i++) 
            for(size_t j=0;j<cols1;j++) 
                assert(std::fabs(data_out[i*cols1+j] - d1[i*cols1+j] - d2[i*cols2+j])<1e-3f);

    }


};


int main() {
    using Clock = std::chrono::steady_clock;

    // 1. matmul (1T & 8T)
    tests_matmul test1(1024, 1024, 1024, 2048);
    Tensor out(new float[1024 * 2048], 1024, 2048);
    const double mm_flops = 2.0 * 1024 * 1024 * 2048;

    auto start = Clock::now();
    matmul(test1.m1, test1.m2, out);
    auto end = Clock::now();
    double secs = std::chrono::duration<double>(end - start).count();
    test1.validate(out);
    print_perf("matmul (1T)", secs, mm_flops);

    std::memset(out.f32(), 0, out.size() * sizeof(float));
    start = Clock::now();
    matmul_multithread(test1.m1, test1.m2, out, 8);
    end = Clock::now();
    secs = std::chrono::duration<double>(end - start).count();
    test1.validate(out);
    print_perf("matmul_mt (8T)", secs, mm_flops);

    // 2. matadd (1T & 8T)
    tests_matadd test2(2048, 2048, 2048, 2048);
    Tensor out2(new float[2048 * 2048], 2048, 2048);
    const double add_n = 2048.0 * 2048.0;
    const double add_bytes = 3.0 * add_n * sizeof(float); // read A, read B, write C

    start = Clock::now();
    matadd(test2.m1, test2.m2, out2);
    end = Clock::now();
    secs = std::chrono::duration<double>(end - start).count();
    test2.validate(out2);
    print_perf("matadd (1T)", secs, add_n, add_bytes);

    std::memset(out2.f32(), 0, out2.size() * sizeof(float));
    start = Clock::now();
    matadd_multithread(test2.m1, test2.m2, out2, 8);
    end = Clock::now();
    secs = std::chrono::duration<double>(end - start).count();
    test2.validate(out2);
    print_perf("matadd_mt (8T)", secs, add_n, add_bytes);

    // 3. bf16_to_fp32 correctness
    const float exact_vals[] = {0.0f, -0.0f, 1.0f, -2.5f, 3.140625f, 65280.0f};
    for (float v : exact_vals) {
        uint16_t b = f32_to_bf16_trunc(v);
        float got = bf16_to_fp32(b);
        assert(got == v);
        assert(std::signbit(got) == std::signbit(v));
    }
    assert(std::isinf(bf16_to_fp32(0x7F80)) && bf16_to_fp32(0x7F80) > 0);
    assert(std::isinf(bf16_to_fp32(0xFF80)) && bf16_to_fp32(0xFF80) < 0);
    assert(std::isnan(bf16_to_fp32(0x7FC0)));
    std::cout << std::left << std::setw(24) << "bf16_to_fp32" << "PASS (exact + inf/nan)\n";

    // 4. embed_lookup (Qwen2.5-1.5B shape: vocab=151936, dim=1536)
    const size_t vocab = 151936, dim = 1536;
    std::vector<uint16_t> emb_data(vocab * dim);
    for (size_t tok : {size_t(0), size_t(42), vocab - 1}) {
        for (size_t i = 0; i < dim; i++) {
            float val = (static_cast<float>(tok % 97) - 48.0f) * 0.01f + static_cast<float>(i) * 0.001f;
            emb_data[tok * dim + i] = f32_to_bf16_trunc(val);
        }
    }
    Tensor emb_table(emb_data.data(), vocab, dim, DType::BF16);
    std::vector<float> emb_out(dim, 0.0f);
    Tensor emb_vec(emb_out.data(), 1, dim, DType::F32);

    for (size_t tok : {size_t(0), size_t(42), vocab - 1}) {
        embed_lookup(emb_table, tok, emb_vec);
        for (size_t i = 0; i < dim; i++) {
            assert(emb_vec.f32()[i] == bf16_to_fp32(emb_data[tok * dim + i]));
        }
    }
    const size_t emb_iters = 10000;
    volatile float emb_sink = 0.0f;
    start = Clock::now();
    for (size_t it = 0; it < emb_iters; it++) {
        embed_lookup(emb_table, (it * 31) % vocab, emb_vec);
        emb_sink = emb_vec.f32()[0];
    }
    end = Clock::now();
    (void)emb_sink;
    secs = std::chrono::duration<double>(end - start).count();
    double emb_bytes = static_cast<double>(emb_iters) * dim * (sizeof(uint16_t) + sizeof(float));
    std::cout << std::left << std::setw(24) << "embed_lookup (10k)"
              << std::fixed << std::setprecision(4) << (secs * 1e3) << " ms"
              << " | " << std::setprecision(2) << (secs * 1e6 / emb_iters) << " us/call"
              << " | " << std::setprecision(2) << (emb_bytes / (secs * 1e9)) << " GB/s\n";

    // 5. rmsnorm (Qwen2.5-1.5B shape: [1, 1536], eps=1e-6)
    const float eps = 1e-6f;
    std::vector<float> rms_x(dim), rms_out(dim);
    std::vector<uint16_t> rms_w(dim);
    for (size_t i = 0; i < dim; i++) {
        rms_x[i] = std::sin(static_cast<float>(i) * 0.1f) * 2.0f;
        rms_w[i] = f32_to_bf16_trunc(0.5f + static_cast<float>(i % 13) * 0.1f);
    }
    Tensor tx(rms_x.data(), 1, dim, DType::F32);
    Tensor tw(rms_w.data(), 1, dim, DType::BF16);
    Tensor to(rms_out.data(), 1, dim, DType::F32);

    rmsnorm(tx, tw, to, eps);
    double ss = 0.0;
    for (size_t i = 0; i < dim; i++) ss += static_cast<double>(rms_x[i]) * rms_x[i];
    double inv_rms_ref = 1.0 / std::sqrt(ss / static_cast<double>(dim) + eps);
    for (size_t i = 0; i < dim; i++) {
        double ref = static_cast<double>(rms_x[i]) * bf16_to_fp32(rms_w[i]) * inv_rms_ref;
        assert(std::fabs(rms_out[i] - static_cast<float>(ref)) < 1e-5f);
    }

    // Verify in-place works identically
    std::vector<float> rms_inplace = rms_x;
    Tensor t_ip(rms_inplace.data(), 1, dim, DType::F32);
    rmsnorm(t_ip, tw, t_ip, eps);
    for (size_t i = 0; i < dim; i++) {
        assert(std::fabs(rms_inplace[i] - rms_out[i]) < 1e-6f);
    }

    const size_t rms_iters = 100000;
    volatile float rms_sink = 0.0f;
    start = Clock::now();
    for (size_t it = 0; it < rms_iters; it++) {
        rmsnorm(tx, tw, to, eps);
        rms_sink = to.f32()[0];
    }
    end = Clock::now();
    (void)rms_sink;
    secs = std::chrono::duration<double>(end - start).count();
    double rms_flops = static_cast<double>(rms_iters) * (4.0 * dim + 3.0); // x*x + add, x*w*inv_rms
    double rms_bytes = static_cast<double>(rms_iters) * dim * (2.0 * sizeof(float) + sizeof(uint16_t));
    print_perf("rmsnorm (100k)", secs, rms_flops, rms_bytes);

    // 5b. rmsnorm_multithread (real Qwen2 dim=1536, 1k calls to show thread-spawn overhead)
    std::memset(rms_out.data(), 0, dim * sizeof(float));
    rmsnorm_multithread(tx, tw, to, 8, eps);
    for (size_t i = 0; i < dim; i++) {
        double ref = static_cast<double>(rms_x[i]) * bf16_to_fp32(rms_w[i]) * inv_rms_ref;
        assert(std::fabs(rms_out[i] - static_cast<float>(ref)) < 1e-5f);
    }
    const size_t rms_mt_iters = 1000;
    start = Clock::now();
    for (size_t it = 0; it < rms_mt_iters; it++) {
        rmsnorm_multithread(tx, tw, to, 8, eps);
        rms_sink = to.f32()[0];
    }
    end = Clock::now();
    (void)rms_sink;
    secs = std::chrono::duration<double>(end - start).count();
    double rms_mt_flops = static_cast<double>(rms_mt_iters) * (4.0 * dim + 3.0);
    double rms_mt_bytes = static_cast<double>(rms_mt_iters) * dim * (2.0 * sizeof(float) + sizeof(uint16_t));
    print_perf("rmsnorm_mt 1536 (1k)", secs, rms_mt_flops, rms_mt_bytes);

    // 5c. rmsnorm 1T vs 8T on large vector (dim=1<<20 = 1M floats)
    const size_t big_n = 1u << 20;
    std::vector<float> big_x(big_n), big_out(big_n);
    std::vector<uint16_t> big_w(big_n);
    for (size_t i = 0; i < big_n; i++) {
        big_x[i] = std::sin(static_cast<float>(i % 1024) * 0.05f);
        big_w[i] = f32_to_bf16_trunc(1.0f + static_cast<float>(i % 7) * 0.05f);
    }
    Tensor bx(big_x.data(), 1, big_n, DType::F32);
    Tensor bw(big_w.data(), 1, big_n, DType::BF16);
    Tensor bo(big_out.data(), 1, big_n, DType::F32);
    const double big_flops = 4.0 * big_n + 3.0;
    const double big_bytes = big_n * (2.0 * sizeof(float) + sizeof(uint16_t));

    start = Clock::now();
    rmsnorm(bx, bw, bo, eps);
    end = Clock::now();
    secs = std::chrono::duration<double>(end - start).count();
    print_perf("rmsnorm 1T (1M)", secs, big_flops, big_bytes);

    start = Clock::now();
    rmsnorm_multithread(bx, bw, bo, 8, eps);
    end = Clock::now();
    secs = std::chrono::duration<double>(end - start).count();
    print_perf("rmsnorm_mt 8T (1M)", secs, big_flops, big_bytes);

    // 6. softmax correctness (negative-only + huge shift stability)
    {
        std::vector<float> neg = {-5.0f, -2.0f, -10.0f, -1.0f};
        std::vector<float> neg_mt = neg;
        std::vector<float> shifted = {995.0f, 998.0f, 990.0f, 999.0f};
        softmax(neg.data(), neg.size());
        softmax_multithread(neg_mt.data(), neg_mt.size(), 8);
        softmax(shifted.data(), shifted.size());

        float s1 = 0.0f, s2 = 0.0f;
        for (size_t i = 0; i < neg.size(); i++) {
            assert(neg[i] >= 0.0f && neg[i] <= 1.0f);
            assert(std::fabs(neg[i] - shifted[i]) < 1e-6f);
            assert(std::fabs(neg[i] - neg_mt[i]) < 1e-6f);
            s1 += neg[i];
            s2 += neg_mt[i];
        }
        assert(std::fabs(s1 - 1.0f) < 1e-5f);
        assert(std::fabs(s2 - 1.0f) < 1e-5f);
        std::cout << std::left << std::setw(24) << "softmax (correctness)" << "PASS (neg + shift + mt)\n";
    }

    // 6b. softmax benchmark across attention (512), vocab (151936), and large (1M)
    auto bench_softmax = [&](const char* label1, const char* label8, size_t n, size_t iters) {
        std::vector<float> base(n), buf(n), ref(n);
        for (size_t i = 0; i < n; i++) {
            base[i] = std::sin(static_cast<float>(i % 1024) * 0.07f) * 4.0f;
        }
        ref = base;
        softmax(ref.data(), n);
        buf = base;
        softmax_multithread(buf.data(), n, 8);
        for (size_t i = 0; i < n; i++) {
            assert(std::fabs(buf[i] - ref[i]) < 1e-5f);
        }

        // Approximate FLOPs/element: max (1) + sub+exp+add (~10? count exact ops: 1 cmp + 1 sub + 1 exp + 1 add + 1 mul = 5 FLOPs/el)
        const double sm_flops = static_cast<double>(iters) * 5.0 * static_cast<double>(n);
        const double sm_bytes = static_cast<double>(iters) * 3.0 * static_cast<double>(n) * sizeof(float); // 3 passes

        volatile float sink = 0.0f;
        auto s = Clock::now();
        for (size_t it = 0; it < iters; it++) {
            std::memcpy(buf.data(), base.data(), n * sizeof(float));
            softmax(buf.data(), n);
            sink = buf[0];
        }
        auto e = Clock::now();
        double dt = std::chrono::duration<double>(e - s).count();
        print_perf(label1, dt, sm_flops, sm_bytes);

        s = Clock::now();
        for (size_t it = 0; it < iters; it++) {
            std::memcpy(buf.data(), base.data(), n * sizeof(float));
            softmax_multithread(buf.data(), n, 8);
            sink = buf[0];
        }
        e = Clock::now();
        (void)sink;
        dt = std::chrono::duration<double>(e - s).count();
        print_perf(label8, dt, sm_flops, sm_bytes);
    };

    bench_softmax("softmax 1T (512 x1k)",   "softmax_mt 8T (512 x1k)",   512,    1000);
    bench_softmax("softmax 1T (152k x20)",  "softmax_mt 8T (152k x20)",  151936, 20);
    bench_softmax("softmax 1T (1M x5)",     "softmax_mt 8T (1M x5)",     1u << 20, 5);

    // 7. swiglu (Qwen2.5-1.5B intermediate_size = 8960)
    {
        const size_t inter = 8960;
        std::vector<float> gate(inter), up(inter), sw_out(inter);
        for (size_t i = 0; i < inter; i++) {
            gate[i] = std::sin(static_cast<float>(i) * 0.03f) * 5.0f;
            up[i] = std::cos(static_cast<float>(i) * 0.05f) * 2.0f;
        }
        Tensor tg(gate.data(), 1, inter, DType::F32);
        Tensor tu(up.data(), 1, inter, DType::F32);
        Tensor to_sw(sw_out.data(), 1, inter, DType::F32);

        swiglu(tg, tu, to_sw);
        for (size_t i = 0; i < inter; i++) {
            double g = gate[i];
            double ref = (g / (1.0 + std::exp(-g))) * up[i];
            assert(std::fabs(sw_out[i] - static_cast<float>(ref)) < 1e-5f);
        }

        const size_t iters = 10000;
        volatile float sink = 0.0f;
        start = Clock::now();
        for (size_t it = 0; it < iters; it++) {
            swiglu(tg, tu, to_sw);
            sink = sw_out[0];
        }
        end = Clock::now();
        (void)sink;
        secs = std::chrono::duration<double>(end - start).count();
        double sw_flops = static_cast<double>(iters) * 4.0 * inter; // neg/exp, +1, div, mul
        double sw_bytes = static_cast<double>(iters) * 3.0 * inter * sizeof(float);
        print_perf("swiglu 8960 (10k)", secs, sw_flops, sw_bytes);
    }

    // 8. rope (Qwen2.5-1.5B: 12 Q heads, head_dim=128, theta=1e6)
    {
        const size_t n_heads = 12, head_dim = 128, half = head_dim / 2;
        const size_t total = n_heads * head_dim;
        const float theta = 1000000.0f;
        std::vector<float> base_q(total), q(total);
        for (size_t i = 0; i < total; i++) {
            base_q[i] = std::sin(static_cast<float>(i) * 0.13f);
        }

        // pos=0 must be exact identity
        q = base_q;
        Tensor tq(q.data(), 1, total, DType::F32);
        rope(tq, n_heads, head_dim, 0, theta);
        for (size_t i = 0; i < total; i++) {
            assert(std::fabs(q[i] - base_q[i]) < 1e-6f);
        }

        // pos=37: check exact half-split rotation & norm preservation
        const size_t pos = 37;
        q = base_q;
        rope(tq, n_heads, head_dim, pos, theta);
        for (size_t h = 0; h < n_heads; h++) {
            double norm_before = 0.0, norm_after = 0.0;
            for (size_t i = 0; i < half; i++) {
                double freq = 1.0 / std::pow(static_cast<double>(theta), (2.0 * i) / head_dim);
                double angle = static_cast<double>(pos) * freq;
                double c = std::cos(angle), s = std::sin(angle);
                double x0 = base_q[h * head_dim + i];
                double x1 = base_q[h * head_dim + i + half];
                double r0 = x0 * c - x1 * s;
                double r1 = x0 * s + x1 * c;
                assert(std::fabs(q[h * head_dim + i] - static_cast<float>(r0)) < 1e-5f);
                assert(std::fabs(q[h * head_dim + i + half] - static_cast<float>(r1)) < 1e-5f);
                norm_before += x0 * x0 + x1 * x1;
                norm_after += r0 * r0 + r1 * r1;
            }
            assert(std::fabs(norm_before - norm_after) < 1e-5);
        }

        const size_t iters = 10000;
        volatile float sink = 0.0f;
        start = Clock::now();
        for (size_t it = 0; it < iters; it++) {
            rope(tq, n_heads, head_dim, pos, theta);
            sink = q[0];
        }
        end = Clock::now();
        (void)sink;
        secs = std::chrono::duration<double>(end - start).count();
        double rp_flops = static_cast<double>(iters) * n_heads * half * 6.0;
        double rp_bytes = static_cast<double>(iters) * 2.0 * total * sizeof(float);
        print_perf("rope 12x128 (10k)", secs, rp_flops, rp_bytes);
    }

    // 9. matvec_bf16 (Qwen2.5-1.5B shapes: spawn-per-call vs persistent ThreadPool)
    ThreadPool pool(8);
    auto bench_matvec_bf16 = [&](const char* label_spawn, const char* label_pool,
                                 size_t M, size_t K, bool use_bias, size_t iters, bool verify_all) {
        std::vector<float> xv(K), ov(M, 0.0f);
        std::vector<uint16_t> wv(M * K);
        std::vector<uint16_t> bv(use_bias ? M : 0);
        for (size_t k = 0; k < K; k++) xv[k] = std::sin(static_cast<float>(k % 251) * 0.03f) * 0.1f;
        for (size_t i = 0; i < M * K; i++) wv[i] = f32_to_bf16_trunc(static_cast<float>(static_cast<int>(i % 19) - 9) * 0.01f);
        if (use_bias) {
            for (size_t r = 0; r < M; r++) bv[r] = f32_to_bf16_trunc(static_cast<float>(static_cast<int>(r % 11) - 5) * 0.05f);
        }
        Tensor txv(xv.data(), 1, K, DType::F32);
        Tensor twv(wv.data(), M, K, DType::BF16);
        Tensor tbv(use_bias ? bv.data() : nullptr, 1, use_bias ? M : 0, DType::BF16);
        Tensor tov(ov.data(), 1, M, DType::F32);

        double mv_flops = static_cast<double>(iters) * (2.0 * M * K + (use_bias ? M : 0));
        double mv_bytes = static_cast<double>(iters) * (static_cast<double>(M) * K * sizeof(uint16_t) + K * sizeof(float) + M * sizeof(float));

        auto verify = [&]() {
            size_t check_step = verify_all ? 1 : (M / 64 + 1);
            for (size_t r = 0; r < M; r += check_step) {
                double ref = use_bias ? static_cast<double>(bf16_to_fp32(bv[r])) : 0.0;
                for (size_t k = 0; k < K; k++) {
                    ref += static_cast<double>(xv[k]) * bf16_to_fp32(wv[r * K + k]);
                }
                if (!(std::fabs(ov[r] - static_cast<float>(ref)) < 1e-4f)) {
                    std::cerr << "MISMATCH " << label_pool << " r=" << r << " got=" << ov[r] << " ref=" << ref << " diff=" << std::fabs(ov[r] - ref) << "\n";
                    std::abort();
                }
            }
        };

        // Spawn-per-call
        matvec_bf16(txv, twv, use_bias ? &tbv : nullptr, tov, 8);
        verify();
        volatile float sink = 0.0f;
        auto s = Clock::now();
        for (size_t it = 0; it < iters; it++) {
            matvec_bf16(txv, twv, use_bias ? &tbv : nullptr, tov, 8);
            sink = ov[0];
        }
        auto e = Clock::now();
        double dt = std::chrono::duration<double>(e - s).count();
        print_perf(label_spawn, dt, mv_flops, mv_bytes);

        // Persistent ThreadPool
        std::memset(ov.data(), 0, M * sizeof(float));
        matvec_bf16(txv, twv, use_bias ? &tbv : nullptr, tov, pool);
        verify();
        s = Clock::now();
        for (size_t it = 0; it < iters; it++) {
            matvec_bf16(txv, twv, use_bias ? &tbv : nullptr, tov, pool);
            sink = ov[0];
        }
        e = Clock::now();
        (void)sink;
        dt = std::chrono::duration<double>(e - s).count();
        print_perf(label_pool, dt, mv_flops, mv_bytes);
    };

    bench_matvec_bf16("matvec q_proj spawn x20", "matvec q_proj pool  x20", 1536,   1536, true,  20, true);
    bench_matvec_bf16("matvec gate   spawn x10", "matvec gate   pool  x10", 8960,   1536, false, 10, false);
    bench_matvec_bf16("matvec lmhead spawn x5",  "matvec lmhead pool  x5",  151936, 1536, false, 5,  false);

    // 10. argmax (Qwen2.5-1.5B vocab_size = 151936)
    {
        std::vector<float> neg_logits = {-12.5f, -3.2f, -100.0f, -3.2f, -9.0f};
        Tensor tneg(neg_logits.data(), 1, neg_logits.size(), DType::F32);
        assert(argmax(tneg) == 1); // first max on tie, handles all-negative

        std::vector<float> logits(vocab, -1.0f);
        for (size_t i = 0; i < vocab; i++) logits[i] = std::sin(static_cast<float>(i) * 0.01f);
        const size_t peak = 123456;
        logits[peak] = 42.5f;
        Tensor tlog(logits.data(), 1, vocab, DType::F32);
        assert(argmax(tlog) == peak);

        const size_t iters = 1000;
        volatile size_t idx_sink = 0;
        start = Clock::now();
        for (size_t it = 0; it < iters; it++) {
            idx_sink = argmax(tlog);
        }
        end = Clock::now();
        (void)idx_sink;
        secs = std::chrono::duration<double>(end - start).count();
        double am_flops = static_cast<double>(iters) * vocab;
        double am_bytes = static_cast<double>(iters) * vocab * sizeof(float);
        print_perf("argmax 152k (1k)", secs, am_flops, am_bytes);
    }

    std::cout << "\nAll kernels PASSED!\n";
    return 0;
}
