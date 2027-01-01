
#pragma  once 
#include "load.hpp"
#include "tensor.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>


void matmul(Tensor& t1, Tensor& t2,Tensor& dest) {
    
    const float* data1 = t1.f32();
    const float* data2 = t2.f32();
    float* out = dest.f32();

    size_t cols1 = t1.dim[1],cols2=t2.dim[1], rows1 = t1.dim[0], rows2 = t2.dim[0];

    if(dest.dim[0] != rows1 || dest.dim[1] != cols2) { show("Output dim do not match"); return;}

    if(cols1!=rows2){ show("Matrix dimensions do not match."); return; }
    std::memset(out, 0, rows1 * cols2 * sizeof(float));


    for(size_t i=0;i<rows1;i++) 
            for(size_t k = 0;k<cols1;k++) 
            {
                float a = data1[i*cols1+k];
                    for(size_t j =0;j<cols2;j++) 
                        out[i*cols2 + j] += a* data2[k*cols2 + j];
            }
                

       
       
    }


void matmul_multithread(Tensor& t1, Tensor& t2,Tensor& dest,size_t num_workers) {
    
    const float* data1 = t1.f32();
    const float* data2 = t2.f32();
    float* out = dest.f32();

    size_t cols1 = t1.dim[1],cols2=t2.dim[1], rows1 = t1.dim[0], rows2 = t2.dim[0];

    if(dest.dim[0] != rows1 || dest.dim[1] != cols2) { show("Output dim do not match"); return;}

    if(cols1!=rows2){ show("Matrix dimensions do not match."); return; }
    std::memset(out, 0, rows1 * cols2 * sizeof(float));
    
    auto worker  = [&](size_t i_start, size_t i_end) {

    for(size_t i=i_start;i<i_end;i++) 
            for(size_t k = 0;k<cols1;k++) 
            {
                float a = data1[i*cols1+k];
                    for(size_t j =0;j<cols2;j++) 
                        out[i*cols2 + j] += a* data2[k*cols2 + j];
            }};

    const size_t num_threads = num_workers;
    const size_t chunk =  (rows1 + num_threads-1) / num_threads;

    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    for(size_t t = 0;t<num_threads;t++) {

        size_t i_start = t*chunk;
        if(i_start >= rows1) break;
        size_t i_end = std::min(i_start + chunk,rows1);
        threads.emplace_back(worker,i_start,i_end);
    }

    for(auto& th : threads) th.join();
       
    }


void matadd(Tensor& t1, Tensor&t2, Tensor& dest) {

    const float* data1 = t1.f32();
    const float* data2 = t2.f32();
    float* out = dest.f32();

    size_t r1 = t1.dim[0];
    size_t r2 = t2.dim[0];
    size_t c1 = t1.dim[1];
    size_t c2 = t2.dim[1];

    if( r1!=r2 || r1!=dest.dim[0] || c1 != c2 || c1 != dest.dim[1] ) {
        show("Dimensions do not match.");
        return;}

    for(size_t i=0;i<r1;i++) 
        for(size_t j=0;j<c1;j++) 
            out[i*c1+j] = data1[i*c1+j] + data2[i*c1+j];
}

void matadd_multithread(Tensor& t1, Tensor&t2, Tensor& dest,size_t num_workers) {

    const float* data1 = t1.f32();
    const float* data2 = t2.f32();
    float* out = dest.f32();

    size_t r1 = t1.dim[0];
    size_t r2 = t2.dim[0];
    size_t c1 = t1.dim[1];
    size_t c2 = t2.dim[1];

    if( r1!=r2 || r1!=dest.dim[0] || c1 != c2 || c1 != dest.dim[1] ) {
        show("Dimensions do not match.");
        return;}

    auto worker = [&](size_t i_start,size_t i_end) {
    for(size_t i=i_start;i<i_end;i++) 
        for(size_t j=0;j<c1;j++) 
            out[i*c1+j] = data1[i*c1+j] + data2[i*c1+j];
    };

    const size_t num_threads = num_workers;
    const size_t chunk =  (r1 + num_threads-1) / num_threads;

    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    for(size_t t = 0;t<num_threads;t++) {

        size_t i_start = t*chunk;
        if(i_start >= r1) break;
        size_t i_end = std::min(i_start + chunk,r1);
        threads.emplace_back(worker,i_start,i_end);
    }

    for(auto& th : threads) th.join();



}

inline float bf16_to_fp32(uint16_t b){
    
    uint32_t bits = static_cast<uint32_t> (b) << 16;
    float o;
    std::memcpy(&o, &bits, sizeof(float));
    return o;

}


inline void embed_lookup(const Tensor& table_bf16, size_t token_id, Tensor& out_32) {
    const size_t dim = table_bf16.dim[1];

    if(token_id >= table_bf16.dim[0] || out_32.size() < dim) {
        show("embed_lookup : index or output size mismatch.");
        return;
    }

    const uint16_t* row = table_bf16.bf16() + token_id*dim;
    float* out = out_32.f32();
    for(size_t i = 0;i<dim;i++)
        out[i] = bf16_to_fp32(row[i]);
}


inline void rmsnorm(const Tensor& x_f32, const Tensor& w_bf16, Tensor& out_f32, float eps = 1e-6f) {

    float sum = 0.0f;

    if(x_f32.dim[1] != w_bf16.dim[1] || x_f32.dim[1] != out_f32.dim[1]) {
        show("Dimensions do not match.");
        return;
    }

    if(x_f32.dim[1] == 0 ) {
        show("Vector cannot be of zero length.");
        return;
    }

    for(size_t i=0;i<x_f32.dim[1];i++) {
        sum += x_f32.f32()[i]*x_f32.f32()[i];
    }
    sum /= x_f32.dim[1];
    sum += eps;
    float inv_rms = 1/std::sqrt(sum);

    for(size_t i =0;i<x_f32.dim[1];i++) {
            out_f32.f32()[i] = x_f32.f32()[i] * bf16_to_fp32(w_bf16.bf16()[i]) * inv_rms ;
    }

}

// slower
inline void rmsnorm_multithread(const Tensor& x_f32, const Tensor& w_bf16, Tensor& out_f32, size_t num_workers, float eps = 1e-6f) {

    const size_t n = x_f32.dim[1];
    if(n != w_bf16.dim[1] || n != out_f32.dim[1]) {
        show("Dimensions do not match.");
        return;
    }

    if(n == 0) {
        show("Vector cannot be of zero length.");
        return;
    }

    const float* x = x_f32.f32();
    const uint16_t* w = w_bf16.bf16();
    float* out = out_f32.f32();

    float sum = 0.0f;
    for(size_t i = 0; i < n; i++) {
        sum += x[i] * x[i];
    }
    sum /= n;
    sum += eps;
    float inv_rms = 1.0f / std::sqrt(sum);

    const size_t num_threads = std::max<size_t>(1, num_workers);
    const size_t chunk = (n + num_threads - 1) / num_threads;

    auto worker = [&](size_t i_start, size_t i_end) {
        for(size_t i = i_start; i < i_end; i++) {
            out[i] = x[i] * bf16_to_fp32(w[i]) * inv_rms;
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    for(size_t i = 0; i < num_threads; i++) {
        size_t i_start = chunk * i;
        if(i_start >= n) break;
        size_t i_end = std::min(i_start + chunk, n);
        threads.emplace_back(worker, i_start, i_end);
    }

    for(auto& th : threads) th.join();
}

inline void softmax(float* x, size_t n) {
    if(n == 0) return;

    float max_val = x[0];
    for(size_t i = 1; i < n; i++) max_val = std::max(max_val, x[i]);

    float sum = 0.0f;
    for(size_t i = 0; i < n; i++) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }

    float inv_sum = 1.0f / sum;
    for(size_t i = 0; i < n; i++) {
        x[i] *= inv_sum;
    }
}

inline void softmax_multithread(float* x, size_t n, size_t num_workers) {
    if(n == 0) return;

    const size_t num_threads = std::min(n, std::max<size_t>(1, num_workers));
    const size_t chunk = (n + num_threads - 1) / num_threads;

    // Pass 1: parallel max reduction
    std::vector<float> local_max(num_threads, x[0]);
    std::vector<std::thread> threads;
    threads.reserve(num_threads);

    for(size_t t = 0; t < num_threads; t++) {
        size_t i_start = t * chunk;
        if(i_start >= n) break;
        size_t i_end = std::min(i_start + chunk, n);
        threads.emplace_back([&, t, i_start, i_end]() {
            float m = x[i_start];
            for(size_t i = i_start + 1; i < i_end; i++) {
                m = std::max(m, x[i]);
            }
            local_max[t] = m;
        });
    }
    for(auto& th : threads) th.join();

    float max_val = local_max[0];
    for(size_t t = 1; t < threads.size(); t++) max_val = std::max(max_val, local_max[t]);

    // Pass 2: parallel exp(x - max) + local sum reduction
    std::vector<float> local_sum(num_threads, 0.0f);
    threads.clear();

    for(size_t t = 0; t < num_threads; t++) {
        size_t i_start = t * chunk;
        if(i_start >= n) break;
        size_t i_end = std::min(i_start + chunk, n);
        threads.emplace_back([&, t, i_start, i_end]() {
            float s = 0.0f;
            for(size_t i = i_start; i < i_end; i++) {
                float e = std::exp(x[i] - max_val);
                x[i] = e;
                s += e;
            }
            local_sum[t] = s;
        });
    }
    for(auto& th : threads) th.join();

    float sum = 0.0f;
    for(size_t t = 0; t < threads.size(); t++) sum += local_sum[t];
    float inv_sum = 1.0f / sum;

    // Pass 3: parallel normalize
    threads.clear();
    for(size_t t = 0; t < num_threads; t++) {
        size_t i_start = t * chunk;
        if(i_start >= n) break;
        size_t i_end = std::min(i_start + chunk, n);
        threads.emplace_back([&, i_start, i_end]() {
            for(size_t i = i_start; i < i_end; i++) {
                x[i] *= inv_sum;
            }
        });
    }
    for(auto& th : threads) th.join();
}
