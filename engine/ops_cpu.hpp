
#pragma  once 
#include "load.hpp"
#include "tensor.hpp"
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>


void matmul(Tensor& t1, Tensor& t2,Tensor& dest) {
    
    float* data1 = t1.data;
    float* data2 = t2.data;

    size_t cols1 = t1.dim[1],cols2=t2.dim[1], rows1 = t1.dim[0], rows2 = t2.dim[0];

    if(dest.dim[0] != rows1 || dest.dim[1] != cols2) { show("Output dim do not match"); return;}

    if(cols1!=rows2){ show("Matrix dimensions do not match."); return; }
    std::memset(dest.data, 0, rows1 * cols2 * sizeof(float));


    for(size_t i=0;i<rows1;i++) 
            for(size_t k = 0;k<cols1;k++) 
            {
                float a = data1[i*cols1+k];
                    for(size_t j =0;j<cols2;j++) 
                        dest.data[i*cols2 + j] += a* data2[k*cols2 + j];
            }
                

       
       
    }


void matmul_multithread(Tensor& t1, Tensor& t2,Tensor& dest,size_t num_workers) {
    
    float* data1 = t1.data;
    float* data2 = t2.data;

    size_t cols1 = t1.dim[1],cols2=t2.dim[1], rows1 = t1.dim[0], rows2 = t2.dim[0];

    if(dest.dim[0] != rows1 || dest.dim[1] != cols2) { show("Output dim do not match"); return;}

    if(cols1!=rows2){ show("Matrix dimensions do not match."); return; }
    std::memset(dest.data, 0, rows1 * cols2 * sizeof(float));
    
    auto worker  = [&](size_t i_start, size_t i_end) {

    for(size_t i=i_start;i<i_end;i++) 
            for(size_t k = 0;k<cols1;k++) 
            {
                float a = data1[i*cols1+k];
                    for(size_t j =0;j<cols2;j++) 
                        dest.data[i*cols2 + j] += a* data2[k*cols2 + j];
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

    size_t r1 = t1.dim[0];
    size_t r2 = t2.dim[0];
    size_t c1 = t1.dim[1];
    size_t c2 = t2.dim[1];

    if( r1!=r2 || r1!=dest.dim[0] || c1 != c2 || c1 != dest.dim[1] ) {
        show("Dimensions do not match.");
        return;}

    for(size_t i=0;i<r1;i++) 
        for(size_t j=0;j<c1;j++) 
            dest.data[i*c1+j] = t1.data[i*c1+j] + t2.data[i*c1+j];
}

void matadd_multithread(Tensor& t1, Tensor&t2, Tensor& dest,size_t num_workers) {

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
            dest.data[i*c1+j] = t1.data[i*c1+j] + t2.data[i*c1+j];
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


