#pragma once
#include<unistd.h>


struct Tensor {
    float* data; // raw pointer to data in memory
    size_t dim[2]; 
    size_t len;

    Tensor() {}

    Tensor(float* d, size_t r, size_t c) : data(d) {
    
        dim[0] = r;
        dim[1] = c;
        len = dim[0]*dim[1];

    }

    Tensor(const Tensor& t) {

        data = t.data;
        dim[0] = t.dim[0];
        dim[1] = t.dim[1];
        len = t.len;
    }

    Tensor& operator= (const Tensor& t) {

        data = t.data;
        dim[0] = t.dim[0];
        dim[1] = t.dim[1];
        len = t.len;
        return *this;

    }
        
    size_t size() {
            return len;
        }
};
