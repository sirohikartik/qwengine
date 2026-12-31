
#pragma  once 
#include "load.hpp"
#include "tensor.hpp"
#include <thread>


void matmul(Tensor& t1, Tensor& t2,Tensor& dest) {
    
    float* data1 = t1.data;
    float* data2 = t2.data;

    size_t cols1 = t1.dim[1],cols2=t2.dim[1], rows1 = t1.dim[0], rows2 = t2.dim[0];
   
    if(dest.dim[0] != rows1 || dest.dim[1] != cols2) { show("Output dim do not match"); return;}

    if(cols1!=rows2){ show("Matrix dimensions do not match."); return; }
 
    for(size_t i=0;i<rows1;i++) 
            for(size_t j = 0;j<cols2;j++) {
                float sum = 0.0f;
                for(size_t k =0;k<rows2;k++) 
                        sum += data1[i*cols1 + k] * data2[k*cols2 + j];

                dest.data[i*cols2 + j] = sum;
            }

       
       
    }
