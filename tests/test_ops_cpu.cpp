#include "../engine/tensor.hpp"
#include "../engine/ops_cpu.hpp"
#include <cassert>
#include <cmath>
#include <chrono>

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

        float* data_out = out.data;

        for(size_t i=0;i<rows1;i++) 
            for(size_t j=0;j<cols2;j++) {

                float sum = 0.0f;
                for(size_t k =0;k<cols1;k++) {

                    sum+= m1.data[i*cols1+k] * m2.data[k*cols2+j];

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
        
        for(size_t i=0;i<rows1;i++) 
            for(size_t j=0;j<cols1;j++) 
                assert(std::fabs(out.data[i*cols1+j] - m1.data[i*cols1+j] - m2.data[i*cols2+j])<1e-3f);

    }


};


int main() {


    tests_matmul test1(1024,1024,1024,2048);
    Tensor out(new float[1024*2048], 1024,2048);
    auto start = std::chrono::high_resolution_clock::now();
    matmul(test1.m1,test1.m2,out);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout<<"Completed matmul in:"<<duration.count()/1e6<<" seconds\n";

    test1.validate(out);


    start = std::chrono::high_resolution_clock::now();
    matmul_multithread(test1.m1,test1.m2,out,8);
    end = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout<<"Completed matmul in:"<<duration.count()/1e6<<" seconds\n";
    test1.validate(out);


    tests_matadd test2(2048,2048,2048,2048);

    Tensor out2(new float[2048*2048], 2048, 2048);
    start = std::chrono::high_resolution_clock::now();
    matadd(test2.m1,test2.m2,out2);
    end = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout<<"Completed matadd in:"<<duration.count()/1e3<<" milliseconds\n";

    test2.validate(out2);

    start = std::chrono::high_resolution_clock::now();
    matadd_multithread(test2.m1,test2.m2,out2,8);
    end = std::chrono::high_resolution_clock::now();
    duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout<<"Completed matadd in:"<<duration.count()/1e3<<" milliseconds\n";

    test2.validate(out2);




    return 0;
}
