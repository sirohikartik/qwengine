#pragma once
#include <cassert>
#include <cstddef>
#include <cstdint>

enum class DType { F32, BF16 };

struct Tensor {
    void* data = nullptr;
    size_t dim[2] = {0, 0};
    size_t len = 0;
    DType dtype = DType::F32;

    Tensor() = default;

    Tensor(void* d, size_t r, size_t c, DType dt = DType::F32)
        : data(d), dim{r, c}, len(r * c), dtype(dt) {}

    float* f32() {
        assert(dtype == DType::F32);
        return static_cast<float*>(data);
    }

    const float* f32() const {
        assert(dtype == DType::F32);
        return static_cast<const float*>(data);
    }

    uint16_t* bf16() {
        assert(dtype == DType::BF16);
        return static_cast<uint16_t*>(data);
    }

    const uint16_t* bf16() const {
        assert(dtype == DType::BF16);
        return static_cast<const uint16_t*>(data);
    }

    size_t size() const {
        return len;
    }
};
