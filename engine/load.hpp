#pragma once
#include "tensor.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

inline void show(const char* str) {
    std::cout << str << "\n";
}

struct SafeTensors {
    int fd = -1;
    size_t file_size = 0;
    char* base = nullptr;      // byte 0 of the mmap'd file
    uint64_t data_base = 0;    // 8 + header_len (start of raw tensor bytes)
    std::unordered_map<std::string, Tensor> tensors;

    SafeTensors() = default;
    ~SafeTensors() { release(); }

    // Non-copyable so we never double-munmap or double-close.
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;

    SafeTensors(SafeTensors&& other) noexcept
        : fd(other.fd), file_size(other.file_size), base(other.base),
          data_base(other.data_base), tensors(std::move(other.tensors)) {
        other.fd = -1;
        other.file_size = 0;
        other.base = nullptr;
        other.data_base = 0;
    }

    SafeTensors& operator=(SafeTensors&& other) noexcept {
        if (this != &other) {
            release();
            fd = other.fd;
            file_size = other.file_size;
            base = other.base;
            data_base = other.data_base;
            tensors = std::move(other.tensors);
            other.fd = -1;
            other.file_size = 0;
            other.base = nullptr;
            other.data_base = 0;
        }
        return *this;
    }

    void release() {
        tensors.clear();
        if (base && base != MAP_FAILED) {
            munmap(base, file_size);
        }
        if (fd >= 0) {
            close(fd);
        }
        base = nullptr;
        file_size = 0;
        data_base = 0;
        fd = -1;
    }

    bool has(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    const Tensor& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("SafeTensors: missing tensor '" + name + "'");
        }
        return it->second;
    }

    bool load(const char* path) {
        release();
        if (!path) {
            show("Path not specified");
            return false;
        }

        fd = open(path, O_RDONLY);
        if (fd < 0) {
            show("Error opening file");
            return false;
        }

        struct stat s;
        if (fstat(fd, &s) != 0 || s.st_size < 8) {
            show("Error stating file or file too small");
            release();
            return false;
        }
        file_size = static_cast<size_t>(s.st_size);

        base = static_cast<char*>(mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0));
        if (base == MAP_FAILED) {
            base = nullptr;
            show("mmap failed");
            release();
            return false;
        }

        uint64_t header_len = 0;
        std::memcpy(&header_len, base, sizeof(header_len));
        if (header_len > file_size - 8) {
            show("Invalid safetensors header length");
            release();
            return false;
        }
        data_base = 8 + header_len;

        std::string_view header(base + 8, header_len);
        if (!parse_header(header)) {
            release();
            return false;
        }
        return true;
    }

private:
    static void skip_ws(std::string_view s, size_t& pos) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) {
            ++pos;
        }
    }

    static bool parse_uint64(std::string_view s, size_t& pos, uint64_t& out) {
        skip_ws(s, pos);
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
        uint64_t val = 0;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            val = val * 10 + static_cast<uint64_t>(s[pos] - '0');
            ++pos;
        }
        out = val;
        return true;
    }

    bool parse_header(std::string_view header) {
        size_t pos = 0;
        const size_t data_region_size = file_size - data_base;

        while (pos < header.size()) {
            // Find next quoted key name: "<key>"
            size_t q1 = header.find('"', pos);
            if (q1 == std::string_view::npos) break;
            size_t q2 = header.find('"', q1 + 1);
            if (q2 == std::string_view::npos) {
                show("Malformed safetensors JSON: unterminated key");
                return false;
            }
            std::string_view key = header.substr(q1 + 1, q2 - q1 - 1);

            size_t obj_start = header.find('{', q2 + 1);
            if (obj_start == std::string_view::npos) {
                show("Malformed safetensors JSON: missing '{'");
                return false;
            }
            size_t obj_end = header.find('}', obj_start + 1);
            if (obj_end == std::string_view::npos) {
                show("Malformed safetensors JSON: missing '}'");
                return false;
            }

            std::string_view entry = header.substr(obj_start, obj_end - obj_start + 1);
            pos = obj_end + 1;

            if (key == "__metadata__") continue;

            // Parse dtype
            DType dt = DType::BF16;
            size_t dt_pos = entry.find("\"dtype\"");
            if (dt_pos != std::string_view::npos) {
                size_t dq1 = entry.find('"', entry.find(':', dt_pos) + 1);
                size_t dq2 = (dq1 != std::string_view::npos) ? entry.find('"', dq1 + 1) : std::string_view::npos;
                if (dq1 == std::string_view::npos || dq2 == std::string_view::npos) {
                    show("Malformed dtype field");
                    return false;
                }
                std::string_view dt_str = entry.substr(dq1 + 1, dq2 - dq1 - 1);
                if (dt_str == "BF16") dt = DType::BF16;
                else if (dt_str == "F32") dt = DType::F32;
                else {
                    show("Unsupported tensor dtype in safetensors");
                    return false;
                }
            }

            // Parse shape: [d0] -> {1, d0}, [d0, d1] -> {d0, d1}
            size_t sh_pos = entry.find("\"shape\"");
            if (sh_pos == std::string_view::npos) {
                show("Missing shape field");
                return false;
            }
            size_t lb = entry.find('[', sh_pos);
            size_t rb = (lb != std::string_view::npos) ? entry.find(']', lb + 1) : std::string_view::npos;
            if (lb == std::string_view::npos || rb == std::string_view::npos) {
                show("Malformed shape field");
                return false;
            }

            size_t sp = lb + 1;
            uint64_t dims[2] = {1, 1};
            size_t ndim = 0;
            while (sp < rb && ndim < 2) {
                skip_ws(entry, sp);
                if (sp >= rb) break;
                if (entry[sp] == ',') { ++sp; continue; }
                uint64_t d = 0;
                if (!parse_uint64(entry, sp, d)) {
                    show("Invalid dimension value");
                    return false;
                }
                dims[ndim++] = d;
            }
            size_t rows = (ndim == 1) ? 1 : static_cast<size_t>(dims[0]);
            size_t cols = (ndim == 1) ? static_cast<size_t>(dims[0]) : static_cast<size_t>(dims[1]);

            // Parse data_offsets: [start, end] relative to data_base
            size_t off_pos = entry.find("\"data_offsets\"");
            if (off_pos == std::string_view::npos) {
                show("Missing data_offsets field");
                return false;
            }
            size_t olb = entry.find('[', off_pos);
            if (olb == std::string_view::npos) {
                show("Malformed data_offsets field");
                return false;
            }
            size_t op = olb + 1;
            uint64_t start_off = 0, end_off = 0;
            if (!parse_uint64(entry, op, start_off)) {
                show("Invalid start offset");
                return false;
            }
            skip_ws(entry, op);
            if (op >= entry.size() || entry[op] != ',') {
                show("Malformed data_offsets separator");
                return false;
            }
            ++op;
            if (!parse_uint64(entry, op, end_off)) {
                show("Invalid end offset");
                return false;
            }
            if (start_off > end_off || end_off > data_region_size) {
                show("Tensor data_offsets out of bounds");
                return false;
            }

            const void* ptr = base + data_base + start_off;
            tensors.emplace(std::string(key), Tensor(const_cast<void*>(ptr), rows, cols, dt));
        }
        return true;
    }
};
