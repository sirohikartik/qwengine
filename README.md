# qwengine

A from-scratch C++17 inference engine for `Qwen/Qwen2.5-1.5B` (BF16) with zero ML dependencies, zero BLAS, and zero OpenMP.

- Zero-copy `mmap` SafeTensors loader (hand-written flat JSON header parser, all 338 tensors verified)
- Custom `DType::F32` / `DType::BF16` tensor views with on-the-fly BF16-to-FP32 widening
- Persistent C++17 `ThreadPool` (`std::mutex` + `std::condition_variable`, main thread as worker 0)
- Full 28-layer Qwen2 forward pass with GQA (12 Q / 2 KV heads), Q/K/V biases, half-split RoPE (`theta=1e6`), SwiGLU, RMSNorm (`eps=1e-6`), tied `lm_head`, and FP32 KV cache
- End-to-end greedy decode verified on `Qwen/Qwen2.5-1.5B`

## Codebase

| File | Lines | Purpose |
|---|---:|---|
| `engine/tensor.hpp` | 42 | Lightweight `Tensor` view (`void*`, `dim[2]`, `DType::F32`/`BF16`) with asserted accessors |
| `engine/load.hpp` | 268 | RAII `mmap` + flat JSON header parser for SafeTensors |
| `engine/thread_pool.hpp` | 107 | Persistent `ThreadPool` with `parallel_for(n, fn)` |
| `engine/ops_cpu.hpp` | 461 | CPU kernels (`matmul`, `matadd`, `bf16_to_fp32`, `embed_lookup`, `rmsnorm`, `softmax`, `swiglu`, `rope`, `matvec_bf16`, `argmax`) |
| `engine/model.hpp` | 196 | `LayerWeights`, `Model`, KV cache, and `forward()` |
| `engine/run.cpp` | 77 | End-to-end prefill + autoregressive decode benchmark |
| `engine/exp.cpp` | 29 | SafeTensors header and tensor sanity check |
| `engine/ops_cuda.hpp` | 0 | Placeholder for future CUDA backend |
| `tests/test_ops_cpu.cpp` | 550 | Correctness assertions + GFLOP/s and GB/s benchmarks |
| **Total** | **1,730** | **1,180 lines in `engine/`, 550 lines in `tests/`** |

## Model Spec (`Qwen/Qwen2.5-1.5B`)

- File size: `2.9G` on disk (`3.09 GB` decimal), `338` tensors, all `BF16`
- Safetensors header: `header_len = 38528`, `data_base = 38536`
- Dimensions: `hidden_size = 1536`, `intermediate_size = 8960`, `num_hidden_layers = 28`, `vocab_size = 151936`
- Attention: `num_attention_heads = 12`, `num_key_value_heads = 2`, `head_dim = 128`, `kv_dim = 256`, `q/k/v` biases present, `o_proj` bias absent
- Norms / RoPE: `rms_norm_eps = 1e-6`, `rope_theta = 1000000.0` (half-split pairing `(i, i + 64)`)
- Embeddings: `tie_word_embeddings = true` (`lm_head.weight` aliases `model.embed_tokens.weight`)
- KV cache (FP32, `max_seq = 2048`): `2 * 28 * 2048 * 256 * 4 B = ~117 MB`

## Quickstart

### 1. Download weights

```bash
hf download Qwen/Qwen2.5-1.5B --local-dir Qwen2.5-1.5B
```

### 2. Build with CMake

Requires CMake >= 3.16 and a C++17 compiler. Builds with `-O3 -fassociative-math -fno-signed-zeros -fno-trapping-math -Wall -Wextra` (targeted flags keep `std::isinf`/`std::isnan` intact, unlike full `-ffast-math`).

```bash
cmake -B build && cmake --build build -j
```

### 3. Run targets

```bash
# End-to-end Qwen2.5-1.5B greedy decode (prefill + decode timing)
./build/qwengine

# All CPU kernel correctness checks + GFLOP/s & GB/s benchmarks
# (built with -UNDEBUG so assert() stays active in Release mode)
./build/test_cpu

# SafeTensors loader verification
./build/exp
```

### Direct compile (without CMake)

```bash
clang++ -std=c++17 -O3 -fassociative-math -fno-signed-zeros -fno-trapping-math -Wall -Wextra engine/run.cpp -o engine/run && ./engine/run
clang++ -std=c++17 -O3 -fassociative-math -fno-signed-zeros -fno-trapping-math -Wall -Wextra tests/test_ops_cpu.cpp -o test_cpu && ./test_cpu
```

### Verified end-to-end output

```text
Prompt:    "The capital of France is"        [785, 6722, 315, 9625, 374]
Generated: " Paris. The capital of France"   [12095, 13, 576, 6722, 315, 9625]
Prefill predictions: [' following', ' of', ' the', ' is', ' Paris']
```

---

## Performance Benchmarks

### 1. FP32 `matmul` optimization progression (Apple M1 Air)

Shape: `[1024, 1024] x [1024, 2048]` (`4.295 GFLOPs`).

```text
Naive i-j-k (1T)   |                                          ~0.95 GFLOP/s  (~4520 ms)
i-k-j (1T)         | #######                                  20.94 GFLOP/s  (205.14 ms)
i-k-j (2T)         | ########                                 21.62 GFLOP/s  (198.61 ms)
i-k-j (4T)         | ##################                       50.97 GFLOP/s  ( 84.27 ms)
i-k-j (8T, peak)   | ######################################## 113.83 GFLOP/s ( 37.73 ms)
```

- Single-core `i-j-k` -> `i-k-j`: `~22x` speedup from cache-friendly streaming
- Total `i-j-k` (1T) -> `i-k-j` (8T): `~120x` speedup (`94.55-113.83 GFLOP/s` across runs)

### 2. BF16 `matvec_bf16`: plain `-O3` vs associative-math (Apple M1 Air)

Flags: `-O3 -fassociative-math -fno-signed-zeros -fno-trapping-math`.
M1 Air theoretical LPDDR4X peak is `68.25 GB/s`. Because BF16 `matvec` executes `2` FLOPs per `2`-byte weight (`1.0 FLOP/byte`), `GFLOP/s` tracks `GB/s` almost 1:1.

```text
q_proj  (1536x1536, x20)
  -O3 only          | ###                                       4.40 GFLOP/s ( 4.41 GB/s |  21.46 ms)
  +assoc-math spawn | ##########################               43.32 GFLOP/s (43.41 GB/s |   2.18 ms)
  +assoc-math pool  | ######################################## 66.92 GFLOP/s (67.07 GB/s |   1.41 ms)

gate    (8960x1536, x10)
  -O3 only          | ####                                      5.53 GFLOP/s ( 5.54 GB/s |  49.74 ms)
  +assoc-math spawn | ################################         42.46 GFLOP/s (42.53 GB/s |   6.48 ms)
  +assoc-math pool  | ###################################      46.56 GFLOP/s (46.63 GB/s |   5.91 ms)

lm_head (151936x1536, x5, cold 445 MB)
  -O3 only          | #########                                12.30 GFLOP/s (12.32 GB/s | 189.71 ms)
  +assoc-math       | ######################################## 52.43 GFLOP/s (52.50 GB/s |  44.51 ms)
```

- `q_proj` and `gate` benefit from L2/SLC cache reuse across repeated benchmark iterations; `lm_head` (`445 MB`) exceeds cache and measures sustained DRAM streaming (`52.50 GB/s`, ~77% of theoretical peak).
- Persistent `ThreadPool` saved `~38 us/call` on `q_proj` (`1.54x` faster than spawn-per-call) and `~57 us/call` on `gate` (`1.10x` faster).
- Note: full `-ffast-math` failed `std::isinf(bf16_to_fp32(0x7F80))`; targeted associative flags passed all assertions including `+inf`, `-inf`, and `NaN`.

### 3. Complete CPU kernel suite (Apple M1 Air, `-O3 -fassociative-math -fno-signed-zeros -fno-trapping-math`)

| Kernel | Config | Time | Throughput |
|---|---|---:|---|
| `matmul` (1T) | `1024x1024 x 1024x2048` | `198.44 ms` | `21.64 GFLOP/s` |
| `matmul_mt` (8T) | `1024x1024 x 1024x2048` | `44.58 ms` | `96.35 GFLOP/s` (`113.83` peak) |
| `matadd` (1T) | `2048x2048` (`50.33 MB` moved) | `3.85 ms` | `1.09 GFLOP/s` / `13.06 GB/s` |
| `matadd_mt` (8T) | `2048x2048` (`50.33 MB` moved) | `1.14 ms` | `3.67 GFLOP/s` / `44.06 GB/s` (`51.46` peak) |
| `embed_lookup` | `[151936, 1536]`, `10k` calls | `32.53 ms` | `3.25 us/call` / `2.83 GB/s` |
| `rmsnorm` (1T) | `[1, 1536]`, `100k` calls | `29.62 ms` | `20.76 GFLOP/s` / `51.86 GB/s` |
| `rmsnorm_mt` (8T) | `[1, 1536]`, `1k` calls | `71.03 ms` | `0.09 GFLOP/s` / `0.22 GB/s` |
| `rmsnorm` (1T) | `[1, 1M]` | `0.60 ms` | `6.95 GFLOP/s` / `17.37 GB/s` |
| `rmsnorm_mt` (8T) | `[1, 1M]` | `0.26 ms` | `15.94 GFLOP/s` / `39.84 GB/s` |
| `softmax` (1T) | `512`, `1k` calls | `1.56 ms` | `1.65 GFLOP/s` / `3.95 GB/s` |
| `softmax_mt` (8T) | `512`, `1k` calls | `212.48 ms` | `0.01 GFLOP/s` / `0.03 GB/s` |
| `softmax` (1T) | `151936`, `20` calls | `9.34 ms` | `1.63 GFLOP/s` / `3.91 GB/s` |
| `softmax_mt` (8T) | `151936`, `20` calls | `6.67 ms` | `2.28 GFLOP/s` / `5.47 GB/s` |
| `softmax` (1T) | `1M`, `5` calls | `16.24 ms` | `1.61 GFLOP/s` / `3.87 GB/s` |
| `softmax_mt` (8T) | `1M`, `5` calls | `5.49 ms` | `4.78 GFLOP/s` / `11.46 GB/s` |
| `swiglu` (1T) | `8960`, `10k` calls | `155.32 ms` | `2.31 GFLOP/s` / `6.92 GB/s` |
| `rope` (1T) | `12x128`, `10k` calls | `69.61 ms` | `0.66 GFLOP/s` / `1.77 GB/s` |
| `argmax` (1T) | `151936`, `1k` calls | `192.27 ms` | `0.79 GFLOP/s` / `3.16 GB/s` |

### 4. End-to-end `Qwen2.5-1.5B` decode: M1 Air (8 GB) vs Colab Free CPU

Identical source code, identical output tokens (`[12095, 13, 576, 6722, 315, 9625]`).

```text
M1 Air (8 GiB, thrashing SSD) | ##                                       0.25 tok/s  (4060.6 ms/tok)
Colab Xeon (2 vCPU, Run 1)    | ##############################           1.66 tok/s  ( 601.4 ms/tok)
Colab Xeon (2 vCPU, Run 2)    | ######################################## 2.18 tok/s  ( 459.7 ms/tok)
```

| Machine | CPU | RAM (Available) | Load | Prefill (5 tok) | Decode (5 tok) |
|---|---|---|---:|---:|---:|
| **Apple M1 Air** | 8 cores (4P + 4E) | 8 GiB (~2.0 GiB free) | `30.7 ms` | `19963.1 ms` (`0.25 tok/s`) | `20303.0 ms` (`4060.6 ms/tok`, `0.25 tok/s`) |
| **Colab Free CPU (Run 1)** | Xeon @ 2.20 GHz (1 core / 2 vCPU, 55 MiB L3) | 12 GiB (11 GiB free) | `60.6 ms` | `2392.9 ms` (`2.09 tok/s`) | `3007.2 ms` (`601.4 ms/tok`, `1.66 tok/s`) |
| **Colab Free CPU (Run 2)** | Xeon @ 2.20 GHz (1 core / 2 vCPU, 55 MiB L3) | 12 GiB (11 GiB free) | `83.3 ms` | `3078.2 ms` (`1.62 tok/s`) | `2298.6 ms` (`459.7 ms/tok`, `2.18 tok/s`) |

## Known Caveats

- **8 GB RAM page-cache thrashing:** On the 8 GiB M1 Air with ~2.5 GiB wired down and active desktop apps, macOS evicts the `2.9G` `mmap` region during each forward pass and re-reads from SSD at `~0.76 GB/s`, causing the `4.06 s/tok` latency despite `52.5 GB/s` in-RAM kernel bandwidth. On a machine with >= 4 GiB free RAM (or after INT8/INT4 quantization), decode bandwidth is no longer SSD-bound.
- **Scratch buffers:** `forward()` currently allocates its activation `std::vector<float>` buffers per call; hoisting them onto `Model` removes those allocations.
- **SafeTensors parser:** Assumes flat JSON entries (no nested `{}` in `__metadata__`), 1D/2D tensors, and `BF16`/`F32` dtypes.
- **Colab thread count:** `run.cpp` uses `ThreadPool(8)` even on the 2-vCPU Xeon instance.
- **Tokenizer:** Not yet implemented in C++; `run.cpp` currently uses hardcoded token IDs.

## Roadmap

- Hoist activation scratch buffers onto `Model` and add CLI flags for prompt IDs / thread count
- INT8 / INT4 weight quantization (fixes 8 GB RAM pressure and cuts bytes read per token by 2x-4x)
- N-gram (prompt-lookup) speculative decoding with KV cache rollback
- Precomputed RoPE `cos`/`sin` table
- Raw POSIX socket HTTP server with API key auth header
- CUDA backend (`engine/ops_cuda.hpp`)
