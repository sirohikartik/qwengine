#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "load.hpp"
#include "ops_cpu.hpp"
#include "tensor.hpp"
#include "thread_pool.hpp"


struct LayerWeights {
    const Tensor* input_norm = nullptr;
    const Tensor* q_w = nullptr;
    const Tensor* q_b = nullptr;
    const Tensor* k_w = nullptr;
    const Tensor* k_b = nullptr;
    const Tensor* v_w = nullptr;
    const Tensor* v_b = nullptr;
    const Tensor* o_w = nullptr;
    const Tensor* post_norm = nullptr;
    const Tensor* gate_w = nullptr;
    const Tensor* up_w = nullptr;
    const Tensor* down_w = nullptr;
};


struct Model {
        std::vector<size_t> history;
        SafeTensors weights;
        const Tensor* embed = nullptr;
        const Tensor* final_norm = nullptr;
        int hidden_size = 1536;
        int intermediate_size = 8960;
        int num_layers = 28;
        int num_q_heads = 12;
        int num_kv_heads = 2;
        int head_dim = 128;
        int kv_dim = 256;
        int vocab_size = 151936;
        float rms_norm_eps = 1e-6f;
        float rope_theta = 1000000.0f;
        int max_seq = 2048;
        std::array<LayerWeights, 28> layers{};


        std::vector<float> k_cache;
        std::vector<float> v_cache;

    
        Model(const char* filepath) : k_cache(static_cast<size_t>(num_layers) * max_seq * kv_dim),
                                      v_cache(static_cast<size_t>(num_layers) * max_seq * kv_dim)
        {
            if (!weights.load(filepath)) 
                    throw std::runtime_error("Failed to load safetensors");


            embed = &weights.get("model.embed_tokens.weight");
            final_norm = &weights.get("model.norm.weight");

            for(int l = 0;l<28;l++) {

                std::string p = "model.layers." + std::to_string(l)+".";
                LayerWeights& lw = layers[l];


                lw.input_norm = &weights.get(p+"input_layernorm.weight");
                lw.q_w        = &weights.get(p+"self_attn.q_proj.weight");
                lw.q_b        = &weights.get(p + "self_attn.q_proj.bias");
                lw.k_w        = &weights.get(p + "self_attn.k_proj.weight");
                lw.k_b        = &weights.get(p + "self_attn.k_proj.bias");
                lw.v_w        = &weights.get(p + "self_attn.v_proj.weight");
                lw.v_b        = &weights.get(p + "self_attn.v_proj.bias");
                lw.o_w        = &weights.get(p + "self_attn.o_proj.weight");
                lw.post_norm  = &weights.get(p + "post_attention_layernorm.weight");
                lw.gate_w     = &weights.get(p + "mlp.gate_proj.weight");
                lw.up_w       = &weights.get(p + "mlp.up_proj.weight");
                lw.down_w     = &weights.get(p + "mlp.down_proj.weight");
            }
        }
};

inline size_t forward(Model& m, ThreadPool& pool, size_t token_id, size_t pos) {
    if (pos >= static_cast<size_t>(m.max_seq)) {
        throw std::runtime_error("forward: pos exceeds max_seq");
    }

    // Scratch buffers (can move into Model later to avoid per-token allocs)
    std::vector<float> x_buf(m.hidden_size);
    std::vector<float> xb_buf(m.hidden_size);
    std::vector<float> xb2_buf(m.hidden_size);

    std::vector<float> q_buf(m.hidden_size);          // 12 * 128 = 1536
    std::vector<float> k_buf(m.kv_dim);               //  2 * 128 =  256
    std::vector<float> v_buf(m.kv_dim);               //  2 * 128 =  256
    std::vector<float> att_buf(m.max_seq);            // 2048

    std::vector<float> gate_buf(m.intermediate_size); // 8960
    std::vector<float> up_buf(m.intermediate_size);   // 8960

    std::vector<float> logits_buf(m.vocab_size);      // 151936

    // Tensor views wrapping those buffers
    Tensor x(x_buf.data(), 1, m.hidden_size);
    Tensor xb(xb_buf.data(), 1, m.hidden_size);
    Tensor xb2(xb2_buf.data(), 1, m.hidden_size);
    Tensor q(q_buf.data(), 1, m.hidden_size);
    Tensor k(k_buf.data(), 1, m.kv_dim);
    Tensor v(v_buf.data(), 1, m.kv_dim);
    Tensor gate(gate_buf.data(), 1, m.intermediate_size);
    Tensor up(up_buf.data(), 1, m.intermediate_size);
    Tensor logits(logits_buf.data(), 1, m.vocab_size);

    const float scale = 1.0f / std::sqrt(static_cast<float>(m.head_dim));
    const size_t group_size = static_cast<size_t>(m.num_q_heads / m.num_kv_heads); // 6

    // 0. Token embedding lookup
    embed_lookup(*m.embed, token_id, x);

    // 1. Transformer layers
    for (int l = 0; l < m.num_layers; l++) {
        const LayerWeights& lw = m.layers[l];

        // (a) Attention RMSNorm
        rmsnorm(x, *lw.input_norm, xb, m.rms_norm_eps);

        // (b) Q, K, V projections (all three have biases in Qwen2)
        matvec_bf16(xb, *lw.q_w, lw.q_b, q, pool);
        matvec_bf16(xb, *lw.k_w, lw.k_b, k, pool);
        matvec_bf16(xb, *lw.v_w, lw.v_b, v, pool);

        // (c) RoPE on Q and K only 
        rope(q, m.num_q_heads, m.head_dim, pos, m.rope_theta);
        rope(k, m.num_kv_heads, m.head_dim, pos, m.rope_theta);

        // (d) Write rotated K and raw V into KV cache at (layer l, position pos)
        const size_t layer_off = static_cast<size_t>(l) * m.max_seq * m.kv_dim;
        const size_t cache_off = layer_off + pos * m.kv_dim;
        std::memcpy(m.k_cache.data() + cache_off, k_buf.data(), static_cast<size_t>(m.kv_dim) * sizeof(float));
        std::memcpy(m.v_cache.data() + cache_off, v_buf.data(), static_cast<size_t>(m.kv_dim) * sizeof(float));

        // (e) GQA causal attention over t = 0 .. pos (writes result into xb)
        for (int h = 0; h < m.num_q_heads; h++) {
            const size_t kv_h = static_cast<size_t>(h) / group_size;
            const float* q_ptr = q_buf.data() + static_cast<size_t>(h) * m.head_dim;

            for (size_t t = 0; t <= pos; t++) {
                const float* k_ptr = m.k_cache.data() + layer_off + t * m.kv_dim + kv_h * m.head_dim;
                float score = 0.0f;
                for (int d = 0; d < m.head_dim; d++) {
                    score += q_ptr[d] * k_ptr[d];
                }
                att_buf[t] = score * scale;
            }

            softmax(att_buf.data(), pos + 1);

            float* out_ptr = xb_buf.data() + static_cast<size_t>(h) * m.head_dim;
            std::memset(out_ptr, 0, static_cast<size_t>(m.head_dim) * sizeof(float));
            for (size_t t = 0; t <= pos; t++) {
                const float* v_ptr = m.v_cache.data() + layer_off + t * m.kv_dim + kv_h * m.head_dim;
                const float a = att_buf[t];
                for (int d = 0; d < m.head_dim; d++) {
                    out_ptr[d] += a * v_ptr[d];
                }
            }
        }

        // (f) Output projection (no bias) + residual add
        matvec_bf16(xb, *lw.o_w, nullptr, xb2, pool);
        matadd(x, xb2, x);

        // (g) MLP RMSNorm
        rmsnorm(x, *lw.post_norm, xb, m.rms_norm_eps);

        // (h) SwiGLU MLP (no biases) + residual add
        matvec_bf16(xb, *lw.gate_w, nullptr, gate, pool);
        matvec_bf16(xb, *lw.up_w, nullptr, up, pool);
        swiglu(gate, up, gate);
        matvec_bf16(gate, *lw.down_w, nullptr, xb2, pool);
        matadd(x, xb2, x);
    }

    // 2. Final RMSNorm + tied LM head
    rmsnorm(x, *m.final_norm, x, m.rms_norm_eps);
    matvec_bf16(x, *m.embed, nullptr, logits, pool);

    // 3. Greedy next token
    return argmax(logits);
}

