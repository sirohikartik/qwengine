#include "load.hpp"
#include "ops_cpu.hpp"
#include <iostream>

int main() {
    SafeTensors st;
    if (!st.load("Qwen2.5-1.5B/model.safetensors")) {
        return 1;
    }

    std::cout << "Loaded " << st.tensors.size() << " tensors (data_base=" << st.data_base << ")\n";

    const char* samples[] = {
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.norm.weight",
    };

    for (const char* name : samples) {
        const Tensor& t = st.get(name);
        std::cout << "  " << name << " : [" << t.dim[0] << ", " << t.dim[1] << "]"
                  << "  first=" << bf16_to_fp32(t.bf16()[0]) << "\n";
    }
    return 0;
}
