#include "model.hpp"
#include "thread_pool.hpp"
#include <chrono>
#include <iostream>
#include <vector>

int main() {
    using Clock = std::chrono::steady_clock;

    std::cout << "Loading Qwen2.5-1.5B...\n";
    auto t_load_start = Clock::now();
    Model m("Qwen2.5-1.5B/model.safetensors");
    ThreadPool pool(8);
    auto t_load_end = Clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();
    std::cout << "Loaded " << m.weights.tensors.size() << " tensors in " << load_ms << " ms\n";

    // Prompt: "The capital of France is"
    std::vector<size_t> prompt = {785, 6722, 315, 9625, 374};
    const size_t max_new_tokens = 6;

    std::vector<size_t> generated;
    generated.reserve(max_new_tokens);

    // Prefill prompt (feeds tokens one by one through forward() to fill KV cache)
    size_t pos = 0;
    size_t next_tok = 0;
    auto t_prefill_start = Clock::now();
    for (size_t i = 0; i < prompt.size(); i++) {
        auto ts = Clock::now();
        next_tok = forward(m, pool, prompt[i], pos);
        auto te = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(te - ts).count();
        std::cout << "[prefill pos=" << pos << "] tok=" << prompt[i]
                  << " -> next=" << next_tok << " (" << ms << " ms)" << std::endl;
        m.history.push_back(prompt[i]);
        pos++;
    }
    auto t_prefill_end = Clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    // Decode autoregressively
    generated.push_back(next_tok);
    m.history.push_back(next_tok);

    auto t_decode_start = Clock::now();
    for (size_t step = 1; step < max_new_tokens; step++) {
        auto ts = Clock::now();
        next_tok = forward(m, pool, next_tok, pos);
        auto te = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(te - ts).count();
        std::cout << "[decode  pos=" << pos << "] -> tok=" << next_tok
                  << " (" << ms << " ms)" << std::endl;
        generated.push_back(next_tok);
        m.history.push_back(next_tok);
        pos++;
        if (next_tok == 151643 || next_tok == 151645) break; // EOS tokens
    }
    auto t_decode_end = Clock::now();
    double decode_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();
    size_t decode_steps = (generated.size() > 1) ? (generated.size() - 1) : 0;

    std::cout << "\nPrompt IDs:    ";
    for (size_t id : prompt) std::cout << id << " ";
    std::cout << "\nGenerated IDs: ";
    for (size_t id : generated) std::cout << id << " ";
    std::cout << "\n\n";

    std::cout << "Prefill: " << prompt.size() << " tokens in " << prefill_ms << " ms ("
              << (prompt.size() / (prefill_ms / 1e3)) << " tok/s)\n";
    if (decode_steps > 0) {
        double ms_per_tok = decode_ms / static_cast<double>(decode_steps);
        std::cout << "Decode:  " << decode_steps << " tokens in " << decode_ms << " ms ("
                  << ms_per_tok << " ms/tok | " << (1000.0 / ms_per_tok) << " tok/s)\n";
    }
    return 0;
}
