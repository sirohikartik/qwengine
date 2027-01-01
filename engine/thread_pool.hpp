#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class ThreadPool {
public:
    explicit ThreadPool(size_t num_threads)
        : num_threads_(std::max<size_t>(1, num_threads)) {
        workers_.reserve(num_threads_ - 1);
        for (size_t tid = 1; tid < num_threads_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stop_ = true;
            ++generation_;
        }
        cv_work_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    size_t size() const { return num_threads_; }

    // Splits [0, n) into contiguous chunks and runs fn(i_start, i_end)
    // across worker threads + the calling (main) thread (tid = 0).
    template <typename Fn>
    void parallel_for(size_t n, Fn&& fn) {
        if (n == 0) return;
        const size_t active = std::min(num_threads_, n);
        if (active <= 1) {
            fn(0, n);
            return;
        }

        const size_t chunk = (n + active - 1) / active;

        {
            std::lock_guard<std::mutex> lock(mtx_);
            job_ = [&](size_t tid) {
                if (tid >= active) return;
                size_t i_start = tid * chunk;
                if (i_start >= n) return;
                size_t i_end = std::min(i_start + chunk, n);
                fn(i_start, i_end);
            };
            remaining_ = num_threads_ - 1;
            ++generation_;
        }
        cv_work_.notify_all();

        // Main thread acts as worker 0 (no wasted core).
        job_(0);

        std::unique_lock<std::mutex> lock(mtx_);
        cv_done_.wait(lock, [this]() { return remaining_ == 0; });
    }

private:
    void worker_loop(size_t tid) {
        uint64_t seen_gen = 0;
        for (;;) {
            std::function<void(size_t)> local_job;
            {
                std::unique_lock<std::mutex> lock(mtx_);
                cv_work_.wait(lock, [this, seen_gen]() {
                    return stop_ || generation_ != seen_gen;
                });
                if (stop_) return;
                seen_gen = generation_;
                local_job = job_;
            }

            local_job(tid);

            {
                std::lock_guard<std::mutex> lock(mtx_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    size_t num_threads_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::function<void(size_t)> job_;
    uint64_t generation_ = 0;
    size_t remaining_ = 0;
    bool stop_ = false;
};
