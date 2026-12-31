#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace p2c::core {

// Phase E19-C: Lightweight, zero-allocation, deadlock-free persistent thread pool.
// Main thread executes tid=0; workers execute tid=1..n_threads-1.
class LocalTrainerPool {
public:
    explicit LocalTrainerPool(int n_threads)
        : n_threads_(std::max(1, n_threads)) {
        if (n_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(n_threads_ - 1));
            try {
                for (int tid = 1; tid < n_threads_; ++tid) {
                    workers_.emplace_back([this, tid]() { worker_loop(tid); });
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stop_ = true;
                }
                cv_start_.notify_all();
                for (auto& th : workers_) {
                    if (th.joinable()) th.join();
                }
                throw;
            }
        }
    }

    ~LocalTrainerPool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_start_.notify_all();
            for (auto& th : workers_) {
                if (th.joinable()) th.join();
            }
        }
    }

    LocalTrainerPool(const LocalTrainerPool&) = delete;
    LocalTrainerPool& operator=(const LocalTrainerPool&) = delete;

    int num_threads() const noexcept { return n_threads_; }

    template <typename Fn>
    void run(Fn&& fn) {
        if (n_threads_ <= 1) {
            fn(0);
            return;
        }
        using FnT = std::remove_reference_t<Fn>;
        auto trampoline = [](void* ctx, int tid) {
            (*static_cast<FnT*>(ctx))(tid);
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_   = trampoline;
            task_ctx_  = const_cast<void*>(static_cast<const void*>(&fn));
            active_    = n_threads_ - 1;
            first_exc_ = nullptr;
            ++epoch_;
        }
        cv_start_.notify_all();
        try {
            fn(0);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            if (!first_exc_) first_exc_ = std::current_exception();
        }
        std::exception_ptr exc = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [this]() { return active_ == 0; });
            task_fn_   = nullptr;
            task_ctx_  = nullptr;
            exc        = first_exc_;
            first_exc_ = nullptr;
        }
        if (exc) {
            std::rethrow_exception(exc);
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_epoch = 0;
        for (;;) {
            void (*fn)(void*, int) = nullptr;
            void* ctx = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_epoch]() {
                    return stop_ || epoch_ != seen_epoch;
                });
                if (stop_ && epoch_ == seen_epoch) return;
                seen_epoch = epoch_;
                fn  = task_fn_;
                ctx = task_ctx_;
            }
            try {
                fn(ctx, tid);
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!first_exc_) first_exc_ = std::current_exception();
            }
            bool done = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                done = (--active_ == 0);
            }
            if (done) {
                cv_done_.notify_one();
            }
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    int active_ = 0;
    bool stop_ = false;
    void (*task_fn_)(void*, int) = nullptr;
    void* task_ctx_ = nullptr;
    std::exception_ptr first_exc_ = nullptr;
};

} // namespace p2c::core

namespace p2c::train::detail {
using ::p2c::core::LocalTrainerPool;
} // namespace p2c::train::detail
