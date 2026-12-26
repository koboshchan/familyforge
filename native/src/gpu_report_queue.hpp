#pragma once

#include <array>
#include <condition_variable>
#include <exception>
#include <future>
#include <mutex>
#include <utility>

namespace ff::detail {

// One GPU producer. Each slot owns a whole batch until its report finishes.
// Reuse whichever slot finishes first, even if an earlier upload is retrying.
class GpuReportQueue {
public:
    static constexpr size_t capacity = 3;

    void wait_for_slot() {
        std::unique_lock<std::mutex> lock(mu_);
        ready_.wait(lock, [&] {
            for (auto& slot : slots_) {
                if (!slot.task.valid() || slot.finished) {
                    next_ = &slot;
                    return true;
                }
            }
            return false;
        });
        lock.unlock();
        if (next_->task.valid()) next_->task.get();
    }

    template<class F>
    void submit(F&& fn) {
        if (!next_) wait_for_slot();
        auto* slot = std::exchange(next_, nullptr);
        slot->finished = false;
        slot->task = std::async(std::launch::async, [this, slot, work = std::forward<F>(fn)]() mutable {
            try {
                work();
            } catch (...) {
                finish(slot);
                throw;
            }
            finish(slot);
        });
    }

    void drain() {
        next_ = nullptr;
        std::exception_ptr error;
        for (auto& slot : slots_) {
            if (!slot.task.valid()) continue;
            try { slot.task.get(); }
            catch (...) { if (!error) error = std::current_exception(); }
        }
        if (error) std::rethrow_exception(error);
    }

    ~GpuReportQueue() {
        for (auto& slot : slots_) if (slot.task.valid()) slot.task.wait();
    }

private:
    struct Slot {
        std::future<void> task;
        bool finished = false;
    };

    void finish(Slot* slot) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            slot->finished = true;
        }
        ready_.notify_one();
    }

    std::mutex mu_;
    std::condition_variable ready_;
    std::array<Slot, capacity> slots_;
    Slot* next_ = nullptr;
};

} // namespace ff::detail
