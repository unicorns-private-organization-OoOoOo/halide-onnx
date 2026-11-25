#pragma once

extern "C" {
#include <libavutil/frame.h>
}

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <memory>
#include <mutex>
#include <queue>

namespace state_aware {

struct FrameDeleter {
    void operator()(AVFrame* frame) const noexcept { av_frame_free(&frame); }
};

using Frame = std::unique_ptr<AVFrame, FrameDeleter>;

struct EncodeSlot {
    Frame frame;
    bool end_of_stream = false;
};

class EncodeQueue {
public:
    explicit EncodeQueue(size_t capacity) : capacity_(capacity) {}

    bool push(EncodeSlot slot) {
        std::unique_lock lock(mutex_);
        not_full_.wait(lock, [&] { return queue_.size() < capacity_ || closed_; });
        if (error_) std::rethrow_exception(error_);
        if (closed_) return false;
        queue_.push(std::move(slot));
        lock.unlock();
        not_empty_.notify_one();
        return true;
    }

    bool pop(EncodeSlot& slot) {
        std::unique_lock lock(mutex_);
        not_empty_.wait(lock, [&] { return !queue_.empty() || closed_; });
        if (queue_.empty()) return false;
        slot = std::move(queue_.front());
        queue_.pop();
        lock.unlock();
        not_full_.notify_one();
        return true;
    }

    void close(std::exception_ptr error = {}) {
        std::lock_guard lock(mutex_);
        if (!error_) error_ = error;
        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    void rethrow_if_failed() {
        std::lock_guard lock(mutex_);
        if (error_) std::rethrow_exception(error_);
    }

private:
    std::mutex mutex_;
    std::condition_variable not_empty_, not_full_;
    std::queue<EncodeSlot> queue_;
    size_t capacity_;
    bool closed_ = false;
    std::exception_ptr error_;
};

}
