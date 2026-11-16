#pragma once

extern "C" {
#include <libavcodec/packet.h>
}

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <queue>
#include <stdexcept>

namespace state_aware {

class DemuxQueue {
public:
    explicit DemuxQueue(std::size_t capacity) : capacity_(capacity) {}

    ~DemuxQueue()
    {
        while (!queue_.empty()) {
            AVPacket* packet = queue_.front();
            queue_.pop();
            av_packet_free(&packet);
        }
    }

    bool push(const AVPacket* packet)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [&] { return queue_.size() < capacity_ || closed_; });
        if (closed_)
            return false;
        AVPacket* owned = av_packet_clone(packet);
        if (!owned)
            throw std::runtime_error("packet clone failed");
        queue_.push(owned);
        lock.unlock();
        not_empty_.notify_one();
        return true;
    }

    AVPacket* pop()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] { return !queue_.empty() || closed_; });
        if (queue_.empty())
            return nullptr;
        AVPacket* packet = queue_.front();
        queue_.pop();
        lock.unlock();
        not_full_.notify_one();
        return packet;
    }

    void close()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    void store_error(std::exception_ptr error)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!error_)
            error_ = error;
    }

    void rethrow_if_failed()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_)
            std::rethrow_exception(error_);
    }

private:
    std::mutex mutex_;
    std::condition_variable not_empty_, not_full_;
    std::queue<AVPacket*> queue_;
    std::size_t capacity_;
    bool closed_ = false;
    std::exception_ptr error_;
};

}
