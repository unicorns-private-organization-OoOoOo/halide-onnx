#include "../state_aware/encode_queue.h"
#include "test_support.h"

#include <chrono>
#include <future>
#include <string>

int main() {
    using namespace halide_onnx::tests;
    TestSuite suite;
    try {
        state_aware::EncodeQueue queue(1);
        state_aware::Frame frame(av_frame_alloc());
        require(bool(frame),"frame allocation");
        frame->pts = 7;
        require(queue.push({std::move(frame),false}),"open queue accepts frame ownership");
        std::promise<void> started;
        auto producer = std::async(std::launch::async,[&] {
            started.set_value();
            try {
                queue.push({{},true});
            } catch (const std::runtime_error& error) {
                return std::string(error.what());
            }
            return std::string("missing encoder error");
        });
        started.get_future().wait();
        queue.close(std::make_exception_ptr(std::runtime_error("encoder send failed")));
        require(producer.wait_for(std::chrono::seconds(1)) == std::future_status::ready,
                "encoder failure must unblock the producer of a full queue");
        require(producer.get() == "encoder send failed","producer receives original encoder failure");
        state_aware::EncodeSlot slot;
        require(queue.pop(slot) && slot.frame && slot.frame->pts == 7,"queued frame remains owned");
        require(!queue.pop(slot),"closed drained queue ends consumption");
        state_aware::EncodeQueue cancelled(1);
        cancelled.close();
        require(!cancelled.push({{},true}),"normal cancellation does not silently accept frames");
        suite.pass();
    } catch (const std::exception& error) {
        suite.fail("encoder failure propagation",error.what());
    }
    return suite.finish();
}
