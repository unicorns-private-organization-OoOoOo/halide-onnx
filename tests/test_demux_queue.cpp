#include "../state_aware/demux_queue.h"
#include "test_support.h"

#include <chrono>
#include <future>
#include <memory>

namespace {
struct PacketDeleter {
    void operator()(AVPacket* packet) const noexcept { av_packet_free(&packet); }
};
using Packet = std::unique_ptr<AVPacket, PacketDeleter>;
}

int main()
{
    using namespace halide_onnx::tests;
    TestSuite suite;
    try {
        Packet packet(av_packet_alloc());
        require(bool(packet), "packet allocation");
        packet->pts = 42;
        state_aware::DemuxQueue queue(1);
        require(queue.push(packet.get()), "open queue accepts the first frame packet");
        auto producer = std::async(std::launch::async, [&] {
            std::size_t reads = 0;
            for (;;) {
                ++reads;
                if (!queue.push(packet.get()))
                    return reads;
            }
        });
        queue.close();
        require(producer.wait_for(std::chrono::seconds(1)) == std::future_status::ready,
                "closing a full queue must release the producer");
        require(producer.get() == 1, "producer must stop instead of scanning the input tail");
        packet->pts = 99;
        Packet queued(queue.pop());
        require(queued && queued->pts == 42, "accepted packets remain independently owned and ordered");
        require(queue.pop() == nullptr, "closed and drained queue reports EOF");
        require(!queue.push(packet.get()), "closed queue reports cancellation rather than discarding silently");
        suite.pass();
    } catch (const std::exception& error) {
        suite.fail("bounded demux shutdown", error.what());
    }
    return suite.finish();
}
