#pragma once

#include "rc_contract.h"
#include "halide_onnx/detail/sha256.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace state_aware::rc {

struct PlannedFrame {
    int64_t pts;
    FrameFlags flags;
    std::array<float, 2> controls;
};

struct Plan {
    Intent intent;
    int time_base_num = 0;
    int time_base_den = 0;
    int crop_x = 0;
    int crop_y = 0;
    int crop_width = 0;
    int crop_height = 0;
    int width = 0;
    int height = 0;
    int64_t emit_pts = 0;
    std::vector<PlannedFrame> frames;

    static Plan load(const std::filesystem::path& path, const std::filesystem::path& source) {
        std::ifstream input(path);
        std::string magic, hash;
        Plan plan;
        size_t count = 0;
        if (!(input >> magic >> hash >> plan.time_base_num >> plan.time_base_den >> plan.crop_x >> plan.crop_y >>
              plan.crop_width >> plan.crop_height >> plan.width >> plan.height >> plan.emit_pts >> count) ||
            magic != "SDRC1" || hash.size() != 64 || count == 0 || count > 1000000 ||
            plan.time_base_num <= 0 || plan.time_base_den <= 0 || plan.crop_x < 0 || plan.crop_y < 0 ||
            plan.crop_width < 2 || plan.crop_height < 2 || plan.width < 240 || plan.height < 136 ||
            plan.crop_x > 8192 || plan.crop_y > 8192 || plan.crop_width > 8192 || plan.crop_height > 8192 ||
            plan.width > 8192 || plan.height > 8192 ||
            ((plan.crop_x | plan.crop_y | plan.crop_width | plan.crop_height | plan.width | plan.height) & 1))
            throw std::invalid_argument("invalid RC plan header");
        const auto digest = halide_onnx::detail::sha256_file(source);
        constexpr char hex[] = "0123456789abcdef";
        for (size_t i = 0; i < digest.size(); ++i)
            if (hash[2 * i] != hex[digest[i] >> 4] || hash[2 * i + 1] != hex[digest[i] & 15])
                throw std::invalid_argument("RC source SHA-256 mismatch");
        int ptw = 0, shadow = 0, sky = 0;
        if (!(input >> plan.intent.amount >> plan.intent.chroma >> ptw >> plan.intent.ptw_strength >>
              plan.intent.ceiling >> shadow >> sky) || (ptw != 0 && ptw != 1) ||
            (shadow != 0 && shadow != 1) || (sky != 0 && sky != 1))
            throw std::invalid_argument("invalid RC intent");
        plan.intent.ptw = ptw != 0;
        plan.intent.shadow = shadow != 0;
        plan.intent.sky = sky != 0;
        plan.intent.validate();
        plan.frames.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            PlannedFrame frame{};
            int cut = 0, flash = 0;
            if (!(input >> frame.pts >> cut >> flash >> frame.controls[0] >> frame.controls[1]) ||
                (cut != 0 && cut != 1) || (flash != 0 && flash != 1) ||
                (i != 0 && frame.pts <= plan.frames.back().pts) || (i == 0 && cut != 1))
                throw std::invalid_argument("invalid RC frame/state timeline");
            frame.flags = {cut != 0, flash != 0};
            OperatingPoint::decode(frame.controls, plan.intent);
            plan.frames.push_back(frame);
        }
        std::string extra;
        if (input >> extra || !input.eof() || plan.emit_pts < plan.frames.front().pts ||
            plan.emit_pts > plan.frames.back().pts || plan.frames.back().pts == INT64_MAX ||
            std::none_of(plan.frames.begin(),plan.frames.end(),[&](const auto& frame) { return frame.pts == plan.emit_pts; }))
            throw std::invalid_argument("RC plan has trailing data or invalid output window");
        return plan;
    }
};

}
