#include "../state_aware/rc_contract.h"

#include <iostream>
#include <limits>
#include <string>

namespace rc = state_aware::rc;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class F>
void rejects(F&& operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid request accepted");
}

int main() {
    try {
        rc::Intent intent;
        const std::array<float, 2> full{1, 1};
        auto point = rc::OperatingPoint::decode(full, intent);
        require(point.endpoint == 1500 && std::abs(point.detail - 1.6f) < 1e-7f, "bounded outputs");
        intent.amount = 0;
        point = rc::OperatingPoint::decode(full, intent);
        require(point.endpoint == 203 && point.detail == 1, "zero expansion authority");
        const std::array<float, 2> invalid{std::numeric_limits<float>::quiet_NaN(), 0};
        rejects([&] { rc::OperatingPoint::decode(invalid, intent); });
        intent.ptw = false;
        require(intent.tensor()[2] == 0 && intent.tensor()[3] == 0.25f, "Off preserves selected strength");
        intent.ptw = true;
        intent.ptw_strength = 0;
        require(intent.tensor()[2] == 1 && intent.tensor()[3] == 0, "On/zero is not Off");
        for (float bad : {499.0f, 2001.0f, std::numeric_limits<float>::infinity()}) {
            intent.ceiling = bad;
            rejects([&] { intent.tensor(); });
        }
        rc::Histogram dark{}, bright{};
        dark[12] = 1;
        bright[51] = 1;
        const std::array<rc::Histogram, 9> sequence{dark,dark,bright,dark,dark,bright,bright,bright,bright};
        const auto flags = rc::timeline(sequence);
        require(flags[0].cut && flags[2].flash && !flags[2].cut && !flags[3].cut && flags[5].cut,
                "flash return and sustained cut differ");
        const std::array<rc::Histogram,6> long_flash{dark,bright,bright,bright,dark,dark};
        const auto three = rc::timeline(long_flash);
        require(three[1].flash && three[2].flash && three[3].flash && !three[4].cut,
                "three-frame return is held, including intermediate frames");
        std::array<rc::Histogram,11> gradual{};
        for (size_t i = 0; i < gradual.size(); ++i) {
            gradual[i][12] = 1.0f-float(i)/10;
            gradual[i][51] = float(i)/10;
        }
        const auto fade = rc::timeline(gradual);
        for (size_t i = 1; i < fade.size(); ++i)
            require(!fade[i].cut && !fade[i].flash,"gradual histogram change must not reset white");
        auto malformed = sequence;
        malformed[0][12] = 0.5f;
        rejects([&] { rc::timeline(malformed); });
        rc::SourceHistory continuous;
        std::array<float, 12> result{};
        for (int i = 0; i < 5; ++i)
            result = continuous.advance(i * 0.04, 0.04, 0.2 + i * 0.01, 0.001, 0, 0, {i == 0, false});
        auto checkpoint = continuous;
        result = continuous.advance(0.2, 0.04, 0.3, 0.002, 0, 0, {});
        require(result == checkpoint.advance(0.2, 0.04, 0.3, 0.002, 0, 0, {}), "checkpoint reconstruction");
        rc::SourceHistory variable;
        variable.advance(0,0.02,0.2,0.001,0,0,{true,false});
        variable.advance(0.02,0.06,0.6,0.01,0,0,{});
        const auto timed = variable.advance(0.08,0.04,0.4,0.005,0,0,{});
        require(std::abs(timed[4]-0.5f) < 1e-7f,"shot history weights actual source duration");
        rejects([&] { continuous.advance(0.2, 0.04, 0.3, 0.002, 0, 0, {}); });
        result = continuous.advance(0.24, 0.04, 0.8, 0.3, 2, 1.5, {true, true});
        require(result[10] == 0 && result[11] == 0 && result[9] == 0 && result[4] == 0.8f,
                "cut resets history and overrides flash");
        const auto integral = continuous.integral;
        continuous.advance(0.28, 0.04, 1, 1, 0, 0, {false, true});
        require(integral == continuous.integral, "flash must not contaminate held source history");
        require(continuous.previous[0] == 1 && continuous.previous[1] == 1,
                "previous-frame source moments remain actual decoded observations during flash");
        const auto recovery = continuous.advance(0.32,0.04,0.8,0.3,0,0,{});
        require(recovery[2] == 1 && recovery[3] == 1 && std::abs(recovery[4]-0.8f) < 1e-7f,
                "recovery observes the raw flash but retained shot mean excludes it");
        continuous.reset();
        result = continuous.advance(0, 0.04, 0, 0, 0, 0, {true, false});
        require(result[10] == 0 && result[0] == 0, "job reset does not reuse source history");
        std::vector<float> features(12 * 68 * 120, 0.5f);
        rc::validate_features(features, 1920, 1080);
        features[17] = std::numeric_limits<float>::quiet_NaN();
        rejects([&] { rc::validate_features(features, 1920, 1080); });
        rejects([&] { rc::validate_features(features, 32, 32); });
        std::cout << "RC intent, authority, timeline, source history and invalid-input checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
