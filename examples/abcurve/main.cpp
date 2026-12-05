// abcurve_example [cpu|cuda]: lists every abcurve model's tensors, then runs the typed AbcurveModels front end and
// times it.
#include "abcurve_models.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string_view>
#include <vector>

namespace {

void describe(abcurve::Model id)
{
    auto const print = [](const char* role, const abcurve::TensorInfo& info) {
        std::printf("    %s %-15.*s [", role, static_cast<int>(info.name.size()), info.name.data());
        for (std::size_t d = 0; d < info.shape.size(); ++d) {
            std::printf(d == 0 ? "%d" : ", %d", info.shape[d]);
        }
        std::printf("]\n");
    };
    abcurve::Session const session(id, abcurve::Backend::Cpu);
    std::printf("  %s\n", abcurve::name(id).data());
    for (std::size_t i = 0; i < session.input_count(); ++i) {
        print("in ", session.input(i));
    }
    for (std::size_t i = 0; i < session.output_count(); ++i) {
        print("out", session.output(i));
    }
}

template <class Array>
void fill(Array& values, float phase)
{
    for (std::size_t k = 0; k < values.size(); ++k) {
        values[k] = 0.1f * std::sin(0.37f * static_cast<float>(k) + phase);
    }
}

// CUDA never falls back by itself; this does, to the CPU.
AbcurveModels open(bool want_cuda)
{
    if (want_cuda) {
        try {
            return AbcurveModels(abcurve::Backend::Cuda);
        } catch (const abcurve::Error& error) {
            std::fprintf(stderr, "CUDA unavailable, using the CPU: %s\n", error.what());
        }
    }
    return AbcurveModels(abcurve::Backend::Cpu);
}

}

int main(int argc, char** argv)
{
    if (abcurve_abi_version() != ABCURVE_ABI_VERSION) {
        std::fprintf(stderr, "abcurve.dll ABI %u does not match the header's %u\n", abcurve_abi_version(),
                     ABCURVE_ABI_VERSION);
        return 1;
    }
    bool const want_cuda = argc > 1 && std::string_view(argv[1]) == "cuda";
    try {
        std::printf("models:\n");
        for (abcurve::Model const id : {abcurve::Model::Hazard, abcurve::Model::Brake, abcurve::Model::ChoiceSplit,
                                        abcurve::Model::Motor}) {
            describe(id);
        }

        AbcurveModels models = open(want_cuda);
        AbcurveModels::Motor motor;
        AbcurveModels::Choice choice;
        AbcurveModels::Hazard hazard;
        AbcurveModels::Brake brake;
        // Your features go here, row-major in the shapes above.
        fill(motor.coarse, 0.0f);
        fill(motor.fine, 1.0f);
        fill(motor.dynamics, 2.0f);
        fill(choice.unary_geometry, 3.0f);
        fill(choice.pairs, 4.0f);
        choice.previous_valid[0] = 1.0f;
        fill(hazard.context, 5.0f);
        fill(brake.context, 6.0f);

        models.plan(motor, choice); // the first CUDA run also captures the CUDA graph
        models.hazard(hazard);
        models.brake(brake);

        constexpr int runs = 1000;
        std::vector<double> plan_us(runs);
        for (double& us : plan_us) {
            auto const start = std::chrono::steady_clock::now();
            models.plan(motor, choice);
            us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        }
        std::ranges::sort(plan_us);

        auto const best = std::ranges::max_element(choice.logits) - choice.logits.begin();
        std::printf("\nplan (motor + choice_split): p50 %.1f us, p95 %.1f us over %d runs\n", plan_us[runs / 2],
                    plan_us[runs * 95 / 100], runs);
        std::printf("  choice logits: best candidate %td (%.4f)\n", best, choice.logits[best]);
        std::printf("  motor coefficients[0..1]: %.5f %.5f\n", motor.coefficients[0], motor.coefficients[1]);
        std::printf("  hazard: %.5f %.5f\n", hazard.hazard[0], hazard.hazard[1]);
        std::printf("  brake duration[0]: %.5f, frequency[0]: %.5f\n", brake.duration[0], brake.frequency[0]);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "abcurve_example failed: %s\n", error.what());
        return 1;
    }
    return 0;
}
