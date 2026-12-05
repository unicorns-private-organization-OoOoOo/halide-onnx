// Typed front end over the four abcurve models: fixed-size storage per model, and motor's encoding fed straight
// into choice_split. Copy this file into your project.
#pragma once

#include <halide_onnx/abcurve.hpp>

#include <array>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <tuple>

class AbcurveModels {
public:
    struct Motor {
        std::array<float, 70 * 9> coarse{};             // in  [1, 70, 9]
        std::array<float, 54> fine{};                   // in  [1, 54]
        std::array<float, 8> dynamics{};                // in  [1, 8]
        std::array<float, 96> encoded{};                // out [1, 96], choice_split's first input
        std::array<float, 16 * 21 * 2> coefficients{};  // out [1, 16, 21, 2]
    };
    struct Choice {
        std::array<float, 16 * 16> unary_geometry{};    // in  [1, 16, 16]
        std::array<float, 16 * 20> pairs{};             // in  [1, 16, 20]
        std::array<float, 1> previous_valid{};          // in  [1, 1]
        std::array<float, 16> logits{};                 // out [1, 16]
    };
    struct Hazard {
        std::array<float, 32> context{};                // in  [1, 32]
        std::array<float, 2> hazard{};                  // out [1, 2]
    };
    struct Brake {
        std::array<float, 32> context{};                // in  [1, 32]
        std::array<float, 16> duration{};               // out [1, 16]
        std::array<float, 16 * 5 * 2> coefficients{};   // out [1, 16, 5, 2]
        std::array<float, 16> frequency{};              // out [1, 16]
    };

    // Throws abcurve::Error when the backend cannot load (CUDA: no capable GPU), and std::runtime_error when the
    // DLL's models no longer match the sizes above, so a model update fails here instead of overrunning a buffer.
    explicit AbcurveModels(abcurve::Backend backend)
        : motor_(abcurve::Model::Motor, backend),
          choice_(abcurve::Model::ChoiceSplit, backend),
          hazard_(abcurve::Model::Hazard, backend),
          brake_(abcurve::Model::Brake, backend)
    {
        expect(motor_, {floats<decltype(Motor::coarse)>, floats<decltype(Motor::fine)>,
                        floats<decltype(Motor::dynamics)>},
               {floats<decltype(Motor::encoded)>, floats<decltype(Motor::coefficients)>});
        expect(choice_, {floats<decltype(Motor::encoded)>, floats<decltype(Choice::unary_geometry)>,
                         floats<decltype(Choice::pairs)>, floats<decltype(Choice::previous_valid)>},
               {floats<decltype(Choice::logits)>});
        expect(hazard_, {floats<decltype(Hazard::context)>}, {floats<decltype(Hazard::hazard)>});
        expect(brake_, {floats<decltype(Brake::context)>},
               {floats<decltype(Brake::duration)>, floats<decltype(Brake::coefficients)>,
                floats<decltype(Brake::frequency)>});
    }

    // motor, then choice_split on motor.encoded in place.
    void plan(Motor& motor, Choice& choice, abcurve::Timings* motor_timings = nullptr)
    {
        motor_.run({motor.coarse.data(), motor.fine.data(), motor.dynamics.data()},
                   {motor.encoded.data(), motor.coefficients.data()}, motor_timings);
        choice_.run({motor.encoded.data(), choice.unary_geometry.data(), choice.pairs.data(),
                     choice.previous_valid.data()},
                    {choice.logits.data()});
    }

    void hazard(Hazard& io) { hazard_.run({io.context.data()}, {io.hazard.data()}); }

    void brake(Brake& io)
    {
        brake_.run({io.context.data()}, {io.duration.data(), io.coefficients.data(), io.frequency.data()});
    }

private:
    template <class Array>
    static constexpr std::size_t floats = std::tuple_size_v<Array>;

    static void expect(const abcurve::Session& session, std::initializer_list<std::size_t> inputs,
                       std::initializer_list<std::size_t> outputs)
    {
        auto const check = [](const char* role, std::size_t count, std::initializer_list<std::size_t> sizes,
                              auto&& info) {
            if (count != sizes.size()) {
                throw std::runtime_error(std::string("abcurve model has ") + std::to_string(count) + " " + role
                                         + "s, expected " + std::to_string(sizes.size()));
            }
            std::size_t index = 0;
            for (std::size_t const size : sizes) {
                abcurve::TensorInfo const tensor = info(index++);
                if (tensor.element_count != size) {
                    throw std::runtime_error(std::string("abcurve ") + role + " '" + std::string(tensor.name)
                                             + "' holds " + std::to_string(tensor.element_count) + " floats, expected "
                                             + std::to_string(size));
                }
            }
        };
        check("input", session.input_count(), inputs, [&](std::size_t i) { return session.input(i); });
        check("output", session.output_count(), outputs, [&](std::size_t i) { return session.output(i); });
    }

    abcurve::Session motor_;
    abcurve::Session choice_;
    abcurve::Session hazard_;
    abcurve::Session brake_;
};
