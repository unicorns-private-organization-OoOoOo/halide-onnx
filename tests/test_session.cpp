#include "halide_onnx/detail/hxm.h"
#include "halide_onnx/detail/sha256.h"
#include "halide_onnx/session.h"
#include "halide_onnx/yunet.h"
#include "reference_data.h"
#include "test_support.h"
#include "branching_cpu.model.h"
#include "branching_cuda.model.h"
#include "scalar_add_cpu.model.h"
#include "scalar_add_cuda.model.h"
#include "yunet_cpu.model.h"
#include "yunet_cuda.model.h"
#include "zero_weights_cpu.model.h"
#include "zero_weights_cuda.model.h"

extern "C" {
#include <libavutil/frame.h>
}

#include <HalideRuntime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using halide_onnx::Backend;
using halide_onnx::CompiledModel;
using halide_onnx::OwnedTensor;
using halide_onnx::Session;
using halide_onnx::TensorSpec;
using halide_onnx::TensorView;
using halide_onnx::tests::require;
namespace fs = std::filesystem;
namespace ref = halide_onnx::tests::reference;
using Sha256 = std::array<std::uint8_t, 32>;

struct Tolerance {
    double rtol;
    double atol;
};

constexpr Tolerance yunet_tolerance{1e-3, 1e-4};
constexpr Tolerance small_tolerance{1e-4, 1e-5};

struct Fixture {
    const ref::Case* source;
    std::vector<std::vector<float>> inputs;
    std::vector<std::vector<float>> outputs;
};

using Saved = std::vector<std::vector<float>>;

std::string text(std::string_view value) {
    return std::string(value);
}

std::size_t element_count(std::span<const std::int32_t> shape) {
    std::size_t count = 1;
    for (const auto extent : shape) count *= static_cast<std::size_t>(extent);
    return count;
}

bool same_shape(std::span<const std::int32_t> a, std::span<const std::int32_t> b) {
    return std::ranges::equal(a, b);
}

std::vector<float> load_tensor(const fs::path& root, const ref::Case& source, const ref::TensorFile& file) {
    const fs::path path = root / text(source.directory) / text(file.filename);
    require(halide_onnx::detail::sha256_file(path) == file.sha256, "fixture SHA-256 mismatch: " + path.string());
    return halide_onnx::tests::read_raw_f32(path, element_count(file.shape));
}

Fixture load_fixture(const fs::path& root, const ref::Case& source) {
    Fixture fixture{&source, {}, {}};
    for (const auto& file : source.inputs) fixture.inputs.push_back(load_tensor(root, source, file));
    for (const auto& file : source.outputs) fixture.outputs.push_back(load_tensor(root, source, file));
    return fixture;
}

const TensorSpec& find_spec(std::span<const TensorSpec> specs, std::string_view name) {
    const auto found = std::ranges::find(specs, name, &TensorSpec::name);
    require(found != specs.end(), "descriptor lacks tensor " + text(name));
    return *found;
}

std::vector<TensorView> views(const CompiledModel& model, const Fixture& fixture, bool reversed) {
    const auto& files = fixture.source->inputs;
    require(files.size() == model.inputs.size(), "input count matches reference");
    std::vector<TensorView> result;
    for (std::size_t i = 0; i < files.size(); ++i) {
        const auto& spec = find_spec(model.inputs, files[i].name);
        require(same_shape(spec.shape, files[i].shape), "input shape matches reference: " + text(files[i].name));
        result.push_back({spec, fixture.inputs[i]});
    }
    if (reversed) std::ranges::reverse(result);
    return result;
}

std::vector<OwnedTensor> run(Session& session, const CompiledModel& model, const Fixture& fixture,
                             bool reversed = false) {
    const auto inputs = views(model, fixture, reversed);
    return session.run(inputs);
}

void compare(const std::vector<OwnedTensor>& outputs, const Fixture& fixture, Tolerance tolerance,
             std::string_view what) {
    const auto& files = fixture.source->outputs;
    const std::string context = text(fixture.source->name) + " " + text(what);
    require(outputs.size() == files.size(), context + ": output count");
    for (std::size_t i = 0; i < files.size(); ++i) {
        const auto& output = outputs[i];
        const std::string label = context + " output " + text(files[i].name);
        require(output.spec.name == files[i].name, label + ": name");
        require(same_shape(output.spec.shape, files[i].shape), label + ": shape");
        require(output.element_count == fixture.outputs[i].size(), label + ": element count");
        for (std::size_t j = 0; j < output.element_count; ++j) {
            const double actual = output.storage[j];
            const double expected = fixture.outputs[i][j];
            require(std::isfinite(actual) &&
                        std::abs(actual - expected) <= tolerance.atol + tolerance.rtol * std::abs(expected),
                    label + ": element " + std::to_string(j) + " actual " + std::to_string(actual) +
                        " expected " + std::to_string(expected));
        }
    }
}

Saved snapshot(const std::vector<OwnedTensor>& outputs) {
    Saved copies;
    for (const auto& output : outputs)
        copies.emplace_back(output.storage.get(), output.storage.get() + output.element_count);
    return copies;
}

bool exact(const std::vector<OwnedTensor>& outputs, const Saved& saved) {
    if (outputs.size() != saved.size()) return false;
    for (std::size_t i = 0; i < outputs.size(); ++i)
        if (outputs[i].element_count != saved[i].size() ||
            std::memcmp(outputs[i].storage.get(), saved[i].data(), saved[i].size() * sizeof(float)) != 0)
            return false;
    return true;
}

template <class F>
void require_throws(F&& action, std::string_view what) {
    bool threw = false;
    try {
        action();
    } catch (const std::exception& error) {
        threw = true;
        std::fprintf(stderr, "expected error (%.*s): %s\n", static_cast<int>(what.size()), what.data(), error.what());
    }
    require(threw, "expected failure: " + text(what));
}

void check_descriptor(const CompiledModel& model, Backend backend, const Sha256& model_sha,
                      std::span<const Fixture> fixtures) {
    const std::string label = text(model.name);
    require(model.backend == backend, label + ": backend");
    require(backend == Backend::Cpu ? model.cuda_capability == 0 : model.cuda_capability > 0,
            label + ": CUDA capability");
    require(model.model_sha256 == model_sha, label + ": model SHA-256");
    std::size_t weight_end = 0;
    for (const auto& weight : model.weights) {
        require(weight.element_count == element_count(weight.shape), label + ": weight element count");
        require(weight.offset_bytes % sizeof(float) == 0 && weight.offset_bytes >= weight_end,
                label + ": weight offsets ordered");
        weight_end = weight.offset_bytes + weight.element_count * sizeof(float);
    }
    require(weight_end <= model.weight_bytes, label + ": weights fit blob");
    for (const auto& fixture : fixtures) {
        const auto& source = *fixture.source;
        require(source.inputs.size() == model.inputs.size(), label + ": input count");
        for (const auto& file : source.inputs)
            require(same_shape(find_spec(model.inputs, file.name).shape, file.shape), label + ": input shape");
        require(source.outputs.size() == model.outputs.size(), label + ": output count");
        for (std::size_t i = 0; i < source.outputs.size(); ++i)
            require(model.outputs[i].name == source.outputs[i].name &&
                        same_shape(model.outputs[i].shape, source.outputs[i].shape),
                    label + ": output order/shape " + text(source.outputs[i].name));
    }
}

void check_invalid_inputs(Session& session, const CompiledModel& model, const Fixture& fixture) {
    const auto base = views(model, fixture, false);

    auto renamed = base;
    renamed[0].spec.name = "not_an_input";
    require_throws([&] { session.run(renamed); }, "unknown input name");

    auto shortened = base;
    shortened[0].values = shortened[0].values.first(shortened[0].values.size() - 1);
    require_throws([&] { session.run(shortened); }, "short input");

    std::vector<std::int32_t> permuted(base[0].spec.shape.begin(), base[0].spec.shape.end());
    std::ranges::reverse(permuted);
    require(!same_shape(permuted, base[0].spec.shape), "permuted shape differs");
    auto reshaped = base;
    reshaped[0].spec.shape = permuted;
    require_throws([&] { session.run(reshaped); }, "wrong input shape");

    auto duplicated = base;
    if (duplicated.size() > 1)
        duplicated[1] = base[0];
    else
        duplicated.push_back(base[0]);
    require_throws([&] { session.run(duplicated); }, "duplicate input name");

    require_throws([&] { session.run(std::span(base).first(base.size() - 1)); }, "missing input");
    require_throws([&] { session.run({}); }, "no inputs");
}

struct WrongKeys final : halide_onnx::ModelKeys {
    halide_onnx::MasterKey master(std::uint32_t) const override { return halide_onnx::MasterKey{}; }
};

void check_blobs(const CompiledModel& model, const CompiledModel& other, const fs::path& weights_dir,
                 bool require_distinct) {
    const fs::path good = weights_dir / text(model.weights_filename);
    auto bytes = halide_onnx::tests::read_binary(good);
    const bool sealed = halide_onnx::detail::is_hxm(bytes);
    if (sealed) {
        require(bytes.size() == halide_onnx::detail::hxm_header_bytes + model.weight_bytes + halide_onnx::detail::hxm_tag_bytes,
                "sealed blob size");
        require(halide_onnx::detail::sha256(bytes) != model.weights_sha256, "sealed blob is not the plaintext");
    } else {
        require(halide_onnx::detail::sha256_file(good) == model.weights_sha256, "staged blob matches descriptor SHA-256");
        require(bytes.size() == model.weight_bytes, "staged blob size");
    }
    halide_onnx::tests::TempDirectory temp("session_blobs");
    require_throws([&] { Session session(model, temp.file("missing.weights.bin")); }, "missing blob");
    const auto truncated = temp.file("truncated.weights.bin");
    halide_onnx::tests::write_binary(truncated, std::span(bytes).first(bytes.size() - sizeof(float)));
    require_throws([&] { Session session(model, truncated); }, "truncated blob");
    if (sealed) {
        require_throws([&] { Session session(model, good, WrongKeys{}); }, "wrong master key");
        auto header = bytes;
        header[20] ^= std::byte{0x01};
        const auto relabelled = temp.file("relabelled.hxm");
        halide_onnx::tests::write_binary(relabelled, header);
        require_throws([&] { Session session(model, relabelled); }, "altered model fingerprint");
        auto tag = bytes;
        tag.back() ^= std::byte{0x01};
        const auto retagged = temp.file("retagged.hxm");
        halide_onnx::tests::write_binary(retagged, tag);
        require_throws([&] { Session session(model, retagged); }, "altered tag");
    }
    bytes[bytes.size() / 2] ^= std::byte{0x01};
    const auto altered = temp.file("altered.weights.bin");
    halide_onnx::tests::write_binary(altered, bytes);
    require_throws([&] { Session session(model, altered); }, "altered blob");
    const fs::path wrong = weights_dir / text(other.weights_filename);
    if (require_distinct || other.weights_sha256 != model.weights_sha256) {
        require(other.weights_sha256 != model.weights_sha256, "backend blobs are distinguishable");
        require_throws([&] { Session session(model, wrong); }, "wrong-backend blob");
    } else {
        std::printf("%.*s: other backend serializes identical weight bytes\n", static_cast<int>(model.name.size()),
                    model.name.data());
    }
}

void check_ownership(const CompiledModel& model, const fs::path& weights, const Fixture& a, const Fixture& b,
                     Tolerance tolerance, bool reversed) {
    std::vector<OwnedTensor> first_a;
    Saved saved_a;
    {
        Session session(model, weights);
        first_a = run(session, model, a, reversed);
        compare(first_a, a, tolerance, "first A");
        saved_a = snapshot(first_a);
        const auto result_b = run(session, model, b, reversed);
        compare(result_b, b, tolerance, "B");
        require(exact(first_a, saved_a), "saved A unchanged after B");
        const auto second_a = run(session, model, a, reversed);
        compare(second_a, a, tolerance, "second A");
        for (std::size_t i = 0; i < first_a.size(); ++i)
            require(second_a[i].storage.get() != first_a[i].storage.get() &&
                        result_b[i].storage.get() != first_a[i].storage.get(),
                    "fresh result storage");
        check_invalid_inputs(session, model, a);
        compare(run(session, model, a, reversed), a, tolerance, "after invalid inputs");
        session.close();
        session.close();
        require(exact(first_a, saved_a), "saved A unchanged after close");
        require_throws([&] { run(session, model, a, reversed); }, "run after close");
    }
    require(exact(first_a, saved_a), "saved A unchanged after destruction");
    compare(first_a, a, tolerance, "saved A after destruction");
    std::printf("%.*s: frozen A->B->A, ownership, invalid inputs and close passed\n",
                static_cast<int>(model.name.size()), model.name.data());
}

enum class ProbeMode { Observe, WrongType };

struct ProbeState {
    const CompiledModel* real = nullptr;
    ProbeMode mode = ProbeMode::Observe;
    int calls = 0;
    std::vector<std::uint64_t> devices;
    std::vector<bool> device_dirty;
};

ProbeState probe;

int probe_invoke(halide_buffer_t* const* inputs, halide_buffer_t* const* weights,
                 halide_buffer_t* const* outputs) {
    const std::size_t count = probe.real->outputs.size();
    ++probe.calls;
    if (probe.mode == ProbeMode::WrongType) {
        halide_buffer_t copy = *outputs[0];
        copy.type.code = halide_type_int;
        std::vector<halide_buffer_t*> substituted(outputs, outputs + count);
        substituted[0] = &copy;
        return probe.real->invoke(inputs, weights, substituted.data());
    }
    const int status = probe.real->invoke(inputs, weights, outputs);
    probe.devices.assign(count, 0);
    probe.device_dirty.assign(count, false);
    for (std::size_t i = 0; i < count; ++i) {
        probe.devices[i] = outputs[i]->device;
        probe.device_dirty[i] = outputs[i]->device_dirty();
    }
    return status;
}

void check_cuda_device(const CompiledModel& real, const fs::path& weights, const Fixture& a, const Fixture& b,
                       Tolerance tolerance, bool reversed) {
    CompiledModel wrapped = real;
    wrapped.invoke = &probe_invoke;
    probe = ProbeState{&real, ProbeMode::Observe, 0, {}, {}};

    Session peer(real, weights);
    compare(run(peer, real, a, reversed), a, tolerance, "CUDA peer A");

    Session failing(wrapped, weights);
    compare(run(failing, wrapped, a, reversed), a, tolerance, "observed A");
    require(probe.calls == 1, "observer delegated to generated kernel");
    const auto first_devices = probe.devices;
    for (std::size_t i = 0; i < first_devices.size(); ++i)
        require(first_devices[i] != 0 && probe.device_dirty[i], "output device handle and dirty before copy");
    compare(run(failing, wrapped, b, reversed), b, tolerance, "observed B");
    require(probe.devices == first_devices, "device allocations reused across runs");
    for (const bool dirty : probe.device_dirty) require(dirty, "dirty before copy on reuse");
    compare(run(failing, wrapped, a, reversed), a, tolerance, "observed repeated A");
    require(probe.devices == first_devices, "device allocations reused across repeated A");

    probe.mode = ProbeMode::WrongType;
    const int calls_before = probe.calls;
    require_throws([&] { run(failing, wrapped, a, reversed); }, "real Halide type error returns");
    require(probe.calls == calls_before + 1, "wrong-type call reached real kernel");
    probe.mode = ProbeMode::Observe;
    require_throws([&] { run(failing, wrapped, a, reversed); }, "failed session closed");
    require(probe.calls == calls_before + 1, "closed session did not invoke kernel");
    failing.close();

    compare(run(peer, real, a, reversed), a, tolerance, "peer A after failure");
    compare(run(peer, real, b, reversed), b, tolerance, "peer B after failure");
    peer.close();

    Session fresh(real, weights);
    compare(run(fresh, real, b, reversed), b, tolerance, "new CUDA session after final close");
    fresh.close();
    std::printf("%.*s: device-dirty observation, reuse, real error return and peer survival passed\n",
                static_cast<int>(real.name.size()), real.name.data());
}

void check_branching_weights(const CompiledModel& model) {
    require(!model.weights.empty(), "branching has runtime weights");
    std::size_t total = 0;
    for (const auto& weight : model.weights) {
        require(weight.initializer == "W", "only live initializer W is exported");
        require(weight.element_count == 24, "W representation holds all 24 values");
        total += weight.element_count;
    }
    require(total * sizeof(float) == model.weight_bytes, "blob holds only W representations");
}

void check_zero_weights(const CompiledModel& model, const Fixture& fixture) {
    require(model.weights.empty() && model.weight_bytes == 0, "zero_weights has no runtime weights");
    require(model.inputs.size() == 2, "unused public input preserved");
    halide_onnx::tests::TempDirectory temp("session_zero_weights");
    const auto absent = temp.file("absent.weights.bin");
    require(!fs::exists(absent), "weights path absent");
    Session session(model, absent);
    compare(run(session, model, fixture, true), fixture, small_tolerance, "zero weights");
    const auto inputs = views(model, fixture, false);
    const auto& unused_name = fixture.source->inputs[1].name;
    std::vector<TensorView> without_unused;
    for (const auto& view : inputs)
        if (view.spec.name != unused_name) without_unused.push_back(view);
    require(without_unused.size() == 1, "unused input located");
    require_throws([&] { session.run(without_unused); }, "unused public input still required");
    std::vector<float> other(fixture.inputs[1].size());
    for (std::size_t i = 0; i < other.size(); ++i) other[i] = -7.5f - static_cast<float>(i);
    auto changed = inputs;
    for (auto& view : changed)
        if (view.spec.name == unused_name) view.values = other;
    compare(session.run(changed), fixture, small_tolerance, "unused input value ignored");
    session.close();
    std::printf("%.*s: no blob, unused public input and frozen outputs passed\n",
                static_cast<int>(model.name.size()), model.name.data());
}

void check_scalar_add(const CompiledModel& model, const fs::path& weights_dir, const Fixture& fixture) {
    Session session(model, weights_dir / text(model.weights_filename));
    compare(run(session, model, fixture), fixture, small_tolerance, "scalar add");
    compare(run(session, model, fixture), fixture, small_tolerance, "scalar add repeated");
    session.close();
    std::printf("%.*s: rank-0 initializer frozen outputs passed\n", static_cast<int>(model.name.size()),
                model.name.data());
}

struct Options {
    std::string_view model;
    std::string_view backend;
    fs::path fixtures;
    fs::path weights_dir;
};

Options parse(int argc, char** argv) {
    constexpr std::string_view usage =
        "usage: halide_onnx_test_session --model yunet|branching --backend cpu|cuda --fixtures ABS --weights-dir ABS";
    Options options;
    require(argc == 9, usage);
    for (int i = 1; i < argc; i += 2) {
        const std::string_view key = argv[i];
        const std::string_view value = argv[i + 1];
        if (key == "--model") options.model = value;
        else if (key == "--backend") options.backend = value;
        else if (key == "--fixtures") options.fixtures = value;
        else if (key == "--weights-dir") options.weights_dir = value;
        else require(false, usage);
    }
    require(options.model == "yunet" || options.model == "branching", usage);
    require(options.backend == "cpu" || options.backend == "cuda", usage);
    require(options.fixtures.is_absolute() && options.weights_dir.is_absolute(), "paths must be absolute");
    return options;
}

void check_detector(const CompiledModel& model, const fs::path& weights) {
    using halide_onnx::YunetDetector;
    const halide_onnx::BgrImage image = halide_onnx::read_image(fs::path(HALIDE_ONNX_SAMPLE_0006));
    YunetDetector detector(model, weights);
    const auto detections = detector.detect(image.view());
    require(detections.size() == ref::native_bgr_detections.size(), "detector found the wrong number of faces");
    for (std::size_t i = 0; i < detections.size(); ++i) {
        for (std::size_t k = 0; k < 4; ++k) {
            require(std::abs(detections[i].xyxy[k] - ref::native_bgr_detections[i].xyxy[k]) < 1e-2,
                    "detector box differs from the ORT reference");
        }
        require(std::abs(detections[i].score - ref::native_bgr_detections[i].score) < 1e-4,
                "detector score differs from the ORT reference");
    }

    AVFrame* raw = av_frame_alloc();
    require(raw != nullptr, "av_frame_alloc failed");
    std::unique_ptr<AVFrame, void (*)(AVFrame*)> frame(raw, [](AVFrame* f) { av_frame_free(&f); });
    frame->format = AV_PIX_FMT_BGR24;
    frame->width = image.width();
    frame->height = image.height();
    require(av_frame_get_buffer(frame.get(), 0) >= 0, "av_frame_get_buffer failed");
    for (int y = 0; y < image.height(); ++y) {
        const auto row = image.row(y);
        std::memcpy(frame->data[0] + static_cast<std::ptrdiff_t>(y) * frame->linesize[0], row.data(), row.size());
    }
    const auto annotated = detector.annotate(*frame);
    require(annotated.detections.size() == detections.size(), "annotate and detect disagree");
    for (std::size_t i = 0; i < detections.size(); ++i) {
        require(annotated.detections[i].xyxy == detections[i].xyxy && annotated.detections[i].score == detections[i].score,
                "annotate and detect disagree on identical pixels");
    }
    if (!detections.empty()) {
        const int x = static_cast<int>(std::floor(detections[0].xyxy[0]));
        const int y = static_cast<int>(std::floor(detections[0].xyxy[1]));
        const auto drawn = annotated.image.row(y).subspan(static_cast<std::size_t>(x) * 3, 3);
        require(drawn[0] == 0 && drawn[1] == 0 && drawn[2] == 255, "annotated frame has no box border");
        const auto source = image.row(y).subspan(static_cast<std::size_t>(x) * 3, 3);
        const std::uint8_t* caller = frame->data[0] + static_cast<std::ptrdiff_t>(y) * frame->linesize[0] + x * 3;
        require(std::equal(source.begin(), source.end(), caller), "annotate modified the caller's frame");
    }
    detector.close();
}

void run_yunet(const Options& options, bool cuda) {
    const auto& model = cuda ? halide_onnx::models::yunet_cuda() : halide_onnx::models::yunet_cpu();
    const auto& other = cuda ? halide_onnx::models::yunet_cpu() : halide_onnx::models::yunet_cuda();
    std::vector<Fixture> fixtures;
    for (const auto& source : ref::yunet_cases) fixtures.push_back(load_fixture(options.fixtures, source));
    check_descriptor(model, cuda ? Backend::Cuda : Backend::Cpu, ref::yunet_model_sha256, fixtures);
    check_blobs(model, other, options.weights_dir, true);
    const fs::path weights = options.weights_dir / text(model.weights_filename);
    {
        Session session(model, weights);
        for (const auto& fixture : fixtures) compare(run(session, model, fixture), fixture, yunet_tolerance, "case");
        session.close();
    }
    check_ownership(model, weights, fixtures[0], fixtures[1], yunet_tolerance, false);
    if (cuda) check_cuda_device(model, weights, fixtures[0], fixtures[2], yunet_tolerance, false);
    check_detector(model, weights);
}

void run_small(const Options& options, bool cuda) {
    const auto& model = cuda ? halide_onnx::models::branching_cuda() : halide_onnx::models::branching_cpu();
    const auto& other = cuda ? halide_onnx::models::branching_cpu() : halide_onnx::models::branching_cuda();
    std::vector<Fixture> fixtures;
    for (const auto& source : ref::branching_cases) fixtures.push_back(load_fixture(options.fixtures, source));
    check_descriptor(model, cuda ? Backend::Cuda : Backend::Cpu, ref::branching_model_sha256, fixtures);
    check_branching_weights(model);
    check_blobs(model, other, options.weights_dir, false);
    const fs::path weights = options.weights_dir / text(model.weights_filename);
    {
        Session session(model, weights);
        for (const auto& fixture : fixtures) {
            compare(run(session, model, fixture, true), fixture, small_tolerance, "reversed inputs");
            compare(run(session, model, fixture, false), fixture, small_tolerance, "declared inputs");
        }
        session.close();
    }
    check_ownership(model, weights, fixtures[0], fixtures[1], small_tolerance, true);
    if (cuda) check_cuda_device(model, weights, fixtures[0], fixtures[1], small_tolerance, true);

    const auto& zero = cuda ? halide_onnx::models::zero_weights_cuda() : halide_onnx::models::zero_weights_cpu();
    const Fixture zero_fixture = load_fixture(options.fixtures, ref::zero_weights_case);
    check_descriptor(zero, cuda ? Backend::Cuda : Backend::Cpu, ref::zero_weights_model_sha256,
                     std::span(&zero_fixture, 1));
    check_zero_weights(zero, zero_fixture);

    const auto& scalar = cuda ? halide_onnx::models::scalar_add_cuda() : halide_onnx::models::scalar_add_cpu();
    const Fixture scalar_fixture = load_fixture(options.fixtures, ref::scalar_add_case);
    check_descriptor(scalar, cuda ? Backend::Cuda : Backend::Cpu, ref::scalar_add_model_sha256,
                     std::span(&scalar_fixture, 1));
    check_scalar_add(scalar, options.weights_dir, scalar_fixture);
}

}

int main(int argc, char** argv) {
    try {
        const Options options = parse(argc, argv);
        const bool cuda = options.backend == "cuda";
        if (options.model == "yunet")
            run_yunet(options, cuda);
        else
            run_small(options, cuda);
        std::printf("test_session %.*s %.*s passed\n", static_cast<int>(options.model.size()), options.model.data(),
                    static_cast<int>(options.backend.size()), options.backend.data());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "test_session failed: %s\n", error.what());
        return 1;
    }
}
