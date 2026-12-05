#include "halide_onnx/compiler/emit_ir.h"
#include "halide_onnx/compiler/emitters.h"

#include "halide_onnx/detail/windows_job.h"

#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace halide_onnx::compiler {
namespace {

[[noreturn]] void fail(std::string_view message) {
    throw std::runtime_error(std::string(message));
}

void schedule_failed(const Node& node, std::string_view message) {
    node_error(node, std::string("schedule failed: ").append(message));
}

class UngroupedAsserts : public Halide::Internal::IRMutator {
protected:
    using Halide::Internal::IRMutator::visit;

    Halide::Internal::Stmt visit(const Halide::Internal::AssertStmt* op) override {
        return Halide::Internal::IfThenElse::make(Halide::Internal::const_true(), op);
    }
};

Halide::Target::Feature cuda_feature(int capability) {
    switch (capability) {
    case 30:
        return Halide::Target::CUDACapability30;
    case 32:
        return Halide::Target::CUDACapability32;
    case 35:
        return Halide::Target::CUDACapability35;
    case 50:
        return Halide::Target::CUDACapability50;
    case 61:
        return Halide::Target::CUDACapability61;
    case 70:
        return Halide::Target::CUDACapability70;
    case 75:
        return Halide::Target::CUDACapability75;
    case 80:
        return Halide::Target::CUDACapability80;
    case 86:
        return Halide::Target::CUDACapability86;
    default:
        fail("cuda capability " + std::to_string(capability) +
             " is unsupported; supported values are 30, 32, 35, 50, 61, 70, 75, 80, 86");
    }
}

Halide::Target baseline_target(std::vector<Halide::Target::Feature> features) {
#ifdef _WIN32
    return Halide::Target(Halide::Target::Windows, Halide::Target::X86, 64, features);
#else
    return Halide::Target(Halide::Target::Linux, Halide::Target::X86, 64, features);
#endif
}

void estimate_parameter(Halide::ImageParam parameter, const Shape& shape) {
    const auto rank = static_cast<int>(shape.size());
    for (int halide_dim = 0; halide_dim < rank; ++halide_dim) {
        const auto onnx_axis = static_cast<std::size_t>(rank - 1 - halide_dim);
        parameter.dim(halide_dim).set_estimate(0, shape[onnx_axis]);
    }
}

void reject_rank(std::string_view kind, std::string_view name, std::size_t rank) {
    if (rank > 16) {
        fail(std::string(kind) + " '" + std::string(name) + "' has rank " + std::to_string(rank) +
             ", which exceeds the CUDA limit of 16");
    }
}

void load_anderson_plugin(const std::filesystem::path& plugin) {
    static std::mutex mutex;
    static std::filesystem::path loaded;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!loaded.empty()) {
        if (loaded != plugin) {
            fail("Anderson2021 plugin was already loaded from a different path");
        }
        return;
    }
    std::error_code error;
    if (plugin.empty() || !std::filesystem::is_regular_file(plugin, error)) {
        fail("autoscheduler plugin is missing: " + plugin.string());
    }
    Halide::load_plugin(plugin.string());
    loaded = plugin;
}

}

Halide::Target cpu_target() {
    detail::verify_compiler_job();
    return baseline_target({Halide::Target::SSE41, Halide::Target::AVX, Halide::Target::AVX2, Halide::Target::FMA});
}

Halide::Target make_cuda_target(int capability) {
    const auto capability_feature = cuda_feature(capability);
    detail::verify_compiler_job();
    auto target = baseline_target({Halide::Target::SSE41, Halide::Target::AVX, Halide::Target::AVX2,
                                   Halide::Target::FMA, Halide::Target::CUDA, capability_feature,
                                   Halide::Target::EnableLLVMLoopOpt});
    if (target.get_cuda_capability_lower_bound() != capability) {
        fail("cuda target capability does not match requested capability " + std::to_string(capability));
    }
    return target;
}

void schedule_pointwise(Builder& builder, const Node& node, Halide::Func& output) {
    if (builder.backend() == halide_onnx::Backend::Cuda) {
        return;
    }
    if (node.outputs.empty() || node.outputs[0].empty()) {
        node_error(node, "pointwise schedule requires output[0]");
    }
    try {
        if (builder.inline_ok(node.outputs[0])) {
            output.compute_inline();
            return;
        }
        output.compute_root();
        const auto args = output.args();
        if (args.empty()) {
            return;
        }
        // Innermost (contiguous) axis in 8-wide AVX vectors; thread-pool dispatch costs microseconds, so only
        // tensors big enough to amortize it get a parallel loop.
        const auto& shape = builder.shape(node.outputs[0]);
        std::int64_t elements = 1;
        for (const auto extent : shape) {
            elements *= extent;
        }
        constexpr int vector_width = 8;
        if (!shape.empty() && shape.back() >= vector_width) {
            output.vectorize(args[0], vector_width, Halide::TailStrategy::GuardWithIf);
        }
        constexpr std::int64_t parallel_threshold = 1 << 15;
        if (elements < parallel_threshold) {
            return;
        }
        if (args.size() == 1) {
            Halide::Var outer(output.name() + "_task_outer"), inner(output.name() + "_task_inner");
            output.split(args[0], outer, inner, 4096, Halide::TailStrategy::GuardWithIf).parallel(outer);
            return;
        }
        if (args.size() == 4) {
            output.reorder(args[0], args[2], args[1], args[3]).parallel(args[1]);
            return;
        }
        if (args.size() == 3) {
            const auto outer = Halide::Var(output.name() + "_task_outer");
            const auto inner = Halide::Var(output.name() + "_task_inner");
            output.split(args[1], outer, inner, 32, Halide::TailStrategy::GuardWithIf).parallel(outer);
            return;
        }
        output.parallel(args[1]);
    } catch (const Halide::Error& error) {
        schedule_failed(node, error.what());
    } catch (const std::exception& error) {
        schedule_failed(node, error.what());
    }
}

void schedule_rank4(Builder& builder, const Node& node, Halide::Func& output, bool parallel_rows, int vector_width) {
    if (builder.backend() == halide_onnx::Backend::Cuda) {
        return;
    }
    if (node.outputs.empty() || node.outputs[0].empty()) {
        node_error(node, "rank-4 schedule requires output[0]");
    }
    if (vector_width < 1) {
        node_error(node, "vector width must be positive");
    }
    try {
        const auto args = output.args();
        if (args.size() != 4) {
            node_error(node, "rank-4 schedule requires four reversed axes");
        }
        output.compute_root();
        if (parallel_rows) {
            output.parallel(args[1]);
        }
        const auto& shape = builder.shape(node.outputs[0]);
        int factor = vector_width;
        if (factor > 8) {
            factor = 8;
        }
        if (!shape.empty() && factor > shape.back()) {
            factor = shape.back();
        }
        if (factor >= 2) {
            output.vectorize(args[0], factor);
        }
    } catch (const Halide::Error& error) {
        schedule_failed(node, error.what());
    } catch (const std::exception& error) {
        schedule_failed(node, error.what());
    }
}

void attach_estimates(Builder& builder, std::span<const Halide::Func> outputs) {
    for (const auto& binding : builder.input_bindings()) {
        estimate_parameter(binding.parameter, binding.shape);
    }
    for (const auto& binding : builder.weight_bindings()) {
        estimate_parameter(binding.parameter, binding.shape);
    }
    if (outputs.size() != builder.graph().outputs.size()) {
        fail("estimate output count does not match the graph");
    }
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        const auto& shape = builder.shape(builder.graph().outputs[index]);
        Halide::Func function = outputs[index];
        Halide::Region region;
        region.reserve(shape.size());
        for (std::size_t axis = shape.size(); axis > 0; --axis) {
            region.emplace_back(0, shape[axis - 1]);
        }
        function.set_estimates(region);
    }
}

void reject_cuda_ranks(const Builder& builder) {
    for (const auto& binding : builder.input_bindings()) {
        reject_rank("input", binding.original_name, binding.shape.size());
    }
    for (const auto& binding : builder.weight_bindings()) {
        reject_rank("weight", binding.original_name, binding.shape.size());
    }
    for (const auto& name : builder.graph().outputs) {
        reject_rank("output", name, builder.shape(name).size());
    }
}

std::string apply_anderson(Halide::Pipeline& pipeline, const Halide::Target& target,
                           const std::filesystem::path& plugin) {
    load_anderson_plugin(plugin);
    const Halide::AutoschedulerParams params("Anderson2021", {
        {"active_block_limit", "16"},
        {"active_warp_limit", "32"},
        {"beam_size", "1"},
        {"parallelism", "20"},
        {"random_dropout", "100"},
        {"random_dropout_seed", "2"},
        {"randomize_tilings", "1"},
        {"search_space_options", "0111"},
        {"shared_memory_limit_kb", "48"},
        {"shared_memory_sm_limit_kb", "64"},
    });
    Halide::AutoSchedulerResults result;
    try {
        result = pipeline.apply_autoscheduler(target, params);
    } catch (const Halide::Error& error) {
        fail(std::string("Anderson2021 failed: ") + error.what());
    } catch (const std::exception& error) {
        fail(std::string("Anderson2021 failed: ") + error.what());
    }
    if (result.schedule_source.empty()) {
        fail("Anderson2021 returned an empty schedule");
    }
    pipeline.add_custom_lowering_pass(new UngroupedAsserts);
    return result.schedule_source;
}

namespace {

// f(x...) = param(x...): a graph input or constant read as-is (directly, or through the ImageParam's own Func).
bool is_param_copy(const Halide::Internal::Function& function) {
    if (function.has_update_definition() || function.values().size() != 1) {
        return false;
    }
    const auto* call = function.values()[0].as<Halide::Internal::Call>();
    if (call == nullptr || call->args.size() != function.args().size()) {
        return false;
    }
    if (call->call_type == Halide::Internal::Call::Halide) {
        if (!call->func.defined() || !is_param_copy(Halide::Internal::Function(call->func))) {
            return false;
        }
    } else if (call->call_type != Halide::Internal::Call::Image) {
        return false;
    }
    for (std::size_t index = 0; index < call->args.size(); ++index) {
        const auto* variable = call->args[index].as<Halide::Internal::Variable>();
        if (variable == nullptr || variable->name != function.args()[index]) {
            return false;
        }
    }
    return true;
}

}

std::vector<PristineFuncSchedule> capture_gpu_param_wrappers(BuiltPipeline& built) {
    std::vector<PristineFuncSchedule> captured;
    if (!built.target.has_gpu_feature()) {
        return captured;
    }
    std::unordered_set<std::string> seen;
    for (const auto& output : built.pipeline.outputs()) {
        seen.insert(output.name());
    }
    std::map<Halide::Internal::FunctionPtr, Halide::Internal::FunctionPtr> copied;
    for (const auto& output : built.pipeline.outputs()) {
        for (const auto& [name, function] : Halide::Internal::find_transitive_calls(output.function())) {
            if (seen.insert(name).second && is_param_copy(function)) {
                captured.push_back(capture_func_schedule(Halide::Func(function), copied));
            }
        }
    }
    return captured;
}

void refine_gpu_param_wrappers(BuiltPipeline& built, const std::vector<PristineFuncSchedule>& captured) {
    // The autoscheduler sometimes materializes these copies in kernels of their own; reading the buffer directly
    // costs the consumer the same loads without the extra launch.
    if (!captured.empty()) {
        restore_func_schedules(built, captured);
    }
}

}
