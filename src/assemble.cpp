#include "halide_onnx/compiler/emit_ir.h"
#include "halide_onnx/compiler/emitters.h"

#include "halide_onnx/detail/windows_job.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace halide_onnx::compiler {
namespace {

[[noreturn]] void fail(std::string_view message) {
    throw std::runtime_error(std::string(message));
}

void require_supported_options(const BuildOptions& options) {
    if (options.backend == halide_onnx::Backend::Cpu) {
        if (options.cuda_capability != 0) {
            fail("CPU assembly rejects cuda_capability " + std::to_string(options.cuda_capability));
        }
        if (!options.autoscheduler_plugin.empty()) {
            fail("CPU assembly rejects an autoscheduler plugin");
        }
        return;
    }
    if (options.backend != halide_onnx::Backend::Cuda) {
        fail("unsupported backend");
    }
    if (options.autoscheduler_plugin.empty()) {
        fail("CUDA assembly requires an autoscheduler plugin");
    }
}

void require_live_outputs(const Graph& graph) {
    std::unordered_set<std::string_view, NameHash, std::equal_to<>> produced;
    for (const auto index : graph.live_nodes) {
        if (index >= graph.nodes.size()) {
            fail("live node index is outside the graph");
        }
        for (const auto& name : graph.nodes[index].outputs) {
            if (!name.empty()) {
                produced.insert(name);
            }
        }
    }
    for (const auto& name : graph.outputs) {
        const auto input = std::find(graph.inputs.begin(), graph.inputs.end(), name) != graph.inputs.end();
        const auto initializer = find_initializer(graph, name) != nullptr;
        if (!input && !initializer && !produced.contains(name)) {
            fail(name + ": output is not a retained input, initializer, or live node output");
        }
    }
}

void expose_consumed_outputs(Builder& builder, std::vector<Halide::Func>& functions) {
    std::vector<std::size_t> candidates;
    for (std::size_t index = 0; index < functions.size(); ++index) {
        if (builder.consumers(builder.graph().outputs[index]) != 0) {
            candidates.push_back(index);
        }
    }
    if (candidates.empty()) {
        return;
    }
    std::vector<bool> consumed(functions.size(), false);
    for (std::size_t index = 0; index < functions.size(); ++index) {
        const auto dependencies = Halide::Internal::find_transitive_calls(functions[index].function());
        for (const auto candidate : candidates) {
            if (candidate == index) {
                continue;
            }
            const auto found = dependencies.find(functions[candidate].name());
            if (found != dependencies.end() && found->second.same_as(functions[candidate].function())) {
                consumed[candidate] = true;
            }
        }
    }
    for (const auto index : candidates) {
        if (!consumed[index]) {
            continue;
        }
        const auto arguments = functions[index].args();
        const auto onnx_arguments = reverse_axes(std::span<const Halide::Var>(arguments));
        const std::vector<Halide::Expr> coordinates(onnx_arguments.begin(), onnx_arguments.end());
        Halide::Func output("o" + std::to_string(index));
        define(output, onnx_arguments, call(functions[index], coordinates));
        functions[index] = std::move(output);
    }
}

}

BuiltPipeline assemble(Graph graph, const BuildOptions& options) {
    require_supported_options(options);
    if (options.backend == halide_onnx::Backend::Cuda) {
        (void)make_cuda_target(options.cuda_capability);
    }
    detail::verify_compiler_job();
    require_live_outputs(graph);
    BuiltPipeline built;
    built.target = options.backend == halide_onnx::Backend::Cpu ? cpu_target() : make_cuda_target(options.cuda_capability);
    built.builder = std::make_unique<Builder>(std::move(graph), options.backend);
    for (const auto index : built.builder->graph().live_nodes) {
        const auto& node = built.builder->graph().nodes[index];
        const auto* operation = find_operator(node.op_type);
        if (operation == nullptr || operation->emit == nullptr) {
            node_error(node, "no emitter is registered");
        }
        try {
            operation->emit(*built.builder, node);
        } catch (const Halide::Error& error) {
            node_error(node, error.what());
        }
    }
    std::vector<Halide::Func> functions;
    functions.reserve(built.builder->graph().outputs.size());
    built.outputs.reserve(built.builder->graph().outputs.size());
    for (const auto& name : built.builder->graph().outputs) {
        auto function = built.builder->func(name);
        if (!function.defined()) {
            fail(name + ": output Func is undefined");
        }
        functions.push_back(function);
    }
    if (options.backend == halide_onnx::Backend::Cuda) {
        reject_cuda_ranks(*built.builder);
        expose_consumed_outputs(*built.builder, functions);
        attach_estimates(*built.builder, functions);
    }
    built.pipeline = Halide::Pipeline(functions);
    for (std::size_t index = 0; index < functions.size(); ++index) {
        const auto& name = built.builder->graph().outputs[index];
        const auto buffers = functions[index].output_buffers();
        if (buffers.empty() || buffers[0].name().empty()) {
            fail(name + ": output buffer identity is unavailable");
        }
        built.outputs.push_back(OutputBinding{name, functions[index].name(), buffers[0].name(),
                                               built.builder->shape(name), buffers[0]});
    }
    if (options.backend == halide_onnx::Backend::Cuda) {
        const auto convolutions = capture_gpu_convolutions(built);
        const auto grus = capture_gpu_gru(built);
        const auto dots = capture_gpu_dots(built);
        const auto wrappers = capture_gpu_param_wrappers(built);
        built.schedule_text = apply_anderson(built.pipeline, built.target, options.autoscheduler_plugin);
        refine_gpu_depthwise_schedule(built);
        refine_gpu_convolutions(built, convolutions);
        refine_gpu_gru(built, grus);
        refine_gpu_dots(built, dots);
        refine_gpu_param_wrappers(built, wrappers);
        refine_gpu_storage(built);
        refine_gpu_weight_layout(built);
    }
    return built;
}

}
