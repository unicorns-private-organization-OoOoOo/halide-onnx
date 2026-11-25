#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "HalideBuffer.h"
#include "HalideRuntimeCuda.h"
#include "budget_controls.h"
#include "halide_onnx/compiled_model.h"
#include "sa_apply_control.h"
#include "sa_budget.h"
#include "sa_controller_cuda.model.h"
#include "sa_deband.h"
#include "sa_deband_grain.h"
#include "sa_detail_post.h"
#include "sa_detail_pre.h"
#include "sa_detail_jd4.h"
#include "sa_detail_pre_mapped.h"
#include "sa_features.h"
#include "sa_formation.h"
#include "sa_formation_v4.h"
#include "sa_formation_v4_noptw.h"
#include "sa_ptw_premap.h"
#include "sa_scene_white.h"
#include "sa_scene_white_frame.h"
#include "sa_project.h"

namespace {

struct Controller {
    const halide_onnx::CompiledModel *model = nullptr;
    std::vector<uint8_t> bytes;
    std::vector<halide_dimension_t> dims;
    std::vector<halide_buffer_t> bufs;
    std::vector<halide_buffer_t *> args;
    halide_buffer_t inBuf{};
    halide_dimension_t inDims[4]{};
    halide_buffer_t outBuf{};
    halide_dimension_t outDims[4]{};
    Halide::Runtime::Buffer<float, 3> feat3;
    Halide::Runtime::Buffer<float, 3> ctrl3;
    Halide::Runtime::Buffer<float, 2> gain;
    bool ready = false;
    std::string error;
    bool init(const std::string &path, halide_device_interface_t *cuda, int W, int H) {
        model = &halide_onnx::models::sa_controller_cuda();
        std::string wp = path.empty() ? std::string(model->weights_filename) : path;
        std::ifstream f(wp, std::ios::binary | std::ios::ate);
        if (!f) {
            error = "cannot open " + wp;
            return false;
        }
        std::streamsize n = f.tellg();
        f.seekg(0);
        if (n != (std::streamsize)model->weight_bytes) {
            error = "weights size mismatch";
            return false;
        }
        bytes.resize(model->weight_bytes);
        if (!f.read((char *)bytes.data(), n)) {
            error = "weights read failed";
            return false;
        }
        size_t ni = model->inputs.size(), nw = model->weights.size(), no = model->outputs.size();
        dims.resize((ni + nw + no) * 4);
        bufs.resize(ni + nw + no);
        args.resize(ni + nw + no);
        halide_dimension_t *dp = dims.data();
        auto bind = [&](size_t k, std::span<const int32_t> shape, uint8_t *host) {
            halide_buffer_t &b = bufs[k];
            b = halide_buffer_t{};
            b.type = {halide_type_float, 32, 1};
            b.dimensions = (int32_t)shape.size();
            b.dim = dp;
            int32_t st = 1;
            for (auto it = shape.rbegin(); it != shape.rend(); ++it) {
                dp->min = 0;
                dp->extent = *it;
                dp->stride = st;
                dp->flags = 0;
                st *= *it;
                ++dp;
            }
            b.host = host;
            args[k] = &b;
        };
        for (size_t i = 0; i < ni; ++i) bind(i, model->inputs[i].shape, nullptr);
        for (size_t i = 0; i < nw; ++i) {
            const auto &s = model->weights[i];
            bind(ni + i, s.shape, bytes.data() + s.offset_bytes);
            bufs[ni + i].set_host_dirty(true);
            if (int e = halide_copy_to_device(nullptr, &bufs[ni + i], cuda)) {
                error = "weight upload " + std::to_string(e);
                return false;
            }
        }
        feat3 = Halide::Runtime::Buffer<float, 3>(120, 68, 16);
        ctrl3 = Halide::Runtime::Buffer<float, 3>(120, 68, 2);
        gain = Halide::Runtime::Buffer<float, 2>(W, H);
        feat3.device_malloc(cuda);
        ctrl3.device_malloc(cuda);
        gain.device_malloc(cuda);
        inDims[0] = {0, 120, 1, 0};
        inDims[1] = {0, 68, 120, 0};
        inDims[2] = {0, 16, 120 * 68, 0};
        inDims[3] = {0, 1, 120 * 68 * 16, 0};
        inBuf = halide_buffer_t{};
        inBuf.type = {halide_type_float, 32, 1};
        inBuf.dimensions = 4;
        inBuf.dim = inDims;
        inBuf.device = feat3.raw_buffer()->device;
        inBuf.device_interface = feat3.raw_buffer()->device_interface;
        outDims[0] = {0, 120, 1, 0};
        outDims[1] = {0, 68, 120, 0};
        outDims[2] = {0, 2, 120 * 68, 0};
        outDims[3] = {0, 1, 120 * 68 * 2, 0};
        outBuf = halide_buffer_t{};
        outBuf.type = {halide_type_float, 32, 1};
        outBuf.dimensions = 4;
        outBuf.dim = outDims;
        outBuf.device = ctrl3.raw_buffer()->device;
        outBuf.device_interface = ctrl3.raw_buffer()->device_interface;
        args[0] = &inBuf;
        args[ni + nw] = &outBuf;
        ready = true;
        return true;
    }
};

struct Args {
    std::string input;
    int width = 0;
    int height = 0;
    std::string order = "F";
    float gain = 1.6f;
    float look = 1.25f;
    std::optional<float> ptw_strength;
    float deband_floor = 2.0f;
    float budget_factor = 1.6f;
    float amp_max = 1500.0f;
    float display_peak = 1000.0f;
    std::string output;
    std::string budget_from;
    int iterations = 1;
    bool controller = false;
    std::string controller_weights;
    std::string dump_control;
    std::string v4_fixes = "ptw,taper,sky";
};

bool Need(int &i, int argc, char **argv, std::string &v) {
    if (++i >= argc) return false;
    v = argv[i];
    return true;
}

bool Parse(int argc, char **argv, Args &a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        std::string v;
        if (k == "--input") {
            if (!Need(i, argc, argv, a.input)) return false;
        } else if (k == "--width") {
            if (!Need(i, argc, argv, v)) return false;
            a.width = std::stoi(v);
        } else if (k == "--height") {
            if (!Need(i, argc, argv, v)) return false;
            a.height = std::stoi(v);
        } else if (k == "--order") {
            if (!Need(i, argc, argv, a.order)) return false;
        } else if (k == "--gain") {
            if (!Need(i, argc, argv, v)) return false;
            a.gain = std::stof(v);
        } else if (k == "--look") {
            if (!Need(i, argc, argv, v)) return false;
            a.look = std::stof(v);
        } else if (k == "--ptw-strength") {
            if (!Need(i, argc, argv, v) || !state_aware::ParsePtwStrength(v, a.ptw_strength)) return false;
        } else if (k == "--deband-floor") {
            if (!Need(i, argc, argv, v)) return false;
            a.deband_floor = std::stof(v);
        } else if (k == "--budget-factor") {
            if (!Need(i, argc, argv, v)) return false;
            if (!state_aware::ParseBudgetScalar(v, a.budget_factor)) return false;
        } else if (k == "--amp-max") {
            if (!Need(i, argc, argv, v)) return false;
            if (!state_aware::ParseBudgetScalar(v, a.amp_max)) return false;
        } else if (k == "--display-peak") {
            if (!Need(i, argc, argv, v)) return false;
            if (!state_aware::ParseBudgetScalar(v, a.display_peak)) return false;
        } else if (k == "--budget-from") {
            if (!Need(i, argc, argv, a.budget_from)) return false;
        } else if (k == "--output") {
            if (!Need(i, argc, argv, a.output)) return false;
        } else if (k == "--iterations") {
            if (!Need(i, argc, argv, v)) return false;
            a.iterations = std::stoi(v);
        } else if (k == "--controller") {
            a.controller = true;
        } else if (k == "--controller-weights") {
            if (!Need(i, argc, argv, v)) return false;
            a.controller_weights = v;
        } else if (k == "--dump-control") {
            if (!Need(i, argc, argv, a.dump_control)) return false;
        } else if (k == "--v4") {
            if (!Need(i, argc, argv, a.v4_fixes)) return false;
        } else {
            return false;
        }
    }
    return !a.input.empty() && a.width > 0 && a.height > 0 && a.iterations > 0;
}

template <typename B, typename F>
double Timed(F &&fn, B &probe) {
    auto t0 = std::chrono::steady_clock::now();
    int err = fn();
    probe.device_sync();
    auto t1 = std::chrono::steady_clock::now();
    if (err) {
        std::cerr << "halide error " << err << "\n";
        std::exit(1);
    }
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

}  // namespace

int main(int argc, char **argv) {
    Args a;
    if (!Parse(argc, argv, a)) {
        std::cerr << "usage: state_aware_chain --input PATH --width W --height H "
                     "--order F|E>F|F>E|V|J>V [--gain G] [--look L] [--v4 ptw,taper,sky|none] [--output PATH] "
                     "[--iterations N] [--budget-factor VALUE] [--amp-max VALUE] [--display-peak VALUE]\n"
                     "[--ptw-strength 0..1 (default legacy LOOK law)]\n"
                     "--budget-factor: finite >= 1 with float32 factor*203 finite; default 1.6\n"
                     "--amp-max: finite >= 203 with float32 5*(amp_max-203) finite; default 1500\n"
                     "--display-peak: finite > 203 and <= 10000; default 1000\n";
        return 2;
    }
    {
        std::string reject;
        if (!state_aware::ValidateBudgetFactor(a.budget_factor, reject) ||
            !state_aware::ValidateAmpMax(a.amp_max, reject) ||
            !state_aware::ValidateDisplayPeak(a.display_peak, reject)) {
            std::cerr << reject << "\n";
            return 2;
        }
    }
    const int W = a.width, H = a.height;
    const halide_device_interface_t *cuda = halide_cuda_device_interface();
    auto load = [&](const std::string &path, Halide::Runtime::Buffer<float, 3> &buffer) {
        std::vector<float> host(3ull * H * W);
        std::ifstream in(path, std::ios::binary);
        in.read(reinterpret_cast<char *>(host.data()), static_cast<std::streamsize>(host.size() * 4));
        if (!in) return false;
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) buffer(x, y, c) = host[(c * H + y) * W + x];
        buffer.set_host_dirty();
        buffer.copy_to_device(cuda);
        return true;
    };
    Halide::Runtime::Buffer<float, 3> x0(W, H, 3), original(W, H, 3), out(W, H, 3);
    Halide::Runtime::Buffer<float, 1> budget(1);
    if (!load(a.input, x0) || (!a.budget_from.empty() && !load(a.budget_from, original))) {
        std::cerr << "cannot read input\n";
        return 1;
    }
    Halide::Runtime::Buffer<float, 3> &budgetSource = a.budget_from.empty() ? x0 : original;
    out.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    budget.device_malloc(const_cast<halide_device_interface_t *>(cuda));

    std::vector<std::string> stages;
    for (size_t start = 0; start <= a.order.size();) {
        size_t end = a.order.find('>', start);
        if (end == std::string::npos) end = a.order.size();
        stages.push_back(a.order.substr(start, end - start));
        start = end + 1;
    }
    bool hasF = false;
    for (const auto &s : stages) {
        if (s != "D" && s != "Dg" && s != "E" && s != "F" && s != "J" && s != "V") {
            std::fprintf(stderr, "unknown stage %s\n", s.c_str());
            return 2;
        }
        if (s == "F" || s == "V") hasF = true;
        if ((s == "D" || s == "Dg") && hasF) {
            std::fprintf(stderr, "deband after formation is not implemented\n");
            return 2;
        }
        if (s == "J" && hasF) {
            std::fprintf(stderr, "J after formation is not implemented\n");
            return 2;
        }
    }
    if (!hasF) {
        std::fprintf(stderr, "order must contain F or V\n");
        return 2;
    }
    const bool ptw = a.v4_fixes.find("ptw") != std::string::npos;
    const bool taper = a.v4_fixes.find("taper") != std::string::npos;
    const bool sky = a.v4_fixes.find("sky") != std::string::npos;
    const float ptw_strength = state_aware::PtwStrength(a.look, a.ptw_strength);
    Halide::Runtime::Buffer<float, 3> premap(W, H, 5);
    Halide::Runtime::Buffer<float, 2> faceMask(1, 1);
    faceMask(0, 0) = 1.0f;
    Halide::Runtime::Buffer<float, 1> white(16), cut(66), heldState(7), heldNext(7);
    Halide::Runtime::Buffer<float, 1> formation_diagnostics(6);
    premap.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    white.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    cut.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    cut.fill(0.0f);
    cut.set_host_dirty();
    heldState.fill(0.0f);
    heldState.set_host_dirty();
    heldState.copy_to_device(const_cast<halide_device_interface_t *>(cuda));
    heldNext.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    Halide::Runtime::Buffer<float, 3> ping(W, H, 3), pong(W, H, 3);
    ping.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    pong.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    Halide::Runtime::Buffer<float, 2> noGain(1, 1);
    noGain.device_malloc(const_cast<halide_device_interface_t *>(cuda));
    Controller ctl;
    if (a.controller && !ctl.init(a.controller_weights, const_cast<halide_device_interface_t *>(cuda), W, H)) {
        std::cerr << "controller: " << ctl.error << "\n";
        return 1;
    }
    double tB = 0, tD = 0, tE = 0, tF = 0, tP = 0, tCtl = 0, tFeat = 0, tApply = 0, tWhite = 0, tPremap = 0;
    int counted = 0;
    for (int it = 0; it < a.iterations; ++it) {
        bool time = a.iterations == 1 || it > 0;
        double b = 0, d = 0, e = 0, f = 0, p = 0, f0 = 0, c0 = 0, a0 = 0, w = 0, pm = 0;
        b = Timed([&] { return sa_budget(budgetSource, a.budget_factor, budget); }, budgetSource);
        Halide::Runtime::Buffer<float, 3> *current = &x0;
        bool formed = false;
        for (const auto &s : stages) {
            Halide::Runtime::Buffer<float, 3> *next = current == &ping ? &pong : &ping;
            if (s == "D") {
                d += Timed([&] { return sa_deband(*current, 1.0f, a.deband_floor, *next); }, *next);
            } else if (s == "Dg") {
                d += Timed([&] { return sa_deband_grain(*current, 1.0f, a.deband_floor, *next); }, *next);
            } else if (s == "E") {
                if (formed || !a.controller) {
                    e += formed ? Timed([&] { return sa_detail_post(*current, a.gain, noGain, a.display_peak, *next); }, *next)
                                : Timed([&] { return sa_detail_pre(*current, a.gain, noGain, a.display_peak, *next); }, *next);
                } else {
                    Halide::Runtime::Buffer<float, 3> *src = &budgetSource;
                    f0 = Timed([&] { return sa_features(*current, *src, ctl.feat3); }, ctl.feat3);
                    ctl.inBuf.flags = 0;
                    ctl.inBuf.set_device_dirty(true);
                    ctl.outBuf.flags = 0;
                    size_t ni = ctl.model->inputs.size(), nw = ctl.model->weights.size();
                    c0 = Timed(
                        [&] {
                            int st = ctl.model->invoke(ctl.args.data(), ctl.args.data() + ni,
                                                       ctl.args.data() + ni + nw);
                            if (st == 0) ctl.ctrl3.raw_buffer()->set_device_dirty(true);
                            return st;
                        },
                        ctl.ctrl3);
                    a0 = Timed([&] { return sa_apply_control(*current, ctl.ctrl3, ctl.gain); }, ctl.gain);
                    e += Timed([&] { return sa_detail_pre_mapped(*current, a.gain, ctl.gain, a.display_peak, *next); }, *next);
                    tFeat += f0;
                    tCtl += c0;
                    tApply += a0;
                }
            } else if (s == "J") {
                e += Timed([&] { return sa_detail_jd4(*current, budgetSource, a.gain, 3.5f, a.budget_factor, a.amp_max, a.display_peak, *next); }, *next);
            } else if (s == "V") {
                if (ptw) {
                    Halide::Runtime::Buffer<float, 1> &heldIn = (it & 1) ? heldNext : heldState;
                    Halide::Runtime::Buffer<float, 1> &heldOut = (it & 1) ? heldState : heldNext;
                    w = Timed([&] { return sa_scene_white_frame(*current, cut, heldIn, false, white, heldOut); }, white);
                    std::swap(heldState, heldNext);
                    pm = Timed([&] { return sa_ptw_premap(*current, budget, white, ptw_strength, a.amp_max, a.display_peak, premap); }, premap);
                    f += Timed([&] { return sa_formation_v4(premap, budget, a.look, a.amp_max, a.display_peak, taper, sky, 0.0f, faceMask, *next, formation_diagnostics); },
                               *next);
                } else {
                    f += Timed([&] { return sa_formation_v4_noptw(*current, budget, a.look, a.amp_max, a.display_peak, taper, sky, 0.0f, faceMask, *next, formation_diagnostics); },
                               *next);
                }
                formed = true;
            } else {
                f += Timed([&] { return sa_formation(*current, budget, a.look, a.amp_max, a.display_peak, *next); }, *next);
                formed = true;
            }
            current = next;
        }
        p = Timed([&] { return sa_project(*current, budget, a.display_peak, out); }, out);
        if (time) {
            tB += b;
            tD += d;
            tE += e;
            tF += f;
            tP += p;
            tWhite += w;
            tPremap += pm;
            ++counted;
        }
    }
    if (a.controller && !a.dump_control.empty()) {
        ctl.feat3.copy_to_host();
        ctl.gain.copy_to_host();
        std::ofstream df(a.dump_control + ".features", std::ios::binary);
        df.write(reinterpret_cast<const char *>(ctl.feat3.data()), ctl.feat3.size_in_bytes());
        std::ofstream dg(a.dump_control + ".gain", std::ios::binary);
        dg.write(reinterpret_cast<const char *>(ctl.gain.data()), ctl.gain.size_in_bytes());
    }
    out.copy_to_host();
    if (!a.output.empty()) {
        std::vector<float> flat(3ull * H * W);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) flat[(c * H + y) * W + x] = out(x, y, c);
        std::ofstream o(a.output, std::ios::binary);
        o.write(reinterpret_cast<const char *>(flat.data()), static_cast<std::streamsize>(flat.size() * 4));
    }
    auto mean = [&](double v) { return counted ? v / counted : 0.0; };
    std::printf("total_ms=%.3f budget_ms=%.3f deband_ms=%.3f detail_ms=%.3f formation_ms=%.3f project_ms=%.3f iters=%d control_ms=%.3f features_ms=%.3f controller_ms=%.3f apply_ms=%.3f scene_white_ms=%.3f premap_ms=%.3f\n",
                mean(tB + tD + tE + tF + tP + tWhite + tPremap), mean(tB), mean(tD), mean(tE), mean(tF), mean(tP),
                counted, mean(tFeat + tCtl + tApply), mean(tFeat), mean(tCtl), mean(tApply), mean(tWhite),
                mean(tPremap));
    return 0;
}
