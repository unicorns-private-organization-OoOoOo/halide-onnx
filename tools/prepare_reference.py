import argparse
import hashlib
import platform
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

FFMPEG_ARCHIVE_URL = "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-09-30-13-08/ffmpeg-n8.1.3-9-g29e619e767-win64-lgpl-shared-8.1.zip"
FFMPEG_ARCHIVE_SHA256 = "3e47bda1607740550141e37c0e49d1e5182b34699f15adfd137ee266d346811a"
YUNET_MODEL = "ext/pycode/models/face_detection_yunet_2023mar.onnx"
YUNET_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SAMPLE_0006 = "ext/samples/mpv-shot0006.jpg"
SAMPLE_0007 = "ext/samples/mpv-shot0007.jpg"
NATIVE_W, NATIVE_H = 1920, 1080
IN_SIZE = 640


def fail(message):
    print(f"prepare_reference: ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def sha256_bytes(data):
    return hashlib.sha256(data).digest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def pattern(count):
    i = np.arange(count, dtype=np.int64)
    return ((((i * 37 + 17) % 257) - 128).astype(np.float32) / np.float32(64)).astype(np.float32)


def side_pattern(count):
    i = np.arange(count, dtype=np.int64)
    return ((((i * 13 + 5) % 61) - 30).astype(np.float32) / np.float32(32)).astype(np.float32)


def run_ort(model_path, feeds):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.enable_profiling = False
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        fail(f"unexpected ORT providers {session.get_providers()}")
    names = [o.name for o in onnx.load(str(model_path)).graph.output]
    outputs = session.run(names, feeds)
    return list(zip(names, [np.ascontiguousarray(o, dtype=np.float32) for o in outputs]))


def save_tensor(directory, filename, name, array):
    array = np.ascontiguousarray(array, dtype=np.float32)
    data = array.astype("<f4").tobytes(order="C")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_bytes(data)
    return {"name": name, "shape": [int(d) for d in array.shape], "filename": filename, "sha256": sha256_bytes(data)}


def freeze_case(fixtures, case_name, directory, model_path, inputs, input_names, output_names):
    target = fixtures / directory
    input_files = [save_tensor(target, fname, name, inputs[name]) for name, fname in input_names]
    outputs = run_ort(model_path, inputs)
    output_files = []
    for index, (name, value) in enumerate(outputs):
        output_files.append(save_tensor(target, output_names(index), name, value))
    return {"name": case_name, "directory": directory, "inputs": input_files, "outputs": output_files,
            "raw": dict(outputs)}


def ffmpeg_raw_bgr(ffmpeg, root, source, width, height):
    command = [str(ffmpeg), "-nostdin", "-v", "error", "-noautorotate", "-threads", "1", "-filter_threads", "1",
               "-i", source, "-map", "0:v:0", "-frames:v", "1", "-an", "-sn", "-dn", "-vf",
               "scale=iw:ih:flags=bilinear+accurate_rnd+bitexact:out_range=full,format=bgr24",
               "-threads", "1", "-f", "rawvideo", "pipe:1"]
    result = subprocess.run(command, cwd=str(root), capture_output=True)
    if result.returncode != 0:
        fail(f"ffmpeg decode of {source} failed: {result.stderr.decode(errors='replace')}")
    expected = width * height * 3
    if len(result.stdout) != expected:
        fail(f"ffmpeg decode of {source} returned {len(result.stdout)} bytes, expected {expected}")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(height, width, 3)


def axis_samples(dst_extent, src_extent):
    dst = np.arange(dst_extent, dtype=np.float64)
    coord = (dst + 0.5) * np.float64(src_extent) / np.float64(dst_extent) - 0.5
    lower = np.floor(coord)
    weight = coord - lower
    i0 = np.clip(lower.astype(np.int64), 0, src_extent - 1)
    i1 = np.clip(lower.astype(np.int64) + 1, 0, src_extent - 1)
    return i0, i1, weight


def native_bilinear(bgr, out_w, out_h):
    height, width = bgr.shape[:2]
    x0, x1, wx = axis_samples(out_w, width)
    y0, y1, wy = axis_samples(out_h, height)
    src = bgr.astype(np.float64)
    wxb = wx[None, :, None]
    wyb = wy[:, None, None]
    top = src[y0][:, x0] * (1.0 - wxb) + src[y0][:, x1] * wxb
    bottom = src[y1][:, x0] * (1.0 - wxb) + src[y1][:, x1] * wxb
    value = top * (1.0 - wyb) + bottom * wyb
    rounded = np.clip(np.floor(value + 0.5), 0.0, 255.0).astype(np.uint8)
    return rounded.astype(np.float32)


def build_branching(path):
    w = ((np.arange(24, dtype=np.int64) % 7 - 3).astype(np.float32) / np.float32(32)).reshape(8, 3, 1, 1)
    unused_w = ((np.arange(12, dtype=np.int64) % 5 - 2).astype(np.float32) / np.float32(16)).reshape(4, 3, 1, 1)
    nodes = [
        helper.make_node("Conv", ["image/data", "W"], ["a.b"], kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0]),
        helper.make_node("Conv", ["image/data", "W"], ["downsample"], kernel_shape=[1, 1], strides=[2, 2], pads=[0, 0, 0, 0]),
        helper.make_node("Add", ["a.b", "side-input"], ["sum"]),
        helper.make_node("Relu", ["sum"], ["a/b"]),
        helper.make_node("Conv", ["image/data", "unused_W"], ["unused"], kernel_shape=[1, 1], strides=[1, 1], pads=[0, 0, 0, 0]),
    ]
    graph = helper.make_graph(
        nodes, "branching",
        [helper.make_tensor_value_info("image/data", TensorProto.FLOAT, [1, 3, 16, 16]),
         helper.make_tensor_value_info("side-input", TensorProto.FLOAT, [1, 8, 16, 16])],
        [helper.make_tensor_value_info("downsample", TensorProto.FLOAT, [1, 8, 8, 8]),
         helper.make_tensor_value_info("a/b", TensorProto.FLOAT, [1, 8, 16, 16]),
         helper.make_tensor_value_info("a.b", TensorProto.FLOAT, [1, 8, 16, 16])],
        [numpy_helper.from_array(w, "W"), numpy_helper.from_array(unused_w, "unused_W")])
    save_model(graph, path)


def build_zero_weights(path):
    graph = helper.make_graph(
        [helper.make_node("Relu", ["values"], ["positive"])], "zero_weights",
        [helper.make_tensor_value_info("values", TensorProto.FLOAT, [1, 1, 16, 16]),
         helper.make_tensor_value_info("unused/input", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("positive", TensorProto.FLOAT, [1, 1, 16, 16])])
    save_model(graph, path)


def build_scalar_add(path):
    graph = helper.make_graph(
        [helper.make_node("Add", ["values", "offset"], ["shifted"])], "scalar_add",
        [helper.make_tensor_value_info("values", TensorProto.FLOAT, [1, 1, 16, 16])],
        [helper.make_tensor_value_info("shifted", TensorProto.FLOAT, [1, 1, 16, 16])],
        [numpy_helper.from_array(np.array(0.5, dtype=np.float32), "offset")])
    save_model(graph, path)


def save_model(graph, path):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], producer_name="halide_onnx_reference")
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def ffmpeg_decode_check(ffmpeg, path, width, height):
    command = [str(ffmpeg), "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1",
               "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-vf",
               "scale=iw:ih:flags=bilinear+accurate_rnd+bitexact:out_range=full,format=bgr24",
               "-threads", "1", "-f", "rawvideo", "pipe:1"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0 or len(result.stdout) != width * height * 3:
        fail(f"ffmpeg could not decode fixture {path}: {result.stderr.decode(errors='replace')}")
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(height, width, 3)


def build_images(ffmpeg, images_dir):
    images_dir.mkdir(parents=True, exist_ok=True)
    primary = np.array([[[0, 0, 255], [0, 255, 0], [255, 0, 0]],
                        [[255, 255, 255], [0, 0, 0], [0, 255, 255]]], dtype=np.uint8)
    gray = np.array([[0, 64, 128], [192, 255, 32]], dtype=np.uint8)
    gray_bgr = np.repeat(gray[:, :, None], 3, axis=2)
    jpeg = np.zeros((8, 16, 3), dtype=np.uint8)
    jpeg[:, :8] = (0, 0, 255)
    jpeg[:, 8:] = (255, 0, 0)
    files = []

    def add(filename, expected, lossless):
        path = images_dir / filename
        if lossless:
            decoded = ffmpeg_decode_check(ffmpeg, path, expected.shape[1], expected.shape[0])
            if not np.array_equal(decoded, expected):
                fail(f"pinned FFmpeg decode of lossless fixture {filename} differs from literal pixels")
        files.append({"filename": filename, "width": expected.shape[1], "height": expected.shape[0],
                      "expected": expected.tobytes(), "lossless": lossless, "sha256": sha256_file(path)})

    for filename in ("primary.png", "primary.bmp", "primary.tiff"):
        if not cv2.imwrite(str(images_dir / filename), primary):
            fail(f"cv2 could not write {filename}")
        if not np.array_equal(cv2.imread(str(images_dir / filename), cv2.IMREAD_COLOR), primary):
            fail(f"cv2 round trip of {filename} is not lossless")
        add(filename, primary, True)

    second = (255 - primary).astype(np.uint8)
    frames = primary.tobytes() + second.tobytes()
    gif_path = images_dir / "primary_animated.gif"
    command = [str(ffmpeg), "-nostdin", "-v", "error", "-y", "-threads", "1",
               "-filter_threads", "1", "-filter_complex_threads", "1", "-f", "rawvideo",
               "-pix_fmt", "bgr24", "-s", "3x2", "-framerate", "2", "-i", "pipe:0", "-filter_complex",
               "split[a][b];[a]palettegen=reserve_transparent=0:stats_mode=full[p];[b][p]paletteuse=dither=none",
               "-threads", "1", "-frames:v", "2", "-loop", "0", str(gif_path)]
    result = subprocess.run(command, input=frames, capture_output=True)
    if result.returncode != 0:
        fail(f"ffmpeg GIF encode failed: {result.stderr.decode(errors='replace')}")
    add("primary_animated.gif", primary, True)

    if not cv2.imwrite(str(images_dir / "gray.png"), gray):
        fail("cv2 could not write gray.png")
    add("gray.png", gray_bgr, True)

    if not cv2.imwrite(str(images_dir / "halves.jpg"), jpeg, [cv2.IMWRITE_JPEG_QUALITY, 100]):
        fail("cv2 could not write halves.jpg")
    decoded = ffmpeg_decode_check(ffmpeg, images_dir / "halves.jpg", 16, 8)
    if not np.all(np.argmax(decoded[:, :8], axis=2) == 2) or not np.all(np.argmax(decoded[:, 8:], axis=2) == 0):
        fail("pinned FFmpeg decode of halves.jpg lost dominant colors")
    add("halves.jpg", jpeg, False)
    return files


def reference_detections(raw, yunet_post):
    boxes, scores, kps = yunet_post.decode_heads(raw)
    keep = yunet_post.nms(boxes, scores, 0.3, 5000, 0.6)
    sx, sy = NATIVE_W / IN_SIZE, NATIVE_H / IN_SIZE
    detections = []
    for i in keep:
        bx = boxes[i].copy()
        kx = kps[i].copy()
        bx[[0, 2]] *= sx
        bx[[1, 3]] *= sy
        kx[:, 0] *= sx
        kx[:, 1] *= sy
        x1, y1 = max(0.0, bx[0]), max(0.0, bx[1])
        x2, y2 = min(float(NATIVE_W), bx[0] + bx[2]), min(float(NATIVE_H), bx[1] + bx[3])
        kx[:, 0] = np.clip(kx[:, 0], 0, NATIVE_W)
        kx[:, 1] = np.clip(kx[:, 1], 0, NATIVE_H)
        detections.append(([float(x1), float(y1), float(x2), float(y2)], float(scores[i]), kx.astype(np.float32)))
    return detections


def cpp_string(value):
    out = []
    for byte in value.encode("utf-8"):
        if byte in (0x22, 0x5C) or byte < 0x20 or byte > 0x7E:
            out.append(f"\\{byte:03o}")
        else:
            out.append(chr(byte))
    return '"' + "".join(out) + '"'


def cpp_sha(digest):
    return "std::array<std::uint8_t, 32>{" + ", ".join(f"0x{b:02x}" for b in digest) + "}"


def cpp_double(value):
    return repr(float(value))


def cpp_float(value):
    text = repr(float(np.float32(value)))
    return text + "f" if ("." in text or "e" in text) else text + ".0f"


def emit_header(path, cases, image_files, detections, hashes, provenance):
    lines = ["#pragma once", "", "#include <array>", "#include <cstdint>", "#include <span>", "#include <string_view>",
             "", "namespace halide_onnx::tests::reference {", "",
             "struct TensorFile {", "    std::string_view name;", "    std::span<const std::int32_t> shape;",
             "    std::string_view filename;", "    std::array<std::uint8_t, 32> sha256;", "};", "",
             "struct Case {", "    std::string_view name;", "    std::string_view directory;",
             "    std::span<const TensorFile> inputs;", "    std::span<const TensorFile> outputs;", "};", "",
             "struct ImageFile {", "    std::string_view filename;", "    std::int32_t width;", "    std::int32_t height;",
             "    std::span<const std::uint8_t> expected_bgr;", "    bool lossless;",
             "    std::array<std::uint8_t, 32> sha256;", "};", "",
             "struct ReferenceDetection {", "    std::array<double, 4> xyxy;", "    double score;",
             "    std::array<std::array<float, 2>, 5> landmarks;", "};", ""]

    for key, value in provenance.items():
        lines.append(f"inline constexpr std::string_view {key} = {cpp_string(value)};")
    lines.append("")
    for key, value in hashes.items():
        lines.append(f"inline constexpr std::array<std::uint8_t, 32> {key} = {cpp_sha(value)};")
    lines.append("")
    lines.append(f"inline constexpr std::int32_t native_image_width = {NATIVE_W};")
    lines.append(f"inline constexpr std::int32_t native_image_height = {NATIVE_H};")
    lines.append("")

    for ident, case in cases:
        for role in ("inputs", "outputs"):
            entries = []
            for index, tensor in enumerate(case[role]):
                shape_id = f"{ident}_{role}_{index}_shape"
                lines.append(f"inline constexpr std::array<std::int32_t, {len(tensor['shape'])}> {shape_id}{{"
                             + ", ".join(str(d) for d in tensor["shape"]) + "};")
                entries.append(f"    TensorFile{{{cpp_string(tensor['name'])}, {shape_id}, "
                               f"{cpp_string(tensor['filename'])}, {cpp_sha(tensor['sha256'])}}},")
            lines.append(f"inline constexpr std::array<TensorFile, {len(entries)}> {ident}_{role}{{")
            lines.extend(entries)
            lines.append("};")
        lines.append(f"inline constexpr Case {ident}_case{{{cpp_string(case['name'])}, {cpp_string(case['directory'])}, "
                     f"{ident}_inputs, {ident}_outputs}};")
        lines.append("")

    lines.append("inline constexpr std::array<Case, 3> yunet_cases{yunet_pattern_case, yunet_legacy_rgb_0007_case, "
                 "yunet_native_bgr_0006_case};")
    lines.append("inline constexpr std::array<Case, 2> branching_cases{branching_case, branching_alt_case};")
    lines.append("")

    entries = []
    for index, image in enumerate(image_files):
        ident = f"image_{index}_bgr"
        lines.append(f"inline constexpr std::array<std::uint8_t, {len(image['expected'])}> {ident}{{"
                     + ", ".join(str(b) for b in image["expected"]) + "};")
        entries.append(f"    ImageFile{{{cpp_string(image['filename'])}, {image['width']}, {image['height']}, {ident}, "
                       f"{'true' if image['lossless'] else 'false'}, {cpp_sha(image['sha256'])}}},")
    lines.append(f"inline constexpr std::array<ImageFile, {len(entries)}> image_files{{")
    lines.extend(entries)
    lines.append("};")
    lines.append("")

    lines.append(f"inline constexpr std::array<ReferenceDetection, {len(detections)}> native_bgr_detections{{")
    for xyxy, score, landmarks in detections:
        marks = ", ".join(f"std::array<float, 2>{{{cpp_float(p[0])}, {cpp_float(p[1])}}}" for p in landmarks)
        lines.append(f"    ReferenceDetection{{{{{', '.join(cpp_double(v) for v in xyxy)}}}, {cpp_double(score)}, "
                     f"{{{marks}}}}},")
    lines.append("};")
    lines.append("")
    lines.append("}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--ffmpeg-sdk", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    sdk = Path(args.ffmpeg_sdk).resolve()
    ffmpeg = sdk / "bin" / "ffmpeg.exe"
    if not root.is_absolute() or not (root / "CMakeLists.txt").is_file():
        fail(f"invalid --root {root}")
    if not ffmpeg.is_file():
        fail(f"pinned SDK ffmpeg.exe not found at {ffmpeg}")
    cv2.setNumThreads(1)

    sys.path.insert(0, str(root / "ext" / "pycode"))
    from tools import yunet_post

    tests = root / "tests"
    fixtures = tests / "fixtures"
    yunet_path = root / YUNET_MODEL
    if sha256_file(yunet_path).hex() != YUNET_MODEL_SHA256:
        fail("YuNet model SHA-256 mismatch")

    version = subprocess.run([str(ffmpeg), "-version"], capture_output=True, text=True)
    if version.returncode != 0:
        fail("ffmpeg -version failed")
    ffmpeg_version = version.stdout.splitlines()[0]

    yunet_names = [(i.name) for i in onnx.load(str(yunet_path)).graph.input]
    if yunet_names != ["input"]:
        fail(f"unexpected YuNet inputs {yunet_names}")
    shape = (1, 3, IN_SIZE, IN_SIZE)
    yunet_out = lambda index: f"output_{index:02d}.f32"

    pattern_input = pattern(int(np.prod(shape))).reshape(shape)

    sample7 = cv2.imread(str(root / SAMPLE_0007), cv2.IMREAD_COLOR)
    if sample7 is None:
        fail(f"cv2 could not read {SAMPLE_0007}")
    legacy_input = np.ascontiguousarray(yunet_post._resize_rgb(sample7, "cv2").transpose(2, 0, 1)[None], dtype=np.float32)

    raw_bgr = ffmpeg_raw_bgr(ffmpeg, root, SAMPLE_0006, NATIVE_W, NATIVE_H)
    native_input = np.ascontiguousarray(native_bilinear(raw_bgr, IN_SIZE, IN_SIZE).transpose(2, 0, 1)[None])

    yunet_cases = []
    for ident, name, value in (("yunet_pattern", "pattern", pattern_input),
                               ("yunet_legacy_rgb_0007", "legacy_rgb_0007", legacy_input),
                               ("yunet_native_bgr_0006", "native_bgr_0006", native_input)):
        case = freeze_case(fixtures, name, f"yunet/{name}", yunet_path, {"input": value}, [("input", "input.f32")], yunet_out)
        if len(case["outputs"]) != 12:
            fail(f"{name}: expected 12 YuNet outputs")
        yunet_cases.append((ident, case))

    detections = reference_detections(yunet_cases[2][1]["raw"], yunet_post)
    for xyxy, score, _ in detections:
        print(f"reference detection score={score:.6f} xyxy={[round(v, 3) for v in xyxy]}")
    if len(detections) != 1:
        fail(f"native_bgr_0006 reference produced {len(detections)} detections at 0.6, expected exactly 1")

    branching_path = fixtures / "branching.onnx"
    zero_path = fixtures / "zero_weights.onnx"
    scalar_path = fixtures / "scalar_add.onnx"
    build_branching(branching_path)
    build_zero_weights(zero_path)
    build_scalar_add(scalar_path)

    small = lambda index: f"output_{index}.f32"
    image = pattern(3 * 16 * 16).reshape(1, 3, 16, 16)
    side = side_pattern(8 * 16 * 16).reshape(1, 8, 16, 16)
    branching_inputs = [("image/data", "input_0.f32"), ("side-input", "input_1.f32")]
    branching = freeze_case(fixtures, "branching", "branching", branching_path,
                            {"image/data": image, "side-input": side}, branching_inputs, small)
    branching_alt = freeze_case(fixtures, "branching_alt", "branching_alt", branching_path,
                                {"image/data": (-image).astype(np.float32),
                                 "side-input": ((-side) + np.float32(0.125)).astype(np.float32)},
                                branching_inputs, small)
    values = pattern(256).reshape(1, 1, 16, 16)
    zero_weights = freeze_case(fixtures, "zero_weights", "zero_weights", zero_path,
                               {"values": values, "unused/input": np.array([0.25], dtype=np.float32)},
                               [("values", "input_0.f32"), ("unused/input", "input_1.f32")], small)
    scalar_add = freeze_case(fixtures, "scalar_add", "scalar_add", scalar_path, {"values": values},
                             [("values", "input_0.f32")], small)

    images = build_images(ffmpeg, fixtures / "images")

    hashes = {
        "yunet_model_sha256": sha256_file(yunet_path),
        "branching_model_sha256": sha256_file(branching_path),
        "zero_weights_model_sha256": sha256_file(zero_path),
        "scalar_add_model_sha256": sha256_file(scalar_path),
        "sample_0006_sha256": sha256_file(root / SAMPLE_0006),
        "sample_0007_sha256": sha256_file(root / SAMPLE_0007),
    }
    provenance = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "opencv_version": cv2.__version__,
        "ffmpeg_version": ffmpeg_version,
        "ffmpeg_sdk_directory": sdk.as_posix(),
        "ffmpeg_archive_url": FFMPEG_ARCHIVE_URL,
        "ffmpeg_archive_sha256": FFMPEG_ARCHIVE_SHA256,
        "yunet_model_filename": YUNET_MODEL,
        "sample_0006_filename": SAMPLE_0006,
        "sample_0007_filename": SAMPLE_0007,
        "branching_model_filename": "tests/fixtures/branching.onnx",
        "zero_weights_model_filename": "tests/fixtures/zero_weights.onnx",
        "scalar_add_model_filename": "tests/fixtures/scalar_add.onnx",
    }
    cases = yunet_cases + [("branching", branching), ("branching_alt", branching_alt),
                           ("zero_weights", zero_weights), ("scalar_add", scalar_add)]
    emit_header(tests / "reference_data.h", cases, images, detections, hashes, provenance)

    for ident, case in cases:
        print(f"case {case['name']} dir={case['directory']} inputs={len(case['inputs'])} outputs="
              + ",".join(f"{t['name']}{t['shape']}" for t in case["outputs"]))
    for image_file in images:
        print(f"image {image_file['filename']} {image_file['width']}x{image_file['height']} lossless={image_file['lossless']}")
    for key, value in provenance.items():
        print(f"{key}: {value}")
    print(f"wrote {tests / 'reference_data.h'}")


if __name__ == "__main__":
    main()
