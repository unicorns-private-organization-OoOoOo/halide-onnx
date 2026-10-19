#include "halide_onnx/detail/sha256.h"
#include "halide_onnx/image.h"
#include "halide_onnx/yunet.h"
#include "reference_data.h"
#include "test_support.h"

extern "C" {
#include <libavutil/frame.h>
}

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using halide_onnx::BgrConverter;
using halide_onnx::BgrImage;
using halide_onnx::BgrView;
using halide_onnx::OwnedTensor;
using halide_onnx::TensorSpec;
using halide_onnx::preprocess_yunet;
using halide_onnx::read_image;
using halide_onnx::write_image;
using halide_onnx::tests::TempDirectory;
using halide_onnx::tests::TestSuite;
using halide_onnx::tests::require;
using Bgr = std::array<std::uint8_t, 3>;

constexpr std::int32_t yunet_extent = 640;
constexpr std::array<std::int32_t, 4> yunet_shape{1, 3, yunet_extent, yunet_extent};
const TensorSpec yunet_input{"input", yunet_shape};

template<class Function>
void run_case(TestSuite& suite, std::string_view name, Function&& function) {
    try {
        std::invoke(std::forward<Function>(function));
        suite.pass();
    } catch (const std::exception& error) {
        suite.fail(name, error.what());
    } catch (...) {
        suite.fail(name, "non-standard exception");
    }
}

template<class Function>
std::string expect_failure(Function&& function, std::string_view expected = {},
                           std::source_location location = std::source_location::current()) {
    try {
        std::invoke(std::forward<Function>(function));
    } catch (const std::exception& error) {
        return halide_onnx::tests::expect_error(error, expected, location);
    }
    require(false, "expected operation to fail", location);
    return {};
}

std::string describe(Bgr pixel) {
    return "(" + std::to_string(pixel[0]) + "," + std::to_string(pixel[1]) + "," +
           std::to_string(pixel[2]) + ")";
}

Bgr pixel_at(const BgrImage& image, std::int32_t x, std::int32_t y) {
    const auto row = image.row(y);
    const auto offset = static_cast<std::size_t>(x) * 3;
    return {row[offset], row[offset + 1], row[offset + 2]};
}

void set_pixel(BgrImage& image, std::int32_t x, std::int32_t y, Bgr value) {
    const auto row = image.row(y);
    std::copy(value.begin(), value.end(), row.begin() + static_cast<std::ptrdiff_t>(x) * 3);
}

void require_pixel(const BgrImage& image, std::int32_t x, std::int32_t y, Bgr expected) {
    const Bgr actual = pixel_at(image, x, y);
    require(actual == expected, "pixel (" + std::to_string(x) + "," + std::to_string(y) + ") expected " +
                                    describe(expected) + " received " + describe(actual));
}

void require_dimensions(const BgrImage& image, std::int32_t width, std::int32_t height) {
    require(image.width() == width && image.height() == height,
            "expected " + std::to_string(width) + "x" + std::to_string(height) + " received " +
                std::to_string(image.width()) + "x" + std::to_string(image.height()));
    const BgrView view = image.view();
    require(view.data != nullptr && view.width == width && view.height == height,
            "view does not describe the image");
    require(std::abs(view.row_stride) >= static_cast<std::ptrdiff_t>(width) * 3,
            "view row stride is narrower than a BGR row");
    for (std::int32_t y = 0; y < height; ++y) {
        require(image.row(y).size() == static_cast<std::size_t>(width) * 3, "row span has wrong size");
        require(image.row(y).data() == view.data + view.row_stride * y, "row disagrees with view stride");
    }
}

namespace reference = halide_onnx::tests::reference;

std::filesystem::path image_path(const std::filesystem::path& fixtures, const reference::ImageFile& file) {
    return fixtures / "images" / std::filesystem::path(file.filename);
}

const reference::ImageFile& image_with_extension(std::string_view extension) {
    const auto found = std::ranges::find_if(reference::image_files, [&](const reference::ImageFile& file) {
        return file.lossless && std::filesystem::path(file.filename).extension() == extension;
    });
    require(found != reference::image_files.end(), "no lossless " + std::string(extension) + " fixture");
    return *found;
}

void require_sha(const std::filesystem::path& path, const std::array<std::uint8_t, 32>& expected) {
    require(halide_onnx::detail::sha256_file(path) == expected, "SHA-256 mismatch for " + path.string());
}

Bgr expected_pixel(const reference::ImageFile& file, std::int32_t x, std::int32_t y) {
    const auto offset = (static_cast<std::size_t>(y) * file.width + x) * 3;
    return {file.expected_bgr[offset], file.expected_bgr[offset + 1], file.expected_bgr[offset + 2]};
}

void require_lossless(const BgrImage& image, const reference::ImageFile& file) {
    for (std::int32_t y = 0; y < file.height; ++y) {
        for (std::int32_t x = 0; x < file.width; ++x) {
            require_pixel(image, x, y, expected_pixel(file, x, y));
        }
    }
}

std::size_t dominant_channel(Bgr pixel) {
    return static_cast<std::size_t>(std::ranges::max_element(pixel) - pixel.begin());
}

void require_dominant_colors(const BgrImage& image, const reference::ImageFile& file) {
    std::size_t checked = 0;
    for (std::int32_t y = 0; y < file.height; ++y) {
        for (std::int32_t x = 0; x < file.width; ++x) {
            Bgr expected = expected_pixel(file, x, y);
            const std::size_t channel = dominant_channel(expected);
            Bgr sorted = expected;
            std::ranges::sort(sorted);
            if (sorted[2] - sorted[1] < 128) {
                continue;
            }
            ++checked;
            const Bgr actual = pixel_at(image, x, y);
            require(dominant_channel(actual) == channel, "pixel (" + std::to_string(x) + "," + std::to_string(y) +
                                                             ") expected dominant " + describe(expected) +
                                                             " received " + describe(actual));
        }
    }
    require(checked > 0, std::string("lossy fixture has no dominant-color pixels: ") + std::string(file.filename));
}

float tensor_at(const OwnedTensor& tensor, std::size_t channel, std::int32_t x, std::int32_t y) {
    const std::size_t plane = static_cast<std::size_t>(yunet_extent) * yunet_extent;
    return tensor.storage[channel * plane + static_cast<std::size_t>(y) * yunet_extent +
                          static_cast<std::size_t>(x)];
}

void require_tensor_shape(const OwnedTensor& tensor) {
    require(tensor.element_count == static_cast<std::size_t>(3) * yunet_extent * yunet_extent,
            "preprocessed tensor has wrong element count");
    require(std::ranges::equal(tensor.spec.shape, yunet_shape), "preprocessed tensor has wrong shape");
}

void require_value(const OwnedTensor& tensor, std::size_t channel, std::int32_t x, std::int32_t y,
                   float expected) {
    const float actual = tensor_at(tensor, channel, x, y);
    require(actual == expected, "channel " + std::to_string(channel) + " at (" + std::to_string(x) + "," +
                                    std::to_string(y) + ") expected " + std::to_string(expected) +
                                    " received " + std::to_string(actual));
}

struct AxisSample {
    std::int32_t low;
    std::int32_t high;
    double weight;
};

AxisSample axis_sample(std::int32_t destination, std::int32_t source_extent) {
    const double coordinate =
        (destination + 0.5) * source_extent / static_cast<double>(yunet_extent) - 0.5;
    const double floor = std::floor(coordinate);
    const auto index = static_cast<std::int32_t>(floor);
    return {std::clamp(index, 0, source_extent - 1), std::clamp(index + 1, 0, source_extent - 1),
            coordinate - floor};
}

float oracle(std::span<const Bgr> pixels, std::int32_t width, std::int32_t height, std::size_t channel,
             std::int32_t x, std::int32_t y) {
    const AxisSample sx = axis_sample(x, width);
    const AxisSample sy = axis_sample(y, height);
    const auto at = [&](std::int32_t px, std::int32_t py) {
        return static_cast<double>(pixels[static_cast<std::size_t>(py * width + px)][channel]);
    };
    const double top = at(sx.low, sy.low) * (1.0 - sx.weight) + at(sx.high, sy.low) * sx.weight;
    const double bottom = at(sx.low, sy.high) * (1.0 - sx.weight) + at(sx.high, sy.high) * sx.weight;
    const double value = top * (1.0 - sy.weight) + bottom * sy.weight;
    return static_cast<float>(std::clamp(std::floor(value + 0.5), 0.0, 255.0));
}

struct StridedPixels {
    std::vector<std::uint8_t> storage;
    BgrView view;
};

StridedPixels strided(std::span<const Bgr> pixels, std::int32_t width, std::int32_t height,
                      std::ptrdiff_t padding, bool bottom_up) {
    const std::ptrdiff_t pitch = static_cast<std::ptrdiff_t>(width) * 3 + padding;
    StridedPixels result{std::vector<std::uint8_t>(static_cast<std::size_t>(pitch * height), 0xa5), {}};
    for (std::int32_t y = 0; y < height; ++y) {
        const std::ptrdiff_t row = bottom_up ? height - 1 - y : y;
        for (std::int32_t x = 0; x < width; ++x) {
            const Bgr& pixel = pixels[static_cast<std::size_t>(y * width + x)];
            std::copy(pixel.begin(), pixel.end(),
                      result.storage.begin() + row * pitch + static_cast<std::ptrdiff_t>(x) * 3);
        }
    }
    const std::uint8_t* origin = result.storage.data() + (bottom_up ? pitch * (height - 1) : 0);
    result.view = {origin, width, height, bottom_up ? -pitch : pitch};
    return result;
}

void require_matches_oracle(const OwnedTensor& tensor, std::span<const Bgr> pixels, std::int32_t width,
                            std::int32_t height) {
    require_tensor_shape(tensor);
    for (std::size_t channel = 0; channel < 3; ++channel) {
        for (std::int32_t y = 0; y < yunet_extent; ++y) {
            for (std::int32_t x = 0; x < yunet_extent; ++x) {
                const float expected = oracle(pixels, width, height, channel, x, y);
                if (tensor_at(tensor, channel, x, y) != expected) {
                    require_value(tensor, channel, x, y, expected);
                }
            }
        }
    }
}

void require_equal_tensors(const OwnedTensor& left, const OwnedTensor& right) {
    require(left.element_count == right.element_count, "tensor sizes differ");
    require(std::equal(left.storage.get(), left.storage.get() + left.element_count, right.storage.get()),
            "tensors differ");
}

constexpr std::array<Bgr, 6> literal3x2{{
    {0, 0, 255}, {0, 255, 0}, {255, 0, 0},
    {255, 255, 255}, {0, 0, 0}, {0, 255, 255},
}};

void test_bgr_image(TestSuite& suite) {
    run_case(suite, "synthetic image exposes rows of width*3 bytes", [] {
        BgrImage image(3, 2);
        require_dimensions(image, 3, 2);
        for (std::int32_t y = 0; y < 2; ++y) {
            for (std::int32_t x = 0; x < 3; ++x) {
                set_pixel(image, x, y, literal3x2[static_cast<std::size_t>(y * 3 + x)]);
            }
        }
        for (std::int32_t y = 0; y < 2; ++y) {
            for (std::int32_t x = 0; x < 3; ++x) {
                require_pixel(image, x, y, literal3x2[static_cast<std::size_t>(y * 3 + x)]);
            }
        }
        const BgrImage& constant = image;
        require(constant.row(1).data() == image.view().data + image.view().row_stride,
                "const row disagrees with mutable row");
    });
    run_case(suite, "row access rejects out-of-range rows", [] {
        BgrImage image(2, 2);
        const BgrImage& constant = image;
        expect_failure([&] { (void)image.row(-1); });
        expect_failure([&] { (void)image.row(2); });
        expect_failure([&] { (void)constant.row(-1); });
        expect_failure([&] { (void)constant.row(2); });
    });
    run_case(suite, "invalid synthetic dimensions are rejected", [] {
        expect_failure([] { BgrImage(0, 1); });
        expect_failure([] { BgrImage(1, 0); });
        expect_failure([] { BgrImage(-1, 4); });
    });
    run_case(suite, "move transfers storage and empties the source", [] {
        BgrImage source(4, 3);
        set_pixel(source, 3, 2, {9, 8, 7});
        const std::uint8_t* data = source.view().data;
        BgrImage moved(std::move(source));
        require(moved.view().data == data, "move construction copied pixel storage");
        require_pixel(moved, 3, 2, {9, 8, 7});
        const BgrView empty = source.view();
        require(empty.data == nullptr && empty.width == 0 && empty.height == 0 && empty.row_stride == 0,
                "moved-from image exposes a nonempty view");
        require(source.width() == 0 && source.height() == 0, "moved-from image reports dimensions");
        BgrImage assigned(1, 1);
        assigned = std::move(moved);
        require_dimensions(assigned, 4, 3);
        require(assigned.view().data == data, "move assignment copied pixel storage");
        require(moved.view().data == nullptr, "move-assigned source still exposes storage");
    });
    run_case(suite, "make_writable preserves pixels and row geometry", [] {
        BgrImage image(3, 2);
        for (std::int32_t y = 0; y < 2; ++y) {
            for (std::int32_t x = 0; x < 3; ++x) {
                set_pixel(image, x, y, literal3x2[static_cast<std::size_t>(y * 3 + x)]);
            }
        }
        image.make_writable();
        require_dimensions(image, 3, 2);
        for (std::int32_t y = 0; y < 2; ++y) {
            for (std::int32_t x = 0; x < 3; ++x) {
                require_pixel(image, x, y, literal3x2[static_cast<std::size_t>(y * 3 + x)]);
            }
        }
    });
}

void test_decoding(TestSuite& suite, const TempDirectory& temporary, const std::filesystem::path& fixtures) {
    for (const reference::ImageFile& file : reference::image_files) {
        run_case(suite, file.filename, [&] {
            const auto path = image_path(fixtures, file);
            require_sha(path, file.sha256);
            require(file.expected_bgr.size() == static_cast<std::size_t>(file.width) * file.height * 3,
                    "reference pixel count disagrees with dimensions");
            const BgrImage image = read_image(path);
            require_dimensions(image, file.width, file.height);
            if (file.lossless) {
                require_lossless(image, file);
            } else {
                require_dominant_colors(image, file);
            }
        });
    }
    run_case(suite, "decoded BMP fixture becomes writable without sharing pixels", [&] {
        const reference::ImageFile& file = image_with_extension(".bmp");
        BgrImage image = read_image(image_path(fixtures, file));
        image.make_writable();
        set_pixel(image, 0, 0, {1, 2, 3});
        require_pixel(image, 0, 0, {1, 2, 3});
        require_pixel(read_image(image_path(fixtures, file)), 0, 0, expected_pixel(file, 0, 0));
        if (file.width > 1) {
            require_pixel(image, 1, 0, expected_pixel(file, 1, 0));
        }
    });
    run_case(suite, "missing input reports its filename", [&] {
        expect_failure([&] { (void)read_image(temporary.file("absent_input.png")); }, "absent_input.png");
    });
    run_case(suite, "empty input is rejected", [&] {
        const auto path = temporary.file("empty_input.png");
        halide_onnx::tests::write_binary(path, {});
        expect_failure([&] { (void)read_image(path); }, "empty_input.png");
    });
    run_case(suite, "corrupt input is rejected", [&] {
        const auto path = temporary.file("corrupt_input.png");
        const std::array<std::byte, 24> garbage{
            std::byte{0x89}, std::byte{'P'}, std::byte{'N'}, std::byte{'G'}, std::byte{0x0d},
            std::byte{0x0a}, std::byte{0x1a}, std::byte{0x0a}, std::byte{0x00}, std::byte{0x00},
            std::byte{0x00}, std::byte{0x0d}, std::byte{'I'}, std::byte{'H'}, std::byte{'D'},
            std::byte{'R'}, std::byte{0xff}, std::byte{0xff}, std::byte{0xff}, std::byte{0xff},
            std::byte{0x01}, std::byte{0x02}, std::byte{0x03}, std::byte{0x04}};
        halide_onnx::tests::write_binary(path, garbage);
        expect_failure([&] { (void)read_image(path); }, "corrupt_input.png");
    });
    run_case(suite, "truncated BMP is rejected", [&] {
        const auto path = temporary.file("truncated.bmp");
        const auto bytes = halide_onnx::tests::read_binary(image_path(fixtures, image_with_extension(".bmp")));
        require(bytes.size() > 40, "BMP fixture is too small to truncate");
        halide_onnx::tests::write_binary(path, std::span(bytes).first(40));
        expect_failure([&] { (void)read_image(path); }, "truncated.bmp");
    });
    run_case(suite, "directory input is rejected", [&] {
        expect_failure([&] { (void)read_image(temporary.path()); });
    });
}

BgrImage pattern_image(std::int32_t width, std::int32_t height) {
    BgrImage image(width, height);
    for (std::int32_t y = 0; y < height; ++y) {
        for (std::int32_t x = 0; x < width; ++x) {
            set_pixel(image, x, y,
                      {static_cast<std::uint8_t>((x * 37 + y * 11) % 256),
                       static_cast<std::uint8_t>((x * 5 + y * 71 + 13) % 256),
                       static_cast<std::uint8_t>((x * y * 3 + 200) % 256)});
        }
    }
    return image;
}

void test_encoding(TestSuite& suite, const std::filesystem::path& output_dir) {
    run_case(suite, "PNG round trip preserves exact BGR pixels", [&] {
        const BgrImage source = pattern_image(7, 5);
        const auto path = output_dir / "round_trip.png";
        write_image(path, source);
        const BgrImage decoded = read_image(path);
        require_dimensions(decoded, 7, 5);
        for (std::int32_t y = 0; y < 5; ++y) {
            for (std::int32_t x = 0; x < 7; ++x) {
                require_pixel(decoded, x, y, pixel_at(source, x, y));
            }
        }
    });
    run_case(suite, "PNG one-pixel round trip", [&] {
        BgrImage source(1, 1);
        set_pixel(source, 0, 0, {250, 3, 128});
        const auto path = output_dir / "one_pixel.png";
        write_image(path, source);
        const BgrImage decoded = read_image(path);
        require_dimensions(decoded, 1, 1);
        require_pixel(decoded, 0, 0, {250, 3, 128});
    });
    run_case(suite, "PNG writing creates a missing parent and replaces the selected file", [&] {
        const auto path = output_dir / "nested" / "deeper" / "replace.png";
        std::filesystem::remove_all(output_dir / "nested");
        write_image(path, pattern_image(3, 3));
        BgrImage second(2, 1);
        set_pixel(second, 0, 0, {1, 2, 3});
        set_pixel(second, 1, 0, {4, 5, 6});
        write_image(path, second);
        const BgrImage decoded = read_image(path);
        require_dimensions(decoded, 2, 1);
        require_pixel(decoded, 0, 0, {1, 2, 3});
        require_pixel(decoded, 1, 0, {4, 5, 6});
    });
    run_case(suite, "JPEG decode-back preserves dimensions and dominant colors", [&] {
        constexpr std::int32_t width = 64;
        constexpr std::int32_t height = 32;
        BgrImage source(width, height);
        for (std::int32_t y = 0; y < height; ++y) {
            for (std::int32_t x = 0; x < width; ++x) {
                set_pixel(source, x, y, x < width / 2 ? Bgr{0, 0, 255} : Bgr{255, 0, 0});
            }
        }
        for (const auto* name : {"halves.jpg", "halves.jpeg"}) {
            const auto path = output_dir / name;
            write_image(path, source);
            const BgrImage decoded = read_image(path);
            require_dimensions(decoded, width, height);
            for (std::int32_t y = 4; y < height - 4; y += 4) {
                for (std::int32_t x : {4, 12, 24}) {
                    const Bgr red = pixel_at(decoded, x, y);
                    require(red[2] >= 200 && red[0] <= 60 && red[1] <= 60,
                            "red half decoded as " + describe(red));
                    const Bgr blue = pixel_at(decoded, width - 1 - x, y);
                    require(blue[0] >= 200 && blue[1] <= 60 && blue[2] <= 60,
                            "blue half decoded as " + describe(blue));
                }
            }
        }
    });
    run_case(suite, "unsupported output extensions are rejected", [&] {
        const BgrImage image = pattern_image(2, 2);
        for (const auto* name : {"unsupported.bmp", "unsupported.txt", "no_extension"}) {
            const auto path = output_dir / name;
            std::filesystem::remove(path);
            expect_failure([&] { write_image(path, image); });
            require(!std::filesystem::exists(path), std::string("rejected output was created: ") + name);
        }
    });
    run_case(suite, "unwritable output path reports a failure", [&] {
        const auto blocker = output_dir / "blocker_file";
        halide_onnx::tests::write_binary(blocker, std::array<std::byte, 1>{std::byte{0}});
        expect_failure([&] { write_image(blocker / "child.png", pattern_image(2, 2)); });
        std::filesystem::create_directories(output_dir / "directory_target.png");
        expect_failure([&] { write_image(output_dir / "directory_target.png", pattern_image(2, 2)); });
    });
    run_case(suite, "moved-from image cannot be encoded", [&] {
        BgrImage source = pattern_image(2, 2);
        BgrImage target(std::move(source));
        expect_failure([&] { write_image(output_dir / "moved_from.png", source); });
    });
}

void test_preprocessing(TestSuite& suite) {
    run_case(suite, "horizontal ramp rounds half-unit ties upward in BGR order", [] {
        const std::array<Bgr, 2> ramp{{{0, 255, 17}, {64, 255, 17}}};
        const StridedPixels pixels = strided(ramp, 2, 1, 0, false);
        const OwnedTensor tensor = preprocess_yunet(pixels.view, yunet_input);
        require_tensor_shape(tensor);
        for (std::int32_t y : {0, 333, 639}) {
            require_value(tensor, 0, 162, y, 1.0f);
            require_value(tensor, 0, 172, y, 3.0f);
            require_value(tensor, 0, 0, y, 0.0f);
            require_value(tensor, 0, 159, y, 0.0f);
            require_value(tensor, 0, 160, y, 0.0f);
            require_value(tensor, 0, 480, y, 64.0f);
            require_value(tensor, 0, 639, y, 64.0f);
            require_value(tensor, 1, 162, y, 255.0f);
            require_value(tensor, 2, 172, y, 17.0f);
        }
        require_matches_oracle(tensor, ramp, 2, 1);
    });
    run_case(suite, "downscale averages pixel pairs with upward ties", [] {
        std::vector<Bgr> row(1280);
        for (std::size_t x = 0; x < row.size(); ++x) {
            const auto pair = static_cast<std::uint8_t>((x / 2) % 100);
            row[x] = {static_cast<std::uint8_t>(pair + (x % 2)), static_cast<std::uint8_t>(2 * pair + 3 * (x % 2)),
                      static_cast<std::uint8_t>(x % 2 == 0 ? 10 : 15)};
        }
        const StridedPixels pixels = strided(row, 1280, 1, 0, false);
        const OwnedTensor tensor = preprocess_yunet(pixels.view, yunet_input);
        for (std::int32_t x = 0; x < yunet_extent; ++x) {
            const auto pair = static_cast<float>(x % 100);
            require_value(tensor, 0, x, 7, pair + 1.0f);
            require_value(tensor, 1, x, 7, 2.0f * pair + 2.0f);
            require_value(tensor, 2, x, 7, 13.0f);
        }
    });
    run_case(suite, "two-dimensional pattern matches the specified bilinear oracle", [] {
        const std::array<Bgr, 12> pattern{{
            {0, 255, 10}, {40, 200, 20}, {80, 150, 30}, {120, 100, 40},
            {160, 50, 50}, {200, 0, 60}, {240, 7, 70}, {255, 77, 80},
            {1, 2, 3}, {99, 98, 97}, {13, 31, 255}, {128, 64, 32},
        }};
        const StridedPixels pixels = strided(pattern, 4, 3, 0, false);
        const OwnedTensor tensor = preprocess_yunet(pixels.view, yunet_input);
        require_value(tensor, 0, 0, 0, 0.0f);
        require_value(tensor, 1, 0, 0, 255.0f);
        require_value(tensor, 2, 639, 0, 40.0f);
        require_value(tensor, 0, 639, 639, 128.0f);
        require_value(tensor, 2, 0, 639, 3.0f);
        require_value(tensor, 0, 99, 107, 5.0f);
        require_matches_oracle(tensor, pattern, 4, 3);
    });
    run_case(suite, "padded and negative row strides match contiguous input", [] {
        const std::array<Bgr, 6> pattern{{
            {10, 20, 30}, {200, 100, 50}, {7, 250, 128},
            {255, 0, 64}, {33, 66, 99}, {1, 254, 127},
        }};
        const StridedPixels contiguous = strided(pattern, 3, 2, 0, false);
        const OwnedTensor expected = preprocess_yunet(contiguous.view, yunet_input);
        require_matches_oracle(expected, pattern, 3, 2);
        const StridedPixels padded = strided(pattern, 3, 2, 7, false);
        require_equal_tensors(preprocess_yunet(padded.view, yunet_input), expected);
        const StridedPixels negative = strided(pattern, 3, 2, 0, true);
        require_equal_tensors(preprocess_yunet(negative.view, yunet_input), expected);
        const StridedPixels negative_padded = strided(pattern, 3, 2, 13, true);
        require_equal_tensors(preprocess_yunet(negative_padded.view, yunet_input), expected);
    });
    run_case(suite, "BgrImage view preprocesses like an equivalent buffer", [] {
        BgrImage image(3, 2);
        for (std::int32_t y = 0; y < 2; ++y) {
            for (std::int32_t x = 0; x < 3; ++x) {
                set_pixel(image, x, y, literal3x2[static_cast<std::size_t>(y * 3 + x)]);
            }
        }
        const OwnedTensor tensor = preprocess_yunet(image.view(), yunet_input);
        require_matches_oracle(tensor, literal3x2, 3, 2);
    });
    run_case(suite, "one-pixel input fills every plane with its BGR value", [] {
        const std::array<Bgr, 1> pixel{{{3, 128, 251}}};
        const StridedPixels pixels = strided(pixel, 1, 1, 0, false);
        const OwnedTensor tensor = preprocess_yunet(pixels.view, yunet_input);
        require_tensor_shape(tensor);
        const std::size_t plane = static_cast<std::size_t>(yunet_extent) * yunet_extent;
        for (std::size_t channel = 0; channel < 3; ++channel) {
            const float expected = pixel[0][channel];
            const float* begin = tensor.storage.get() + channel * plane;
            require(std::all_of(begin, begin + plane, [&](float value) { return value == expected; }),
                    "one-pixel plane " + std::to_string(channel) + " is not constant");
        }
    });
    run_case(suite, "invalid tensor shapes and empty views are rejected", [] {
        const std::array<Bgr, 1> pixel{{{1, 2, 3}}};
        const StridedPixels pixels = strided(pixel, 1, 1, 0, false);
        const std::array<std::int32_t, 4> small{1, 3, 320, 320};
        const std::array<std::int32_t, 4> batch{2, 3, 640, 640};
        const std::array<std::int32_t, 4> channels{1, 1, 640, 640};
        const std::array<std::int32_t, 3> rank3{3, 640, 640};
        for (const std::span<const std::int32_t> shape :
             {std::span<const std::int32_t>(small), std::span<const std::int32_t>(batch),
              std::span<const std::int32_t>(channels), std::span<const std::int32_t>(rank3)}) {
            const TensorSpec spec{"input", shape};
            expect_failure([&] { (void)preprocess_yunet(pixels.view, spec); });
        }
        expect_failure([&] { (void)preprocess_yunet(BgrView{nullptr, 0, 0, 0}, yunet_input); });
        expect_failure([&] { (void)preprocess_yunet(BgrView{pixels.view.data, 1, 1, 2}, yunet_input); });
        const std::array<std::uint8_t, 6> backing{1, 2, 3, 4, 5, 6};
        expect_failure([&] {
            (void)preprocess_yunet(BgrView{backing.data(), 1, 1, std::numeric_limits<std::ptrdiff_t>::min()},
                                   yunet_input);
        });
        expect_failure([&] {
            (void)preprocess_yunet(BgrView{backing.data(), 1, 2, std::numeric_limits<std::ptrdiff_t>::max()},
                                   yunet_input);
        });
    });
}

const reference::Case& native_bgr_case() {
    const auto found = std::ranges::find_if(reference::yunet_cases, [](const reference::Case& entry) {
        return entry.name == "native_bgr_0006";
    });
    require(found != reference::yunet_cases.end(), "missing native_bgr_0006 reference case");
    return *found;
}

void test_reference_sample(TestSuite& suite, const std::filesystem::path& sample,
                           const std::filesystem::path& fixtures) {
    run_case(suite, "real JPEG sample decodes at reference dimensions", [&] {
        require_sha(sample, reference::sample_0006_sha256);
        const BgrImage image = read_image(sample);
        require_dimensions(image, reference::native_image_width, reference::native_image_height);
    });
    run_case(suite, "sample preprocessing matches frozen native BGR tensor bit-exactly", [&] {
        require_sha(sample, reference::sample_0006_sha256);
        const reference::Case& entry = native_bgr_case();
        require(entry.inputs.size() == 1, "native_bgr_0006 must have one input");
        const reference::TensorFile& input = entry.inputs.front();
        require(std::ranges::equal(input.shape, yunet_shape), "reference input has wrong shape");
        const auto path = fixtures / std::filesystem::path(entry.directory) / std::filesystem::path(input.filename);
        require_sha(path, input.sha256);
        const std::vector<float> expected =
            halide_onnx::tests::read_raw_f32(path, static_cast<std::size_t>(3) * yunet_extent * yunet_extent);
        const BgrImage image = read_image(sample);
        const OwnedTensor tensor = preprocess_yunet(image.view(), yunet_input);
        require_tensor_shape(tensor);
        for (std::size_t index = 0; index < expected.size(); ++index) {
            if (std::bit_cast<std::uint32_t>(tensor.storage[index]) != std::bit_cast<std::uint32_t>(expected[index])) {
                require(false, "element " + std::to_string(index) + " expected " + std::to_string(expected[index]) +
                                   " received " + std::to_string(tensor.storage[index]));
            }
        }
    });
}

}

struct AvFrameDeleter {
    void operator()(AVFrame* frame) const noexcept { av_frame_free(&frame); }
};

std::unique_ptr<AVFrame, AvFrameDeleter> make_frame(AVPixelFormat format, int width, int height) {
    std::unique_ptr<AVFrame, AvFrameDeleter> frame(av_frame_alloc());
    require(frame != nullptr, "av_frame_alloc failed");
    frame->format = format;
    frame->width = width;
    frame->height = height;
    require(av_frame_get_buffer(frame.get(), 0) >= 0, "av_frame_get_buffer failed");
    return frame;
}

void test_frame_conversion(TestSuite& suite) {
    run_case(suite, "planar GBR frames convert to exact BGR pixels, reusing one converter across sizes", [] {
        BgrConverter converter;
        for (const auto [width, height] : {std::pair{2, 1}, std::pair{3, 2}}) {
            auto frame = make_frame(AV_PIX_FMT_GBRP, width, height);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    frame->data[0][y * frame->linesize[0] + x] = static_cast<std::uint8_t>(10 + x + 7 * y);
                    frame->data[1][y * frame->linesize[1] + x] = static_cast<std::uint8_t>(100 + x + 7 * y);
                    frame->data[2][y * frame->linesize[2] + x] = static_cast<std::uint8_t>(200 + x + 7 * y);
                }
            }
            const BgrImage image = converter.convert(*frame);
            require_dimensions(image, width, height);
            for (int y = 0; y < height; ++y) {
                for (int x = 0; x < width; ++x) {
                    require_pixel(image, x, y,
                                  {static_cast<std::uint8_t>(100 + x + 7 * y), static_cast<std::uint8_t>(10 + x + 7 * y),
                                   static_cast<std::uint8_t>(200 + x + 7 * y)});
                }
            }
        }
    });
    run_case(suite, "BGR24 frames are referenced without copying and outlive the caller frame", [] {
        BgrConverter converter;
        auto frame = make_frame(AV_PIX_FMT_BGR24, 2, 2);
        frame->data[0][0] = 1;
        frame->data[0][1] = 2;
        frame->data[0][2] = 3;
        const std::uint8_t* const pixels = frame->data[0];
        const BgrImage image = converter.convert(*frame);
        require(image.view().data == pixels, "BGR24 frame was copied instead of referenced");
        frame.reset();
        require_pixel(image, 0, 0, {1, 2, 3});
    });
    run_case(suite, "frames without dimensions are rejected", [] {
        BgrConverter converter;
        std::unique_ptr<AVFrame, AvFrameDeleter> frame(av_frame_alloc());
        expect_failure([&] { (void)converter.convert(*frame); }, "AVFrame");
    });
}

int main(int argc, char** argv) {
    try {
        std::filesystem::path sample;
        std::filesystem::path output_dir;
        std::filesystem::path fixtures;
        for (int index = 1; index < argc; ++index) {
            const std::string_view option(argv[index]);
            require(index + 1 < argc, "missing value for " + std::string(option));
            if (option == "--sample") {
                sample = argv[++index];
            } else if (option == "--output-dir") {
                output_dir = argv[++index];
            } else if (option == "--fixtures") {
                fixtures = argv[++index];
            } else {
                require(false, "unknown option " + std::string(option));
            }
        }
        require(sample.is_absolute() && output_dir.is_absolute() && fixtures.is_absolute(),
                "usage: halide_onnx_test_media --sample ABSOLUTE_JPEG --output-dir ABSOLUTE_DIR "
                "--fixtures ABSOLUTE_DIR");
        std::filesystem::create_directories(output_dir);
        TestSuite suite;
        TempDirectory temporary("halide_onnx_media");
        test_bgr_image(suite);
        test_decoding(suite, temporary, fixtures);
        test_encoding(suite, output_dir);
        test_preprocessing(suite);
        test_frame_conversion(suite);
        test_reference_sample(suite, sample, fixtures);
        return suite.finish();
    } catch (const std::exception& error) {
        std::cerr << "halide_onnx_test_media: " << error.what() << '\n';
        return 1;
    }
}
