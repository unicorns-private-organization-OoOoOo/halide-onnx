#include "halide_onnx/compiler/ir.h"
#include "halide_onnx/detail/proto_reader.h"
#include "halide_onnx/detail/sha256.h"

#include <algorithm>
#include <bit>
#include <fstream>
#include <limits>
#include <memory>
#include <utility>

namespace halide_onnx::detail {

ProtoError::ProtoError(std::size_t offset, std::string_view message)
    : std::runtime_error(std::string(message)), offset_(offset) {
}

std::size_t ProtoError::offset() const noexcept {
    return offset_;
}

ProtoReader::ProtoReader(std::span<const std::byte> bytes, std::size_t source_offset,
                         unsigned depth)
    : bytes_(bytes), source_offset_(source_offset), depth_(depth) {
    if (source_offset > std::numeric_limits<std::size_t>::max() - bytes.size()) {
        fail_at(source_offset, "protobuf source offset overflow");
    }
    if (depth > max_depth) {
        fail_at(source_offset, "protobuf nesting exceeds 64");
    }
}

bool ProtoReader::empty() const noexcept {
    return position_ == bytes_.size();
}

std::size_t ProtoReader::offset() const noexcept {
    return source_offset_ + position_;
}

std::size_t ProtoReader::remaining() const noexcept {
    return bytes_.size() - position_;
}

ProtoField ProtoReader::next() {
    const auto start = offset();
    const auto key = varint();
    if (key > std::numeric_limits<std::uint32_t>::max() || (key >> 3) == 0) {
        fail_at(start, "invalid protobuf field number");
    }
    if ((key & 7) > 5) {
        fail_at(start, "invalid protobuf wire type");
    }
    return {static_cast<std::uint32_t>(key >> 3), static_cast<ProtoWire>(key & 7), start};
}

std::uint64_t ProtoReader::varint() {
    const auto start = offset();
    std::uint64_t value = 0;
    for (unsigned index = 0; index < 10; ++index) {
        if (empty()) {
            fail_at(start, "truncated protobuf varint");
        }
        const auto byte = std::to_integer<std::uint8_t>(bytes_[position_++]);
        if (index == 9 && (byte & 0xfe) != 0) {
            fail_at(start, "overflowed protobuf varint");
        }
        value |= static_cast<std::uint64_t>(byte & 0x7f) << (index * 7);
        if ((byte & 0x80) == 0) {
            return value;
        }
    }
    fail_at(start, "overflowed protobuf varint");
}

std::int64_t ProtoReader::int64() {
    return std::bit_cast<std::int64_t>(varint());
}

std::int32_t ProtoReader::int32() {
    return std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(varint()));
}

std::uint32_t ProtoReader::fixed32() {
    const auto data = take(4);
    std::uint32_t value = 0;
    for (unsigned index = 0; index < 4; ++index) {
        value |= std::to_integer<std::uint32_t>(data[index]) << (index * 8);
    }
    return value;
}

std::uint64_t ProtoReader::fixed64() {
    const auto data = take(8);
    std::uint64_t value = 0;
    for (unsigned index = 0; index < 8; ++index) {
        value |= std::to_integer<std::uint64_t>(data[index]) << (index * 8);
    }
    return value;
}

float ProtoReader::float32() {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    return std::bit_cast<float>(fixed32());
}

std::span<const std::byte> ProtoReader::bytes() {
    const auto start = offset();
    const auto length = varint();
    if (length > remaining()) {
        fail_at(start, "truncated or overflowed protobuf length-delimited payload");
    }
    return take(static_cast<std::size_t>(length));
}

std::string ProtoReader::string() {
    const auto data = bytes();
    if (data.empty()) {
        return {};
    }
    return std::string(reinterpret_cast<const char*>(data.data()), data.size());
}

ProtoReader ProtoReader::submessage() {
    if (depth_ == max_depth) {
        fail_at(offset(), "protobuf nesting exceeds 64");
    }
    const auto data = bytes();
    return ProtoReader(data, offset() - data.size(), depth_ + 1);
}

void ProtoReader::require(const ProtoField& field, ProtoWire wire) const {
    if (field.wire != wire) {
        fail_at(field.offset, "incorrect wire type for protobuf field " +
                                  std::to_string(field.number));
    }
}

void ProtoReader::skip(const ProtoField& field) {
    skip(field, depth_);
}

[[noreturn]] void ProtoReader::fail_at(std::size_t offset, std::string_view message) {
    throw ProtoError(offset, message);
}

std::span<const std::byte> ProtoReader::take(std::size_t count) {
    if (count > remaining()) {
        fail_at(offset(), "truncated protobuf payload");
    }
    const auto result = bytes_.subspan(position_, count);
    position_ += count;
    return result;
}

void ProtoReader::skip(const ProtoField& field, unsigned depth) {
    switch (field.wire) {
    case ProtoWire::Varint:
        static_cast<void>(varint());
        return;
    case ProtoWire::Fixed64:
        static_cast<void>(take(8));
        return;
    case ProtoWire::Bytes:
        static_cast<void>(bytes());
        return;
    case ProtoWire::Fixed32:
        static_cast<void>(take(4));
        return;
    case ProtoWire::StartGroup:
        if (depth == max_depth) {
            fail_at(field.offset, "protobuf nesting exceeds 64");
        }
        while (!empty()) {
            const auto nested = next();
            if (nested.wire == ProtoWire::EndGroup) {
                if (nested.number != field.number) {
                    fail_at(nested.offset, "mismatched protobuf end-group field");
                }
                return;
            }
            skip(nested, depth + 1);
        }
        fail_at(field.offset, "unterminated protobuf group");
    case ProtoWire::EndGroup:
        fail_at(field.offset, "unmatched protobuf end-group field");
    }
    fail_at(field.offset, "invalid protobuf wire type");
}

}

namespace halide_onnx::compiler {
namespace {

using detail::ProtoError;
using detail::ProtoField;
using detail::ProtoReader;
using detail::ProtoWire;

void skip_message(ProtoReader reader) {
    while (!reader.empty()) {
        reader.skip(reader.next());
    }
}

template<class Append>
void read_ints(ProtoReader& reader, const ProtoField& field, Append append) {
    if (field.wire == ProtoWire::Bytes) {
        const auto bytes = reader.bytes();
        ProtoReader packed(bytes, reader.offset() - bytes.size());
        while (!packed.empty()) {
            append(packed.int64());
        }
    } else {
        reader.require(field, ProtoWire::Varint);
        append(reader.int64());
    }
}

void read_floats(ProtoReader& reader, const ProtoField& field, std::vector<float>& values) {
    if (field.wire == ProtoWire::Bytes) {
        const auto bytes = reader.bytes();
        const auto offset = reader.offset() - bytes.size();
        if (bytes.size() % 4 != 0) {
            ProtoReader::fail_at(offset, "packed FLOAT payload is not a multiple of four bytes");
        }
        ProtoReader packed(bytes, offset);
        while (!packed.empty()) {
            values.push_back(packed.float32());
        }
    } else {
        reader.require(field, ProtoWire::Fixed32);
        values.push_back(reader.float32());
    }
}

struct ParsedType {
    std::uint32_t kind = 0;
    TensorInfo tensor;
    bool element_seen = false;
    std::size_t kind_offset = 0;
};

std::optional<std::int64_t> parse_dimension(ProtoReader reader) {
    std::optional<std::int64_t> value;
    while (!reader.empty()) {
        const auto field = reader.next();
        switch (field.number) {
        case 1:
            reader.require(field, ProtoWire::Varint);
            value = reader.int64();
            break;
        case 2:
            reader.require(field, ProtoWire::Bytes);
            static_cast<void>(reader.bytes());
            value.reset();
            break;
        default:
            reader.skip(field);
            break;
        }
    }
    return value;
}

void merge_shape(ProtoReader reader, DeclaredShape& shape) {
    while (!reader.empty()) {
        const auto field = reader.next();
        if (field.number == 1) {
            reader.require(field, ProtoWire::Bytes);
            shape.push_back(parse_dimension(reader.submessage()));
        } else {
            reader.skip(field);
        }
    }
}

void merge_tensor_type(ProtoReader reader, ParsedType& type) {
    while (!reader.empty()) {
        const auto field = reader.next();
        switch (field.number) {
        case 1:
            reader.require(field, ProtoWire::Varint);
            type.tensor.element_type = reader.int32();
            type.element_seen = true;
            break;
        case 2:
            reader.require(field, ProtoWire::Bytes);
            if (!type.tensor.declared_shape) {
                type.tensor.declared_shape.emplace();
            }
            merge_shape(reader.submessage(), *type.tensor.declared_shape);
            break;
        default:
            reader.skip(field);
            break;
        }
    }
}

void merge_type(ProtoReader reader, ParsedType& type);

void inspect_non_tensor_type(ProtoReader reader, std::uint32_t kind) {
    while (!reader.empty()) {
        const auto field = reader.next();
        if (((kind == 4 || kind == 9) && field.number == 1) ||
            (kind == 5 && field.number == 2)) {
            reader.require(field, ProtoWire::Bytes);
            ParsedType nested;
            merge_type(reader.submessage(), nested);
        } else if (kind == 5 && field.number == 1) {
            reader.require(field, ProtoWire::Varint);
            static_cast<void>(reader.int32());
        } else if (kind == 7 && (field.number == 1 || field.number == 2)) {
            reader.require(field, ProtoWire::Bytes);
            static_cast<void>(reader.bytes());
        } else {
            reader.skip(field);
        }
    }
}

void merge_type(ProtoReader reader, ParsedType& type) {
    while (!reader.empty()) {
        const auto field = reader.next();
        switch (field.number) {
        case 1:
        case 4:
        case 5:
        case 7:
        case 8:
        case 9:
            reader.require(field, ProtoWire::Bytes);
            if (type.kind != field.number) {
                type.tensor = {};
                type.element_seen = false;
            }
            type.kind = field.number;
            type.kind_offset = field.offset;
            if (field.number == 1 || field.number == 8) {
                merge_tensor_type(reader.submessage(), type);
            } else {
                inspect_non_tensor_type(reader.submessage(), field.number);
            }
            break;
        default:
            reader.skip(field);
            break;
        }
    }
}

struct ValueDeclaration {
    std::string name;
    TensorInfo tensor;
    std::size_t offset;
};

ValueDeclaration parse_value_info(ProtoReader reader) {
    const auto start = reader.offset();
    std::string name;
    ParsedType type;
    while (!reader.empty()) {
        const auto field = reader.next();
        switch (field.number) {
        case 1:
            reader.require(field, ProtoWire::Bytes);
            name = reader.string();
            break;
        case 2:
            reader.require(field, ProtoWire::Bytes);
            merge_type(reader.submessage(), type);
            break;
        default:
            reader.skip(field);
            break;
        }
    }
    if (name.empty()) {
        ProtoReader::fail_at(start, "ValueInfoProto has no nonempty tensor name");
    }
    if (type.kind != 0 && type.kind != 1) {
        ProtoReader::fail_at(type.kind_offset, "tensor '" + name + "' has an unsupported non-tensor type");
    }
    if (type.element_seen && type.tensor.element_type <= 0) {
        ProtoReader::fail_at(type.kind_offset, "tensor '" + name + "' has an invalid element type");
    }
    return {std::move(name), std::move(type.tensor), start};
}

void require_static_input(const ValueDeclaration& input) {
    const auto prefix = "runtime graph input '" + input.name + "': ";
    if (input.tensor.element_type != 1) {
        ProtoReader::fail_at(input.offset, prefix + "must declare FLOAT element type");
    }
    if (!input.tensor.declared_shape) {
        ProtoReader::fail_at(input.offset, prefix + "shape must be fully concrete");
    }
    const auto& shape = *input.tensor.declared_shape;
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        if (!shape[axis]) {
            ProtoReader::fail_at(input.offset, prefix + "dynamic dimension " +
                                                   std::to_string(axis) + " is unsupported");
        }
    }
}

void merge_declaration(Graph& graph, ValueDeclaration declaration) {
    auto found = graph.tensors.find(declaration.name);
    if (found == graph.tensors.end()) {
        graph.tensors.emplace(std::move(declaration.name), std::move(declaration.tensor));
        return;
    }
    auto& target = found->second;
    auto& incoming = declaration.tensor;
    const auto conflict = [&](std::string_view reason) {
        ProtoReader::fail_at(declaration.offset, "conflicting declarations of tensor '" +
                                                    declaration.name + "': " + std::string(reason));
    };
    if (incoming.element_type != 0) {
        if (target.element_type != 0 && target.element_type != incoming.element_type) {
            conflict("element types disagree");
        }
        target.element_type = incoming.element_type;
    }
    if (!incoming.declared_shape) {
        return;
    }
    if (!target.declared_shape) {
        target.declared_shape = std::move(incoming.declared_shape);
        return;
    }
    auto& shape = *target.declared_shape;
    const auto& other = *incoming.declared_shape;
    if (shape.size() != other.size()) {
        conflict("ranks disagree");
    }
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        if (shape[axis] && other[axis] && *shape[axis] != *other[axis]) {
            conflict("concrete dimensions disagree at axis " + std::to_string(axis));
        }
        if (!shape[axis]) {
            shape[axis] = other[axis];
        }
    }
}

struct NamedAttribute {
    std::string name;
    Attribute value;
    std::size_t offset;
};

Initializer parse_tensor(ProtoReader reader, bool require_name);

NamedAttribute parse_attribute(ProtoReader reader) {
    const auto start = reader.offset();
    std::string name;
    std::optional<std::int32_t> type;
    float scalar_float = 0;
    std::int64_t scalar_int = 0;
    std::string scalar_string;
    std::vector<float> floats;
    std::vector<std::int64_t> ints;
    std::vector<std::string> strings;
    std::optional<Initializer> tensor_value;
    unsigned payloads = 0;
    std::optional<std::size_t> unsupported_offset;
    std::string_view unsupported;
    while (!reader.empty()) {
        const auto field = reader.next();
        switch (field.number) {
        case 1:
            reader.require(field, ProtoWire::Bytes);
            name = reader.string();
            break;
        case 2:
            reader.require(field, ProtoWire::Fixed32);
            scalar_float = reader.float32();
            payloads |= 1;
            break;
        case 3:
            reader.require(field, ProtoWire::Varint);
            scalar_int = reader.int64();
            payloads |= 2;
            break;
        case 4:
            reader.require(field, ProtoWire::Bytes);
            scalar_string = reader.string();
            payloads |= 4;
            break;
        case 5:
            reader.require(field, ProtoWire::Bytes);
            tensor_value = parse_tensor(reader.submessage(), false);
            payloads |= 64;
            break;
        case 7:
            read_floats(reader, field, floats);
            payloads |= 8;
            break;
        case 8:
            read_ints(reader, field, [&](std::int64_t value) { ints.push_back(value); });
            payloads |= 16;
            break;
        case 9:
            reader.require(field, ProtoWire::Bytes);
            strings.push_back(reader.string());
            payloads |= 32;
            break;
        case 20:
            reader.require(field, ProtoWire::Varint);
            type = reader.int32();
            break;
        case 21:
            reader.require(field, ProtoWire::Bytes);
            static_cast<void>(reader.bytes());
            unsupported_offset = field.offset;
            unsupported = "ref_attr_name is unsupported";
            break;
        case 6:
        case 10:
        case 11:
        case 14:
        case 15:
        case 22:
        case 23:
            reader.require(field, ProtoWire::Bytes);
            skip_message(reader.submessage());
            unsupported_offset = field.offset;
            unsupported = "graph, sparse-tensor and type-valued attributes are unsupported";
            break;
        default:
            reader.skip(field);
            break;
        }
    }
    const auto prefix = "attribute '" + name + "': ";
    if (name.empty()) {
        ProtoReader::fail_at(start, "AttributeProto has no nonempty name");
    }
    if (unsupported_offset) {
        ProtoReader::fail_at(*unsupported_offset, prefix + std::string(unsupported));
    }
    if (!type) {
        ProtoReader::fail_at(start, prefix + "missing type discriminator");
    }
    unsigned expected = 0;
    switch (*type) {
    case 1: expected = 1; break;
    case 2: expected = 2; break;
    case 3: expected = 4; break;
    case 4: expected = 64; break;
    case 6: expected = 8; break;
    case 7: expected = 16; break;
    case 8: expected = 32; break;
    default:
        ProtoReader::fail_at(start, prefix + "unsupported type discriminator " + std::to_string(*type));
    }
    if ((payloads & ~expected) != 0) {
        ProtoReader::fail_at(start, prefix + "payload fields conflict with its type discriminator");
    }
    if ((expected <= 4 || expected == 64) && (payloads & expected) == 0) {
        ProtoReader::fail_at(start, prefix + "missing scalar payload");
    }
    switch (*type) {
    case 1: return {std::move(name), scalar_float, start};
    case 2: return {std::move(name), scalar_int, start};
    case 3: return {std::move(name), std::move(scalar_string), start};
    case 4: return {std::move(name), std::move(*tensor_value), start};
    case 6: return {std::move(name), std::move(floats), start};
    case 7: return {std::move(name), std::move(ints), start};
    case 8: return {std::move(name), std::move(strings), start};
    }
    ProtoReader::fail_at(start, prefix + "unsupported type discriminator");
}

Initializer parse_tensor(ProtoReader reader, bool require_name) {
    const auto start = reader.offset();
    Initializer initializer;
    std::optional<std::int32_t> data_type;
    std::int32_t data_location = 0;
    std::vector<float> floats;
    std::vector<std::int64_t> ints;
    std::span<const std::byte> raw;
    std::size_t raw_offset = start;
    bool raw_seen = false;
    bool floats_seen = false;
    bool ints_seen = false;
    bool other_payload_seen = false;
    std::optional<std::size_t> unsupported_offset;
    std::string_view unsupported;
    while (!reader.empty()) {
        const auto field = reader.next();
        switch (field.number) {
        case 1:
            read_ints(reader, field, [&](std::int64_t value) {
                if (value < 0 || value > std::numeric_limits<std::int32_t>::max()) {
                    ProtoReader::fail_at(field.offset, "initializer dimension is outside the nonnegative int32 range");
                }
                initializer.shape.push_back(static_cast<std::int32_t>(value));
            });
            break;
        case 2:
            reader.require(field, ProtoWire::Varint);
            data_type = reader.int32();
            break;
        case 4:
            read_floats(reader, field, floats);
            floats_seen = true;
            break;
        case 7:
            read_ints(reader, field, [&](std::int64_t value) { ints.push_back(value); });
            ints_seen = true;
            break;
        case 8:
            reader.require(field, ProtoWire::Bytes);
            initializer.name = reader.string();
            break;
        case 9:
            reader.require(field, ProtoWire::Bytes);
            raw = reader.bytes();
            raw_offset = reader.offset() - raw.size();
            raw_seen = true;
            break;
        case 14:
            reader.require(field, ProtoWire::Varint);
            data_location = reader.int32();
            break;
        case 3:
        case 13:
            reader.require(field, ProtoWire::Bytes);
            skip_message(reader.submessage());
            unsupported_offset = field.offset;
            unsupported = field.number == 3 ? "segmented initializers are unsupported" :
                                               "external_data initializers are unsupported";
            break;
        case 5:
        case 11:
            if (field.wire != ProtoWire::Varint) {
                reader.require(field, ProtoWire::Bytes);
            }
            reader.skip(field);
            other_payload_seen = true;
            break;
        case 6:
            reader.require(field, ProtoWire::Bytes);
            reader.skip(field);
            other_payload_seen = true;
            break;
        case 10:
            if (field.wire != ProtoWire::Fixed64) {
                reader.require(field, ProtoWire::Bytes);
            }
            reader.skip(field);
            other_payload_seen = true;
            break;
        default:
            reader.skip(field);
            break;
        }
    }
    const auto prefix = require_name ? ("initializer '" + initializer.name + "': ") : std::string("tensor attribute: ");
    if (require_name && initializer.name.empty()) {
        ProtoReader::fail_at(start, "TensorProto initializer has no nonempty name");
    }
    if (unsupported_offset) {
        ProtoReader::fail_at(*unsupported_offset, prefix + std::string(unsupported));
    }
    if (data_location != 0) {
        ProtoReader::fail_at(start, prefix + "external or unknown data_location is unsupported");
    }
    if (!data_type || (*data_type != 1 && *data_type != 7)) {
        ProtoReader::fail_at(start, prefix + "only FLOAT and INT64 storage is supported");
    }
    if (other_payload_seen || (*data_type == 1 && ints_seen) || (*data_type == 7 && floats_seen)) {
        ProtoReader::fail_at(start, prefix + "typed payload does not match data_type");
    }
    if (raw_seen && (floats_seen || ints_seen)) {
        ProtoReader::fail_at(start, prefix + "raw_data conflicts with typed payload encoding");
    }
    std::size_t count;
    try {
        count = checked_element_count(initializer.shape, prefix, true);
    } catch (const std::exception& error) {
        ProtoReader::fail_at(start, error.what());
    }
    if (raw_seen) {
        const std::size_t element_bytes = *data_type == 1 ? 4 : 8;
        if (raw.size() % element_bytes != 0 || raw.size() / element_bytes != count) {
            ProtoReader::fail_at(raw_offset, prefix + "raw_data byte count disagrees with dimensions");
        }
        ProtoReader values(raw, raw_offset);
        if (*data_type == 1) {
            floats.reserve(count);
            while (!values.empty()) {
                floats.push_back(values.float32());
            }
        } else {
            ints.reserve(count);
            while (!values.empty()) {
                ints.push_back(std::bit_cast<std::int64_t>(values.fixed64()));
            }
        }
    }
    if (*data_type == 1) {
        if (floats.size() != count) {
            ProtoReader::fail_at(start, prefix + "FLOAT element count disagrees with dimensions");
        }
        initializer.values = std::move(floats);
    } else {
        if (ints.size() != count) {
            ProtoReader::fail_at(start, prefix + "INT64 element count disagrees with dimensions");
        }
        initializer.values = std::move(ints);
    }
    return initializer;
}

Initializer parse_initializer(ProtoReader reader) {
    return parse_tensor(reader, true);
}

std::string node_prefix(const Node& node) {
    return "node " + std::to_string(node.index) + " '" + node.name + "' (" + node.op_type +
           ", opset " + std::to_string(node.opset) + "): ";
}

Node parse_node(ProtoReader reader, std::size_t index, std::int64_t opset) {
    Node node;
    node.index = index;
    node.opset = opset;
    std::vector<ProtoReader> attributes;
    std::string overload;
    std::size_t overload_offset = reader.offset();
    std::optional<std::size_t> configuration_offset;
    while (!reader.empty()) {
        const auto field = reader.next();
        switch (field.number) {
        case 1:
            reader.require(field, ProtoWire::Bytes);
            node.inputs.push_back(reader.string());
            break;
        case 2:
            reader.require(field, ProtoWire::Bytes);
            node.outputs.push_back(reader.string());
            break;
        case 3:
            reader.require(field, ProtoWire::Bytes);
            node.name = reader.string();
            break;
        case 4:
            reader.require(field, ProtoWire::Bytes);
            node.op_type = reader.string();
            break;
        case 5:
            reader.require(field, ProtoWire::Bytes);
            attributes.push_back(reader.submessage());
            break;
        case 7:
            reader.require(field, ProtoWire::Bytes);
            node.domain = reader.string();
            break;
        case 8:
            reader.require(field, ProtoWire::Bytes);
            overload = reader.string();
            overload_offset = field.offset;
            break;
        case 10:
            reader.require(field, ProtoWire::Bytes);
            skip_message(reader.submessage());
            configuration_offset = field.offset;
            break;
        default:
            reader.skip(field);
            break;
        }
    }
    if (!overload.empty()) {
        ProtoReader::fail_at(overload_offset, node_prefix(node) + "nonempty function overload is unsupported");
    }
    if (configuration_offset) {
        ProtoReader::fail_at(*configuration_offset, node_prefix(node) + "multi-device configuration is unsupported");
    }
    for (auto attribute_reader : attributes) {
        try {
            auto attribute = parse_attribute(attribute_reader);
            const auto [position, inserted] = node.attributes.emplace(std::move(attribute.name),
                                                                      std::move(attribute.value));
            if (!inserted) {
                ProtoReader::fail_at(attribute.offset, "duplicate attribute '" + position->first + "'");
            }
        } catch (const ProtoError& error) {
            ProtoReader::fail_at(error.offset(), node_prefix(node) + error.what());
        }
    }
    return node;
}

void merge_graph(ProtoReader reader, Graph& graph, std::vector<ValueDeclaration>& inputs) {
    while (!reader.empty()) {
        const auto field = reader.next();
        switch (field.number) {
        case 1:
            reader.require(field, ProtoWire::Bytes);
            graph.nodes.push_back(parse_node(reader.submessage(), graph.nodes.size(), graph.opset));
            break;
        case 2:
            reader.require(field, ProtoWire::Bytes);
            graph.name = reader.string();
            break;
        case 5:
            reader.require(field, ProtoWire::Bytes);
            graph.initializers.push_back(parse_initializer(reader.submessage()));
            break;
        case 11:
        case 12:
        case 13: {
            reader.require(field, ProtoWire::Bytes);
            auto declaration = parse_value_info(reader.submessage());
            if (field.number == 11) {
                graph.inputs.push_back(declaration.name);
                inputs.push_back(std::move(declaration));
            } else {
                if (field.number == 12) {
                    graph.outputs.push_back(declaration.name);
                }
                merge_declaration(graph, std::move(declaration));
            }
            break;
        }
        case 15:
            reader.require(field, ProtoWire::Bytes);
            static_cast<void>(reader.bytes());
            ProtoReader::fail_at(field.offset, "sparse_initializer is unsupported");
        default:
            reader.skip(field);
            break;
        }
    }
}

struct OpsetImport {
    std::string domain;
    std::int64_t version;
};

OpsetImport parse_opset(ProtoReader reader) {
    const auto start = reader.offset();
    std::string domain;
    std::optional<std::int64_t> version;
    while (!reader.empty()) {
        const auto field = reader.next();
        if (field.number == 1) {
            reader.require(field, ProtoWire::Bytes);
            domain = reader.string();
        } else if (field.number == 2) {
            reader.require(field, ProtoWire::Varint);
            version = reader.int64();
        } else {
            reader.skip(field);
        }
    }
    if (!version) {
        ProtoReader::fail_at(start, "opset_import has no version");
    }
    return {std::move(domain), *version};
}

Graph parse_model(std::span<const std::byte> bytes, const std::filesystem::path& source) {
    ProtoReader reader(bytes);
    std::optional<std::int64_t> ir_version;
    std::size_t ir_offset = 0;
    std::optional<std::int64_t> default_opset;
    std::size_t opset_offset = 0;
    std::vector<ProtoReader> graphs;
    while (!reader.empty()) {
        const auto field = reader.next();
        switch (field.number) {
        case 1:
            reader.require(field, ProtoWire::Varint);
            ir_version = reader.int64();
            ir_offset = field.offset;
            break;
        case 7:
            reader.require(field, ProtoWire::Bytes);
            graphs.push_back(reader.submessage());
            break;
        case 8: {
            reader.require(field, ProtoWire::Bytes);
            auto imported = parse_opset(reader.submessage());
            if (imported.domain.empty()) {
                if (default_opset) {
                    ProtoReader::fail_at(field.offset, "duplicate default-domain opset_import");
                }
                default_opset = imported.version;
                opset_offset = field.offset;
            }
            break;
        }
        case 25:
        case 26:
            reader.require(field, ProtoWire::Bytes);
            static_cast<void>(reader.bytes());
            ProtoReader::fail_at(field.offset, field.number == 25 ?
                "model-local functions are unsupported" : "multi-device configuration is unsupported");
        default:
            reader.skip(field);
            break;
        }
    }
    if (!ir_version || *ir_version < 3 || *ir_version > 14) {
        ProtoReader::fail_at(ir_offset, "an explicit IR version in the range 3 through 14 is required");
    }
    if (!default_opset || *default_opset < 11 || *default_opset > 28) {
        ProtoReader::fail_at(opset_offset, "one explicit default-domain opset in the range 11 through 28 is required");
    }
    if (graphs.empty()) {
        ProtoReader::fail_at(0, "ModelProto has no graph");
    }
    Graph graph;
    graph.source = source;
    graph.ir_version = *ir_version;
    graph.opset = *default_opset;
    std::vector<ValueDeclaration> inputs;
    for (auto graph_reader : graphs) {
        merge_graph(graph_reader, graph, inputs);
    }
    for (auto& input : inputs) {
        const bool fixed = std::any_of(graph.initializers.begin(), graph.initializers.end(),
                                       [&](const Initializer& initializer) {
                                           return initializer.name == input.name;
                                       });
        if (!fixed) {
            require_static_input(input);
        }
        merge_declaration(graph, std::move(input));
    }
    try {
        validate_graph(graph);
    } catch (const std::exception& error) {
        ProtoReader::fail_at(graphs.front().offset(), error.what());
    }
    return graph;
}

}

Graph load_model(const std::filesystem::path& path) {
    try {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) {
            ProtoReader::fail_at(0, "unable to open model file for reading");
        }
        const auto length = static_cast<std::streamoff>(file.tellg());
        if (length < 0) {
            ProtoReader::fail_at(0, "unable to determine model file length");
        }
        if (length == 0) {
            ProtoReader::fail_at(0, "model file is empty");
        }
        const auto unsigned_length = static_cast<std::uintmax_t>(length);
        if (unsigned_length > std::numeric_limits<std::size_t>::max() ||
            unsigned_length > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
            ProtoReader::fail_at(0, "model file is too large to read");
        }
        const auto size = static_cast<std::size_t>(unsigned_length);
        auto storage = std::make_unique_for_overwrite<std::byte[]>(size);
        file.seekg(0, std::ios::beg);
        if (!file) {
            ProtoReader::fail_at(0, "unable to seek to the start of model file");
        }
        file.read(reinterpret_cast<char*>(storage.get()), static_cast<std::streamsize>(size));
        if (!file || static_cast<std::size_t>(file.gcount()) != size) {
            ProtoReader::fail_at(static_cast<std::size_t>(file.gcount()), "unable to read the complete model file");
        }
        const std::span<const std::byte> bytes(storage.get(), size);
        auto graph = parse_model(bytes, path);
        graph.model_sha256 = halide_onnx::detail::sha256(bytes);
        return graph;
    } catch (const ProtoError& error) {
        throw std::runtime_error("ONNX model '" + path.string() + "' at byte offset " +
                                 std::to_string(error.offset()) + ": " + error.what());
    } catch (const std::exception& error) {
        throw std::runtime_error("ONNX model '" + path.string() + "' at byte offset 0: " + error.what());
    }
}

}
