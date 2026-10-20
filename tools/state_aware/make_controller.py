import os
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

rng = np.random.default_rng(1234)

def param(name, shape, scale):
    return numpy_helper.from_array((rng.standard_normal(shape).astype(np.float32) * scale).astype(np.float32), name)

nodes = []
inits = []
def conv(name, cin, cout, k, sname):
    w = param(name + "_w", (cout, cin, k, k), np.sqrt(2.0 / (cin * k * k)))
    b = numpy_helper.from_array(np.zeros((cout,), np.float32), name + "_b")
    inits.extend([w, b])
    nodes.append(helper.make_node("Conv", [sname, name + "_w", name + "_b"], [name], kernel_shape=[k, k], pads=[1, 1, 1, 1]))
    return name

c1 = conv("c1", 16, 24, 3, "features")
nodes.append(helper.make_node("Relu", [c1], ["r1"]))
c2 = conv("c2", 24, 24, 3, "r1")
nodes.append(helper.make_node("Relu", [c2], ["r2"]))
w = param("c3_w", (2, 24, 1, 1), np.sqrt(2.0 / 24.0))
b = numpy_helper.from_array(np.zeros((2,), np.float32), "c3_b")
inits += [w, b]
nodes.append(helper.make_node("Conv", ["r2", "c3_w", "c3_b"], ["logits"], kernel_shape=[1, 1], pads=[0, 0, 0, 0]))
nodes.append(helper.make_node("Sigmoid", ["logits"], ["control"]))
graph = helper.make_graph(nodes, "controller",
    [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 16, 68, 120])],
    [helper.make_tensor_value_info("control", TensorProto.FLOAT, [1, 2, 68, 120])], inits)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=6)
onnx.checker.check_model(model)
os.makedirs(os.path.dirname(os.path.abspath("G:/state-aware/models/controller_fixed.onnx")), exist_ok=True)
onnx.save(model, "G:/state-aware/models/controller_fixed.onnx")
print("wrote G:/state-aware/models/controller_fixed.onnx")
np.savez("G:/state-aware/models/controller_fixed.npz", **{i.name: numpy_helper.to_array(i) for i in inits})
