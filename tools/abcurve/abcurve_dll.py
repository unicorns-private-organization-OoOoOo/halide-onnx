"""ctypes binding for abcurve.dll (include/halide_onnx/abcurve.h), shared by the abcurve tools."""
import ctypes as C
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DLL = ROOT / "build" / "bin" / "abcurve.dll"
# (name, abcurve_model); the ONNX files are models/abcurve/<name>.onnx.
MODELS = [("hazard", 0), ("brake", 1), ("choice_split", 2), ("motor", 3)]
CPU, CUDA = 0, 1


class _Info(C.Structure):
    _fields_ = [("name", C.c_char_p), ("shape", C.POINTER(C.c_int32)), ("rank", C.c_size_t),
                ("element_count", C.c_size_t)]


def load(path=DEFAULT_DLL):
    dll = C.CDLL(str(path))
    dll.abcurve_open.argtypes = [C.c_int, C.c_int, C.POINTER(C.c_void_p)]
    dll.abcurve_close.argtypes = [C.c_void_p]
    dll.abcurve_input_count.argtypes = dll.abcurve_output_count.argtypes = [C.c_void_p]
    dll.abcurve_input_count.restype = dll.abcurve_output_count.restype = C.c_size_t
    dll.abcurve_input_info.argtypes = dll.abcurve_output_info.argtypes = [C.c_void_p, C.c_size_t, C.POINTER(_Info)]
    dll.abcurve_run.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t, C.c_void_p]
    dll.abcurve_last_error.restype = C.c_char_p
    return dll


class Session:
    """One abcurve session; inputs/outputs are [(name, shape)] in the DLL's order."""

    def __init__(self, dll, model, backend):
        self.dll = dll
        self.handle = C.c_void_p()
        if dll.abcurve_open(model, backend, C.byref(self.handle)) != 0:
            raise RuntimeError(dll.abcurve_last_error().decode())
        self.inputs = [self._info(dll.abcurve_input_info, i) for i in range(dll.abcurve_input_count(self.handle))]
        self.outputs = [self._info(dll.abcurve_output_info, i) for i in range(dll.abcurve_output_count(self.handle))]

    def _info(self, query, index):
        info = _Info()
        if query(self.handle, index, C.byref(info)) != 0:
            raise RuntimeError(self.dll.abcurve_last_error().decode())
        return info.name.decode(), tuple(info.shape[axis] for axis in range(info.rank))

    def run(self, feeds):
        """feeds: {input name: array}; returns the outputs as float32 arrays in the DLL's order."""
        inputs = [np.ascontiguousarray(feeds[name], dtype=np.float32) for name, _ in self.inputs]
        outputs = [np.empty(shape, dtype=np.float32) for _, shape in self.outputs]
        input_pointers = (C.c_void_p * len(inputs))(*[array.ctypes.data for array in inputs])
        output_pointers = (C.c_void_p * len(outputs))(*[array.ctypes.data for array in outputs])
        if self.dll.abcurve_run(self.handle, input_pointers, len(inputs), output_pointers, len(outputs), None) != 0:
            raise RuntimeError(self.dll.abcurve_last_error().decode())
        return outputs

    def close(self):
        self.dll.abcurve_close(self.handle)
