import ctypes
import hashlib
import os
import threading
import uuid
from ctypes import wintypes


class Overlapped(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_size_t), ("internal_high", ctypes.c_size_t),
                ("offset", wintypes.DWORD), ("offset_high", wintypes.DWORD), ("event", wintypes.HANDLE)]


class P010HashStream:
    def __init__(self):
        self.path = rf"\\.\pipe\sd-rc-{os.getpid()}-{uuid.uuid4().hex}"
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.CreateNamedPipeW.argtypes = [wintypes.LPCWSTR] + [wintypes.DWORD] * 6 + [ctypes.c_void_p]
        self.api.CreateNamedPipeW.restype = wintypes.HANDLE
        self.api.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        self.api.CreateEventW.restype = wintypes.HANDLE
        self.api.ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.POINTER(Overlapped)]
        self.api.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(Overlapped)]
        self.api.GetOverlappedResult.argtypes = [wintypes.HANDLE, ctypes.POINTER(Overlapped), ctypes.POINTER(wintypes.DWORD), wintypes.BOOL]
        self.api.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
        self.api.ResetEvent.argtypes = [wintypes.HANDLE]
        self.api.CloseHandle.argtypes = [wintypes.HANDLE]
        self.pipe = self.api.CreateNamedPipeW(self.path, 1 | 0x40000000, 8, 1, 0, 1024**2, 0, None)
        if self.pipe == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        self.event = self.api.CreateEventW(None, True, False, None)
        if not self.event:
            self.api.CloseHandle(self.pipe)
            raise ctypes.WinError(ctypes.get_last_error())
        self.hash = hashlib.sha256()
        self.bytes = 0
        self.error = None
        self.cancelled = False
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self.consume, daemon=True)
        self.thread.start()
        if not self.ready.wait(5):
            self.close()
            raise RuntimeError("native P010 stream startup failed")

    def complete(self, success, operation, count, connecting=False):
        if success:
            return True
        error = ctypes.get_last_error()
        if connecting and error == 535:
            return True
        if error == 997:
            if self.api.GetOverlappedResult(self.pipe, ctypes.byref(operation), ctypes.byref(count), True):
                return True
            error = ctypes.get_last_error()
        if not connecting and error == 109:
            return False
        raise ctypes.WinError(error)

    def consume(self):
        try:
            count = wintypes.DWORD()
            operation = Overlapped(event=self.event)
            connected = self.api.ConnectNamedPipe(self.pipe, ctypes.byref(operation))
            self.ready.set()
            self.complete(connected, operation, count, True)
            buffer = ctypes.create_string_buffer(1024**2)
            view = memoryview(buffer).cast("B")
            while not self.cancelled:
                self.api.ResetEvent(self.event)
                operation = Overlapped(event=self.event)
                count.value = 0
                if not self.complete(self.api.ReadFile(self.pipe, buffer, len(buffer), ctypes.byref(count), ctypes.byref(operation)), operation, count):
                    break
                self.hash.update(view[:count.value])
                self.bytes += count.value
        except BaseException as error:
            if not self.cancelled:
                self.error = error
        finally:
            self.ready.set()

    def finish(self, expected_bytes):
        self.thread.join(5)
        if self.thread.is_alive():
            raise RuntimeError("native P010 stream did not close")
        if self.error:
            raise self.error
        if self.bytes != expected_bytes:
            raise ValueError(f"native P010 stream coverage mismatch: {self.bytes} != {expected_bytes}")
        return {"bytes": self.bytes, "sha256": self.hash.hexdigest()}

    def close(self):
        self.cancelled = True
        self.api.CancelIoEx(self.pipe, None)
        self.thread.join(5)
        self.api.CloseHandle(self.pipe)
        self.api.CloseHandle(self.event)
        if self.thread.is_alive():
            raise RuntimeError("native P010 stream cancellation failed")

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()
