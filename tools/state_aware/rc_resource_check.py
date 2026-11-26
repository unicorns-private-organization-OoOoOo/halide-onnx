import argparse
import ctypes
import json
import shutil
import statistics
import subprocess
import time
from ctypes import wintypes
from pathlib import Path

import rc_calibrate as C
from rc_p010_stream import P010HashStream

MODES = ("legacy", "rc_analysis", "rc_cq16", "rc_reference", "rc_delivery", "rc_control")


class Memory(ctypes.Structure):
    _fields_=[("cb",wintypes.DWORD),("faults",wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in
        ("peak_working_set","working_set","peak_paged","paged","peak_nonpaged","nonpaged","pagefile","peak_pagefile","private")]


class SystemMemory(ctypes.Structure):
    _fields_=[("length",wintypes.DWORD),("load",wintypes.DWORD)]+[(name,ctypes.c_ulonglong) for name in
        ("total","available","page_total","page_available","virtual_total","virtual_available","extended")]


class CounterNumber(ctypes.Union):
    _fields_ = [("large", ctypes.c_longlong), ("real", ctypes.c_double)]


class CounterValue(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("number", CounterNumber)]


class CounterItem(ctypes.Structure):
    _fields_ = [("name", wintypes.LPWSTR), ("value", CounterValue)]


class GpuMemory:
    def __init__(self):
        self.api = ctypes.WinDLL("pdh.dll")
        self.api.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)]
        self.api.PdhAddEnglishCounterW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)]
        self.api.PdhCollectQueryData.argtypes = [wintypes.HANDLE]
        self.api.PdhGetFormattedCounterArrayW.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                                        ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        self.api.PdhCloseQuery.argtypes = [wintypes.HANDLE]
        for name in ("PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhCollectQueryData", "PdhGetFormattedCounterArrayW", "PdhCloseQuery"):
            getattr(self.api, name).restype = wintypes.DWORD
        self.query = wintypes.HANDLE()
        self.counters = {}
        self.check(self.api.PdhOpenQueryW(None, 0, ctypes.byref(self.query)))
        try:
            for name in ("Dedicated Usage", "Shared Usage", "Total Committed"):
                handle = wintypes.HANDLE()
                self.check(self.api.PdhAddEnglishCounterW(self.query, rf"\GPU Process Memory(*)\{name}", 0, ctypes.byref(handle)))
                self.counters[name] = handle
        except BaseException:
            self.close()
            raise

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"GPU memory counter failed: 0x{status:08x}")

    def sample(self, pid):
        self.check(self.api.PdhCollectQueryData(self.query))
        result = {}
        for name, handle in self.counters.items():
            size, count = wintypes.DWORD(), wintypes.DWORD()
            status = self.api.PdhGetFormattedCounterArrayW(handle, 0x400, ctypes.byref(size), ctypes.byref(count), None)
            if status != 0x800007D2:
                self.check(status)
            if not size.value:
                continue
            data = ctypes.create_string_buffer(size.value)
            self.check(self.api.PdhGetFormattedCounterArrayW(handle, 0x400, ctypes.byref(size), ctypes.byref(count), data))
            items = ctypes.cast(data, ctypes.POINTER(CounterItem))
            values = [items[i].value.number.large for i in range(count.value)
                      if items[i].name.startswith(f"pid_{pid}_") and items[i].value.status in (0, 1)]
            if values:
                result[name] = sum(values)
        return result

    def close(self):
        if self.query:
            self.api.PdhCloseQuery(self.query)
            self.query = wintypes.HANDLE()


def run(command,log):
    memory = Memory()
    memory.cb = ctypes.sizeof(memory)
    process_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    process_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(Memory), wintypes.DWORD]
    peak_private = peak_working = gpu_samples = 0
    gpu_peaks = {}
    monitor = GpuMemory()
    started = time.perf_counter()
    try:
        with log.open("w") as output:
            process = subprocess.Popen(list(map(str,command)), stdout=output, stderr=subprocess.STDOUT,
                                       creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            try:
                while process.poll() is None:
                    if process_memory(wintypes.HANDLE(int(process._handle)), ctypes.byref(memory), memory.cb):
                        peak_private = max(peak_private, memory.private)
                        peak_working = max(peak_working, memory.peak_working_set)
                    values = monitor.sample(process.pid)
                    if len(values) == 3:
                        gpu_samples += 1
                        for name, value in values.items():
                            gpu_peaks[name] = max(gpu_peaks.get(name, 0), value)
                    if time.perf_counter()-started > 180:
                        raise TimeoutError("resource workload exceeded180seconds")
                    time.sleep(.1)
            finally:
                if process.poll() is None:
                    process.terminate()
                process.wait()
    finally:
        monitor.close()
    if process.returncode:
        raise RuntimeError(log.read_text())
    if not peak_private or not peak_working or gpu_samples < 3:
        raise RuntimeError("insufficient host/device memory observations")
    metrics = next(json.loads(line) for line in reversed(log.read_text().splitlines()) if line.startswith("{"))
    return {"native": metrics, "process_seconds": time.perf_counter()-started,
            "sampled_peak_private_bytes": peak_private, "peak_working_set_bytes": peak_working,
            "sampled_gpu_peak_bytes": gpu_peaks, "gpu_samples": gpu_samples}


def options(mode, plan, prefix):
    if mode == "rc_analysis":
        return ["--rc-observe", prefix]
    planned = [] if mode == "legacy" else ["--rc-plan", plan, "--rc-observe", prefix]
    return ["--ptw-strength", .25, *planned, *(["--rc-reference-delivery"] if mode in ("rc_reference", "rc_delivery", "rc_control") else []),
            *(["--rc-guard-control", .5] if mode == "rc_control" else [])]


def measure(mode, command, log, size):
    if mode not in ("rc_delivery", "rc_control"):
        return run(command, log)
    with P010HashStream() as stream:
        record = run(command + ["--dump-p010", stream.path], log)
        return {**record, "packed": stream.finish(size)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["legacy", "rc_cq16", "rc_reference"])
    args = parser.parse_args()
    root = C.ROOT / "cmake-build-director/rc-v1/phase2"
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("use a fresh resource evidence directory")
    manifest = json.loads((root / "manifest.json").read_text())
    source = next(s for s in manifest["sources"] if s["name"] == "minecraft")
    analysis = C.rows(root / "minecraft/analysis")
    if [r["frame"] for r in analysis if r["cut"]] != [0] or any(r["flash"] for r in analysis):
        raise RuntimeError("resource comparison requires the pinned single-shot no-flash window")
    plan = root / "minecraft/reference.plan"
    height = 2*round(source["crop"][1]*1920/source["crop"][0]/2)
    profile = {"schema": "rc-resources/4", "scope": "native fixed-control characterization; no trained model",
               "source": source, "renderer_sha256": C.sha(C.BIN / "state_aware_gpu.exe"), "plan_sha256": C.sha(plan),
               "historical_renderer_sha256": manifest["renderer_sha256"], "repeats": 3,
               "warmup": "first whole workload per mode recorded separately; later repeated runs include process initialization",
               "statistic": "pipeline milliseconds/frame median and range; process total separate",
               "modes": args.modes, "priority": "BelowNormal", "cpu_quota": "none",
               "memory_envelope_bytes": 2147483648, "sample_interval_seconds": .1,
               "inter_run_settle_seconds": 2, "preflight_sample_interval_seconds": 1,
               "host_memory": "sampled private; OS peak working set observed before exit",
               "gpu_memory": "per-process WDDM PDH Dedicated Usage, Shared Usage, Total Committed; sampled maxima, not allocation peak guarantees",
               "accounting": "host/private and shared GPU memory may overlap; do not sum these counters",
               "acceptance_budgets": "unresolved; characterization only",
               "rc_analysis": "controller source analysis: no plan, observe only",
               "rc_delivery": "rc_reference plus the controller's named-pipe SHA-256 P010 stream",
               "rc_control": "rc_delivery with the native guard-rule controller (--rc-guard-control 0.5); plan controls are requests"}
    (work / "protocol.json").write_text(json.dumps(profile, indent=2) + "\n")
    records = []
    for repeat in range(-1, 3):
        for mode in profile["modes"]:
            memory = SystemMemory()
            memory.length = ctypes.sizeof(memory)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) or memory.available < 4*1024**3:
                raise RuntimeError("insufficient idle physical memory for resource characterization")
            gpu = []
            for _ in range(3):
                sample = subprocess.run([shutil.which("nvidia-smi"), "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
                                         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=15).stdout.strip()
                gpu.append(sample)
                time.sleep(profile["preflight_sample_interval_seconds"])
            if any(int(s.split(",")[-1]) > 10 for s in gpu):
                (work / "busy-preflight.json").write_text(json.dumps({"mode": mode, "repeat": repeat, "gpu": gpu}, indent=2) + "\n")
                raise RuntimeError("GPU busy; refusing noisy resource characterization")
            prefix = work / f"{mode}-{repeat+1}"
            command = [C.BIN / "state_aware_gpu.exe", "--input", source["path"], "--output", prefix.with_suffix(".mkv"),
                       "--width", 1920, "--crop", ":".join(map(str,source["crop"])), "--start", source["start"],
                       "--seconds", source["seconds"], *options(mode, plan, prefix)]
            record = {"mode": mode, "repeat": repeat, "gpu_preflight": gpu,
                      "available_physical_bytes": memory.available, "command": list(map(str,command)),
                      **measure(mode, command, prefix.with_suffix(".log"), len(analysis)*1920*height*3)}
            if record["native"]["frames"] != len(analysis):
                raise ValueError("resource workload frame count mismatch")
            records.append(record)
            (work / "measurements.json").write_text(json.dumps({"protocol":profile,"rows":records},indent=2) + "\n")
            print(json.dumps(record), flush=True)
            prefix.with_suffix(".mkv").unlink()
            time.sleep(profile["inter_run_settle_seconds"])
    summary = {}
    for mode in profile["modes"]:
        measured = [r for r in records if r["mode"] == mode and r["repeat"] >= 0]
        times = [r["native"]["pipeline_seconds"]*1000/r["native"]["frames"] for r in measured]
        summary[mode] = {"pipeline_ms_per_frame_median":statistics.median(times), "pipeline_ms_per_frame_range":[min(times),max(times)],
                         "sampled_peak_private_bytes":max(r["sampled_peak_private_bytes"] for r in measured),
                         "peak_working_set_bytes":max(r["peak_working_set_bytes"] for r in measured),
                         "sampled_gpu_peak_bytes":{name:max(r["sampled_gpu_peak_bytes"][name] for r in measured)
                                                   for name in measured[0]["sampled_gpu_peak_bytes"]}}
    (work / "summary.json").write_text(json.dumps(summary,indent=2) + "\n")
    print(json.dumps(summary))


if __name__=="__main__":main()
