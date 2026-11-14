"""Append real training events to JSONL and stream them to the job dashboard."""
import json
import math
from pathlib import Path
import time


class Progress:
    def __init__(self, name, path=None):
        self.name = name
        self.path = Path(path) if path is not None else None
        self.started = time.monotonic()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, phase, **values):
        row = {"run": self.name, "phase": phase, **values,
               "elapsed_s": round(time.monotonic() - self.started, 3)}
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"nonfinite progress metric: {key}")
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        fields = " ".join(f"{key}={value:.8g}" if isinstance(value, float)
                          else f"{key}={str(value).replace(' ', '_')}" for key, value in row.items())
        print("TRAIN " + fields, flush=True)
