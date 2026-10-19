from pathlib import Path

import numpy as np


def read_pfm(path):
    data = Path(path).read_bytes()
    lines, offset = [], 0
    while len(lines) < 3:
        end = data.index(b"\n", offset)
        lines.append(data[offset:end].decode("ascii").strip())
        offset = end + 1
    kind, (width, height), scale = lines[0], map(int, lines[1].split()), float(lines[2])
    channels = 3 if kind == "PF" else 1
    dtype = "<f4" if scale < 0 else ">f4"
    image = np.frombuffer(data, dtype=dtype, offset=offset, count=width * height * channels)
    return np.flipud(image.reshape(height, width, channels)).astype(np.float64)
