import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

import rc_calibrate as C


def pq(nits):
    p = (np.maximum(nits, 0).astype(np.float64) / 10000) ** .1593017578125
    return 1023 * ((.8359375 + 18.8515625 * p) / (1 + 18.6875 * p)) ** 78.84375


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", type=Path, default=C.BIN)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit(77)
    rows = []
    with tempfile.TemporaryDirectory(prefix="rc-encode-") as folder:
        work = Path(folder)
        width, height = 96, 64

        def run(image, name, target=1000, iterations=0, attenuation=1):
            source, prefix = work / f"{name}.f32", work / name
            image.astype("<f4").tofile(source)
            C.run([args.bin / "rc_guard_probe.exe", width, height, source, prefix,
                   target, iterations, 0, attenuation], work / f"{name}.log")
            return prefix, np.fromfile(prefix.with_suffix(".guarded.f32"), "<f4").reshape(image.shape)

        colour = np.broadcast_to(np.array([80, 30, 10], np.float32)[:, None, None], (3, height, width)).copy()
        _, unaffected = run(colour, "unaffected", iterations=8, attenuation=.25)
        np.testing.assert_allclose(unaffected, colour, rtol=2e-6, atol=2e-5)
        bright = colour * 10
        _, ray = run(bright, "ray", target=300, iterations=1)
        ratios = ray / bright
        np.testing.assert_allclose(ratios, np.broadcast_to(ratios[0], ratios.shape), rtol=2e-6, atol=2e-6)
        assert float(ratios.max()) < .5, "binding guard did not reduce luminance"
        local = colour.copy()
        local[:, 24:40, 40:56] = np.array([1500, 800, 100], np.float32)[:, None, None]
        _, guarded = run(local, "local", target=300, iterations=1, attenuation=.25)
        np.testing.assert_allclose(guarded[:, :, :12], local[:, :, :12], rtol=2e-6, atol=2e-5)
        assert float(guarded[:, 30, 48].max()) < 1500

        impulse = np.full((3, height, width), 100, np.float32)
        impulse[0, :, 32] = 1000
        impulse.tofile(work / "impulse.f32")
        C.run([args.bin / "rc_pack_probe.exe", width, height, work / "impulse.f32", work / "impulse.p010"],
              work / "impulse.log")
        packed = np.fromfile(work / "impulse.p010", "<u2")
        cr = (packed[width*height:].reshape(height//2, width)[height//4, 1::2] >> 6).astype(np.float64) - 512
        centroid = float(np.dot(2 * np.arange(width//2), cr) / cr.sum())
        assert abs(centroid - 32) < .05, f"horizontal chroma impulse shifted to {centroid}"

        for ceiling in (500, 1000, 2000):
            image = np.zeros((3, height, width), np.float32)
            for c in range(3):
                image[c, 10:54, 16 + 24*c:28 + 24*c] = ceiling
                image[c, :6, 8*c:8*c+6] = ceiling
                image[c, -6:, -8*c-6:width-8*c if c else None] = ceiling
            prefix, _ = run(image, f"edge-{ceiling}")
            C.run([args.bin / "rc_pack_probe.exe", width, height, prefix.with_suffix(".f32"),
                   prefix.with_suffix(".p010")], work / f"pack-{ceiling}.log")
            C.run([ffmpeg, "-v", "error", "-nostdin", "-y", "-threads", "1", "-f", "rawvideo",
                   "-pixel_format", "p010le", "-video_size", f"{width}x{height}", "-i", prefix.with_suffix(".p010"),
                   "-vf", "scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:in_h_chr_pos=0:in_v_chr_pos=128:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
                   "-frames:v", "1", "-f", "rawvideo", prefix.with_suffix(".gbr16")], work / f"decode-{ceiling}.log")
            reference = np.fromfile(prefix.with_suffix(".gbr16"), "<u2").reshape(image.shape)[[2, 0, 1]]
            reference = 1023 * np.clip(reference.astype(np.float64) / 65280, 0, 1)
            model = np.fromfile(prefix.with_suffix(".reconstructed.f32"), "<f4").reshape(image.shape)
            error = np.abs(pq(model) - reference)
            row = {"ceiling": ceiling, "mean_pq_error": float(error.mean()), "max_pq_error": float(error.max())}
            rows.append(row)
            print(json.dumps(row), flush=True)
        report = {"schema": "rc-encode-regression/2", "packing": "left horizontal; centered vertical",
                  "decode_hpos": 0, "decode_vpos": 128, "guard_identity_and_ray": "pass", "rows": rows,
                  "probe_sha256": C.sha(args.bin / "rc_guard_probe.exe"),
                  "pack_sha256": C.sha(args.bin / "rc_pack_probe.exe"), "ffmpeg_sha256": C.sha(ffmpeg),
                  "ffmpeg_version": C.run([ffmpeg, "-version"], work / "ffmpeg.log").stdout,
                  "passes": all(r["mean_pq_error"] <= .1 and r["max_pq_error"] <= 1 for r in rows)}
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
        if not report["passes"]:
            raise AssertionError("production-left reconstruction exceeds existing approximation gate")
        print("guard identity, ray preservation, locality and production-left reconstruction: PASS")


if __name__ == "__main__":
    main()
