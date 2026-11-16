"""Verify native face-mask attenuation: parity, confinement, and amplitude (hue tail).

Streams frames from disk to bound memory. Compares native masked render against the
prototype's blended-toward-LOOK1 result on face-anchored skin (ICtCp p95 |dHue|).
"""
import json, sys, subprocess
from pathlib import Path
import numpy as np
repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / 'tools/state_aware'))
import render_ab as R
import loupe_lint as L
R.FFMPEG = 'C:/Users/samha/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.0-full_build/bin/ffmpeg.exe'
STREAM = str(repo / 'cmake-build-director/bin/Release/state_aware_stream.exe')
w = repo / 'cmake-build-director/loupe-skinlook'
N = 144
NEUTRAL = 0.01


def source_record(sid):
    for nm in ('brightness1', 'brightness2', 'brightness3'):
        for s in json.loads((Path('G:/state-aware') / nm / 'key/render.json').read_text())['shots']:
            if s['id'] == sid:
                rec = s['source']
                rec.setdefault('width', rec['crop'][0]); rec.setdefault('height', rec['crop'][1])
                return rec


def render_to_file(sid, extra, out_path):
    rec = source_record(sid)
    cmd, h = R.decode_command(rec, rec['start'], 6, frames=N)
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    base = [STREAM, '1920', str(h), 'D>J>V', '1.6', '4', '1.0', '1.25', '1500',
            'ptw,taper,sky', 'shot', str(w / 'v.log'), '--budget-factor', '1.6']
    out = subprocess.run(base + extra, input=raw, capture_output=True, check=True).stdout
    Path(out_path).write_bytes(out)
    return h


class Reader:
    def __init__(self, path, h):
        self.f = open(path, 'rb'); self.fb = 3 * h * 1920; self.h = h
    def frame(self, t):
        self.f.seek(t * self.fb * 2)
        a = np.frombuffer(self.f.read(self.fb * 2), '<u2').reshape(3, self.h, 1920)[[2, 0, 1]].astype(np.float32) / 65535
        return L.pq_dec(a.transpose(1, 2, 0))
    def close(self):
        self.f.close()


sid = 'v10'
rec = source_record(sid)
h = round(rec['crop'][1] * 1920 / rec['crop'][0] / 2) * 2
expected = N * 3 * h * 1920 * 2
def ensure(path, extra):
    if not Path(path).exists() or Path(path).stat().st_size != expected:
        render_to_file(sid, extra, path)
ensure(w / 'v_base.pq', [])
ensure(w / 'v_scalar.pq', ['--skin-look', '0.86'])
ensure(w / 'v_masked.pq', ['--skin-look', '0.86', '--face-mask', str(w / f'{sid}.facemask.bin')])
ensure(w / 'v_allone.pq', ['--skin-look', '0.86', '--face-mask', str(w / 'allone.bin')])
if not (w / 'v_look1.pq').exists() or (w / 'v_look1.pq').stat().st_size != expected:
    cmd, _ = R.decode_command(rec, rec['start'], 6, frames=N)
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    look1 = subprocess.run([STREAM, '1920', str(h), 'D>J>V', '1.6', '4', '1.0', '1.0', '1500',
                            'ptw,taper,sky', 'shot', str(w / 'v1.log'), '--budget-factor', '1.6'],
                           input=raw, capture_output=True, check=True).stdout
    (w / 'v_look1.pq').write_bytes(look1)

# parity: all-ones mask vs scalar (max code diff, streamed)
fa = np.memmap(w / 'v_allone.pq', dtype='<u2', mode='r')
fs = np.memmap(w / 'v_scalar.pq', dtype='<u2', mode='r')
md = int(np.abs(fa.astype(np.int32) - fs.astype(np.int32)).max())
print('parity all-ones mask vs scalar: max code diff =', md, '(0 = identical)')
del fa, fs

# face region from mask, upsampled to native with bilinear (matches generator sampling)
import cv2
mb = (w / f'{sid}.facemask.bin').read_bytes()
mw, mh = np.frombuffer(mb[:8], np.int32)
mask = np.frombuffer(mb[8:], np.float32).reshape(mh, mw)
mask_up = cv2.resize(mask, (1920, h), interpolation=cv2.INTER_LINEAR)
face_any = mask_up > 0
face_core = mask_up > 0.3

rb = Reader(w / 'v_base.pq', h); rm = Reader(w / 'v_masked.pq', h)
rs = Reader(w / 'v_scalar.pq', h); r1 = Reader(w / 'v_look1.pq', h)
src_path = w / 'v_src.raw'
rec2 = source_record(sid)
cmd2, _ = R.decode_command(rec2, rec2['start'], 6, frames=N)
src_path.write_bytes(subprocess.run(cmd2, capture_output=True, check=True).stdout)

def src_frame(t):
    fb = 3 * h * 1920
    with open(src_path, 'rb') as f:
        f.seek(t * fb * 2)
        a = np.frombuffer(f.read(fb * 2), '<u2').reshape(3, h, 1920)[[2, 0, 1]].astype(np.float32) / 65535
    return (a.transpose(1, 2, 0) ** 2.4) @ L.M709_TO_2020.T

changed_in = changed_out = scalar_changed = 0
hue_native, hue_proto, hue_base = [], [], []
eff_native, eff_proto = [], []
for t in range(N):
    base = rb.frame(t); masked = rm.frame(t); scalar = rs.frame(t); look1 = r1.frame(t)
    src = 203.0 * src_frame(t)
    db = np.abs(masked - base).max(axis=-1) > 1e-4
    changed_in += int((db & face_core).sum())
    changed_out += int((db & ~face_any).sum())
    scalar_changed += int((np.abs(scalar - base).max(axis=-1) > 1e-4).sum())
    # ICtCp hue on face-core skin
    S = L.ictcp(src); cs = np.hypot(S[..., 1], S[..., 2])
    skin = face_core & (cs > NEUTRAL) & (S[..., 0] > 0.05)
    if skin.any():
        cb = np.hypot(L.ictcp(base)[..., 1], L.ictcp(base)[..., 2])
        denom = cb - cs
        ok = skin & (denom > 1e-4)
        if not ok.any():
            continue
        hs = np.arctan2(S[..., 2], S[..., 1])
        proto = np.clip(look1 + (1 - 0.86) * (base - look1), 0, 1000)
        for arr, acc, eff in ((masked, hue_native, eff_native), (proto, hue_proto, eff_proto), (base, hue_base, None)):
            Rr = L.ictcp(arr); cr = np.hypot(Rr[..., 1], Rr[..., 2])
            hr = np.arctan2(Rr[..., 2], Rr[..., 1])
            acc.extend(np.abs(np.degrees(np.angle(np.exp(1j * (hr - hs)))))[ok].tolist())
            if eff is not None:
                eff.extend(((cr - cs) / denom)[ok].tolist())
rb.close(); rm.close(); rs.close(); r1.close()
print(f'masked changed: inside face-core {changed_in}, outside face-any {changed_out} (should be ~0)')
print(f'scalar changed total: {scalar_changed}')
print(f'ICtCp p95 |dHue| on face skin: base {np.percentile(hue_base,95):.2f} deg, '
      f'native masked {np.percentile(hue_native,95):.2f} deg, proto blend {np.percentile(hue_proto,95):.2f} deg')
print(f'effective attenuation e_eff (1 - median chroma-excess ratio): '
      f'native {1 - np.median(eff_native):.3f}, proto {1 - np.median(eff_proto):.3f} (proto target 0.86)')
