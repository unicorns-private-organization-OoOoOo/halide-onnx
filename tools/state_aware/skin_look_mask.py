"""Build a face-region mask from YuNet boxes for the native --face-mask input.

Output format: int32 width, int32 height, then float32 row-major (width*height).
The mask is a soft rasterization of expanded face boxes at low resolution.
"""
import json, sys
from pathlib import Path
import numpy as np
import cv2
from scipy import ndimage as nd

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo / 'tools/state_aware'))
import loupe_lint as L

FF = 'C:/Users/samha/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.0-full_build/bin/ffmpeg.exe'
MODEL = str(repo / 'ext/pycode/models/face_detection_yunet_2023mar.onnx')


def build_mask(sid, out_path, res_div=4):
    jobs = json.loads((repo / 'cmake-build-director/loupe-lint/jobs.json').read_text())
    j = next(x for x in jobs if x['id'] == sid)
    h = round(L.W * j['crop'][1] / j['crop'][0] / 2) * 2
    src = L.decode(FF, j['source'], j['start'], j['crop'], 'bt709', h)
    t = len(src) // 2
    small = src[t]  # already 480-wide, [0,1] gamma
    H, W = small.shape[:2]
    bgr = cv2.cvtColor((small * 255).clip(0, 255).astype('uint8'), cv2.COLOR_RGB2BGR)
    det = cv2.FaceDetectorYN.create(MODEL, '', (W, H), 0.4, 0.3, 5000)
    _, faces = det.detect(bgr)
    faces = [] if faces is None else faces
    mw, mh = W // res_div, H // res_div
    yy, xx = np.mgrid[0:mh, 0:mw]
    mask = np.zeros((mh, mw), np.float32)
    for f in faces:
        x, y, bw, bh = f[:4]
        cx, cy = (x + bw / 2) / res_div, (y + bh / 2) / res_div
        bw2, bh2 = bw * 1.5 / res_div, bh * 1.7 / res_div
        d = np.maximum(np.abs(xx - cx) / (bw2 / 2), np.abs(yy - cy) / (bh2 / 2))
        mask = np.maximum(mask, np.clip(1.0 - (d - 0.7) / 0.5, 0, 1))
    mask = nd.gaussian_filter(mask, 1.0)
    with open(out_path, 'wb') as fp:
        fp.write(np.array([mw, mh], dtype=np.int32).tobytes())
        fp.write(mask.astype(np.float32).tobytes())
    print(f'{sid}: {len(faces)} faces, mask {mw}x{mh}, max {mask.max():.3f}, frac>0.3 {(mask>0.3).mean():.3f}')
    return mask


if __name__ == '__main__':
    out = repo / 'cmake-build-director/loupe-skinlook'
    for sid in ('v10', 'w02', 'b07'):
        build_mask(sid, out / f'{sid}.facemask.bin')
