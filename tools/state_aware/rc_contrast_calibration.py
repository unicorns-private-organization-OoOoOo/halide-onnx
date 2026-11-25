import argparse
import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_preservation as P
from rc_reference_check import sample_identity
from rc_temporal_response import decoded_frames


DOSES = (0, .125, .5, 2, 8)
ROWS = list(itertools.product((30, 203, 600), ('neutral', 'tinted'), (2, 16), ('decrease', 'increase', 'flat')))
TIMES = list(zip((0, 0, 0, 1, 2, 3, 4), (0, 1, 1, 1, 0, 1, 0)))
W, H = len(DOSES)*128, len(ROWS)*64
SDK = C.ROOT/'cmake-build-director/_deps/ffmpegsdk-src/bin'


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


@lru_cache(None)
def levels(mean, amplitude):
    lo, hi = 0., 1023.
    for _ in range(48):
        mid = (lo+hi)*.5
        pair = C.pq_decode(np.maximum(0, np.array([mid-amplitude, mid+amplitude]))/1023)
        if pair.mean() < mean:
            lo = mid
        else:
            hi = mid
    return pair


def make(work):
    work.mkdir(parents=True, exist_ok=False)
    ids = {p.name:C.sha(p) for p in [SDK/'ffmpeg.exe', C.BIN/'rc_pack_probe.exe', *SDK.glob('*.dll'), Path(__file__),
           *[Path(__file__).with_name(n) for n in ('rc_calibrate.py', 'rc_preservation.py','rc_reference_check.py','rc_temporal_response.py')]]}
    save(work/'design.json', dict(width=W,height=H,rows=ROWS,doses=DOSES,times=TIMES,identities=ids,scope='known signal only'))
    y,x = np.indices((64,64))
    for mode, t in itertools.product('FBA', range(len(TIMES))):
        offset, active = TIMES[t]
        image = np.empty((3,H,W),np.float32)
        for j,(mean, colour, scale, kind) in enumerate(ROWS):
            ray = np.array([1.,1.,1.] if colour=='neutral' else [1.12,.97,.85]); ray /= P.W@ray
            pattern = ((x+offset)//scale + y//scale)%2
            for i,d in enumerate(DOSES):
                for site in range(2):
                    amp = 20 if not site or kind!='flat' else 0
                    if active and mode=='B' and not site:
                        amp -= 2*d
                    if active and mode=='A' and site:
                        amp += d*(-1 if kind=='decrease' else 1)
                    tile = image[:,64*j:64*(j+1),128*i+64*site:128*i+64*(site+1)]
                    tile[:] = ray[:,None,None]*levels(mean,amp)[pattern]
                    lum = P.luminance(tile)
                    if abs(lum.mean()-mean)>1e-4 or abs(P.pq(lum).std()-amp)>1e-5:
                        raise ValueError('incorrect float truth')
        image.tofile(work/f'{mode}{t}.f32')


def measure(work):
    design = json.loads((work/'design.json').read_text())
    for p in [C.BIN/'rc_pack_probe.exe',SDK/'ffmpeg.exe',*SDK.glob('*.dll'),Path(__file__),
              *[Path(__file__).with_name(n) for n in ('rc_calibrate.py','rc_preservation.py','rc_reference_check.py','rc_temporal_response.py')]]:
        if C.sha(p)!=design['identities'][p.name]:
            raise ValueError(f'identity changed: {p}')
    arrays, proofs = {}, {}
    for mode in 'FBA':
        video = work/f'{mode}.mkv'; packed = work/f'{mode}.p010'
        expected = {'bytes':W*H*3*len(TIMES),'sha256':C.sha(packed)}
        identity = sample_identity(video,expected,W,H,len(TIMES),SDK/'ffmpeg.exe')
        if packed.stat().st_size != expected['bytes'] or not identity['samples_equal']:
            raise ValueError('packed sample mismatch')
        peak, max_y, hashes, spatial = 0., 0., [], []
        for rgb in decoded_frames(video,W,H,SDK/'ffmpeg.exe'):
            lum = P.luminance(rgb)
            peak, max_y = max(peak,float(rgb.max())), max(max_y,float(lum.max()))
            hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
            spatial.append(P.pq(lum).reshape(len(ROWS),64,len(DOSES),2,64).std(axis=(1,4)))
        if len(spatial)!=len(TIMES) or hashes[1]!=hashes[2] or max(peak,max_y)>1000:
            raise ValueError('frame count, repeat or H1000 failure')
        arrays[mode] = np.array(spatial)
        proofs[mode] = dict(identity=identity,encoded_sha256=C.sha(video),decoded_hashes=hashes,max_rgb=peak,max_y=max_y)
    f,b,a = (arrays[k] for k in 'FBA')
    for t, (_, active) in enumerate(TIMES):
        if not active and len({proofs[k]['decoded_hashes'][t] for k in 'FBA'})!=1:
            raise ValueError('null frames differ')
    truth = np.full((len(ROWS),1,2),20.); truth[[r[3]=='flat' for r in ROWS],:,1]=0
    metrics = {}
    for name,ref in [('float_reference',truth), ('decoded_reference',f)]:
        reg = np.maximum(0,abs(a-ref)-abs(b-ref)).max(axis=-1)
        gains = np.maximum(0,ref-b).max(axis=-1)-np.maximum(0,ref-a).max(axis=-1)
        delta = a[:,:,:,1]-b[:,:,:,1]
        metrics[name] = {'worst_local_regression':reg.tolist(),'worst_shortfall_reduction':gains.tolist(), 'signed_second_tile_response':delta.tolist()}
    report = dict(design_sha256=C.sha(work/'design.json'),delivery=proofs,metrics=metrics,
                  layout='frame, row, dose; max is over two paired tiles, not titles',quality_margin=None,worthwhile_gain=None)
    save(work/'results.json', report)
    active = [1,3,5]
    for name,m in metrics.items():
        print(name)
        for i,d in enumerate(DOSES):
            print(d,[(float(v.min()),float(np.median(v)),float(v.max())) for key in ('worst_local_regression','worst_shortfall_reduction') for v in [np.asarray(m[key])[active,:,i]]])
    print('max RGB/Y',max(p['max_rgb'] for p in proofs.values()),max(p['max_y'] for p in proofs.values()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('make','measure')); parser.add_argument('work',type=Path)
    args=parser.parse_args()
    (make if args.stage=='make' else measure)(args.work)
