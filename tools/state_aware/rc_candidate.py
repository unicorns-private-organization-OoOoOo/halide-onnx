import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C
from rc_p010_stream import P010HashStream
from rc_reference_check import sample_identity


SCHEMA = 'rc-amplitude-mlp/1'
SDK = C.ROOT / 'cmake-build-director/_deps/ffmpegsdk-src/bin'


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def source_input(prefix):
    rows = C.rows(prefix)
    path = prefix.with_suffix('.features')
    shape = (len(rows), 12, 68, 120)
    if not rows or path.stat().st_size != 4 * math.prod(shape):
        raise ValueError('incomplete source feature grid')
    grids = np.memmap(path, '<f4', 'r', shape=shape)
    pooled = np.stack([g.reshape(12, 2, 34, 2, 60).mean(axis=(2, 4)).ravel() for g in grids])
    moments = np.asarray([[r['source_mean'], r['source_m5']] for r in rows], np.float32)
    if not np.isfinite(pooled).all() or not np.isfinite(moments).all() or np.any(moments < 0):
        raise ValueError('invalid source observations')
    m1, m5 = moments.T
    raw = np.divide(.6 * 203 * m1, 1297 * m5, out=np.zeros_like(m1), where=m5>0)
    x = np.column_stack((pooled, np.log1p(1000*moments)))
    return rows, x, raw


def tensors(package):
    manifest = json.loads((package/'model.json').read_text()); weights = package/'weights.npz'
    if manifest['schema'] != SCHEMA or C.sha(weights) != manifest['weights_sha256']:
        raise ValueError('invalid model package identity')
    with np.load(weights, allow_pickle=False) as m:
        shapes = {'mean':(50,), 'scale':(50,), 'w1':(50,16), 'b1':(16,), 'w2':(16,1), 'b2':(1,)}
        if set(m.files)!=set(shapes) or any(m[k].shape != shape or not np.isfinite(m[k]).all() for k,shape in shapes.items()) or (m['scale']<=0).any():
            raise ValueError('invalid model tensors')
        return {k: m[k] for k in shapes}


def log_gain(m, x):
    h = np.maximum(((x-m['mean']) / m['scale']).clip(-8,8) @ m['w1'] + m['b1'], 0)
    return (h @ m['w2'] + m['b2']).ravel()


def endpoint(capacity, gain, amount):
    return amount*np.clip(capacity*np.exp(np.clip(gain,-.5,.5)),0,1)


def predict(package, prefix, amount):
    if not 0 <= amount <= 1:
        raise ValueError('invalid amount')
    rows, x, raw = source_input(prefix)
    values = endpoint(raw, log_gain(tensors(package), x), amount)
    if not np.isfinite(values).all():
        raise ValueError('invalid model output')
    return rows, values


def analyze(source, directory):
    prefix = directory/'analysis'
    observed,_ = C.render(source,prefix)
    if not observed:
        raise ValueError('empty source window')
    np.array([r['histogram'] for r in observed],np.float32).tofile(directory/'histograms.f32')
    C.run([C.BIN/'rc_timeline.exe',directory/'histograms.f32',directory/'flags.txt'],directory/'timeline.log')
    return prefix


def render(work, source, rows, flags, values, amount, chroma=1.25, ptw=True, strength=.25, shadow=True, sky=True):
    if len(values)!=len(rows) or len(flags)!=len(rows) or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
        raise ValueError('invalid plan values or timeline coverage')
    work.mkdir(exist_ok=False); prefix=work/'output'; video=prefix.with_suffix('.mkv'); plan=prefix.with_suffix('.plan')
    C.plan(plan,source,rows,flags,[[float(v),1] for v in values],amount=amount,chroma=chroma,ptw=ptw,strength=strength,shadow=shadow,sky=sky)
    w=source['width']; cw,ch,_,_=source['crop']; h=2*round(ch*w/cw/2); decoder=SDK/'ffmpeg.exe'
    with P010HashStream() as st:
        cmd=[C.BIN/'state_aware_gpu.exe','--input',source['path'],'--output',video,'--width',w,'--crop',':'.join(map(str,source['crop'])),'--rc-plan',plan,'--rc-observe',prefix,'--rc-reference-delivery','--dump-p010',st.path]
        C.run(cmd, work/'render.log', timeout=600); packed=st.finish(len(rows)*w*h*3)
    save(work/'packed.json',packed)
    return verify(work, rows, w, h, cmd, packed)


def verify(work, rows, w, h, cmd, packed):
    prefix=work/'output'; video=prefix.with_suffix('.mkv'); plan=prefix.with_suffix('.plan'); decoder=SDK/'ffmpeg.exe'
    pts=[r['pts'] for r in rows]; got=C.rows(prefix)
    if [r['pts'] for r in got]!=pts or any(not r['delivery_emitted'] or r['delivery_profile']!='rc-lossless-left/1' for r in got):
        raise ValueError('native replay identity mismatch')
    identity=sample_identity(video,packed,w,h,len(rows),decoder); bounds=C.decoded_bounds(video,w,h,0,decoder)
    info=json.loads(C.run([SDK/'ffprobe.exe','-v','error','-select_streams','v:0','-show_packets','-show_entries','stream=profile,color_space,color_primaries,color_transfer,color_range,chroma_location,time_base:packet=pts','-of','json',video],work/'metadata.log').stdout)
    tags={'profile':'Main 10','color_space':'bt2020nc','color_primaries':'bt2020','color_transfer':'smpte2084','color_range':'tv','chroma_location':'left'}
    from fractions import Fraction
    delivered=[p*Fraction(info['streams'][0]['time_base']) for p in sorted(int(p['pts']) for p in info['packets'])]
    expected=[(t-pts[0])*Fraction(*rows[0]['time_base']) for t in pts]
    timing=len(delivered)==len(expected) and all(abs(a-b)<=Fraction(info['streams'][0]['time_base'])/2 for a,b in zip(delivered,expected))
    passed=(timing and identity['samples_equal'] and bounds['decoded_frames']==len(rows) and max(bounds['decoded_max_channel'],bounds['decoded_max_y'])<=1000 and all(info['streams'][0].get(k)==v for k,v in tags.items()))
    save(work/'delivery.json',dict(passes=passed,identity=identity,bounds=bounds,timing=timing,tags=info['streams'][0],plan_sha256=C.sha(plan),observations_sha256=C.sha(prefix.with_suffix('.jsonl')),encoded_sha256=C.sha(video),command=list(map(str,cmd))))
    if not passed:
        raise ValueError('reference delivery failed')
    return got


def main():
    ap=argparse.ArgumentParser(description='Render an SDR video window with a fitted RC amplitude candidate (H1000 lossless).')
    ap.add_argument('--model',type=Path,required=True); ap.add_argument('--input',type=Path,required=True); ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--amount',type=float,required=True,help='Highlight Expansion fraction 0..1'); ap.add_argument('--start',type=float,default=0);ap.add_argument('--seconds',type=float,default=4);ap.add_argument('--width',type=int,default=1920)
    ap.add_argument('--chroma',type=float,default=1.25);ap.add_argument('--ptw',action=argparse.BooleanOptionalAction,default=True);ap.add_argument('--ptw-strength',type=float,default=.25);ap.add_argument('--shadow',action=argparse.BooleanOptionalAction,default=True);ap.add_argument('--sky',action=argparse.BooleanOptionalAction,default=True)
    a=ap.parse_args()
    if not (0<=a.amount<=1 and 1<=a.chroma<=1.5 and 0<=a.ptw_strength<=1 and math.isfinite(a.seconds) and a.seconds>0 and math.isfinite(a.start) and a.start>=0 and 240<=a.width<=8192 and a.width%2==0):ap.error('invalid intent, dimensions or time window')
    a.work.mkdir(parents=True,exist_ok=False)
    info=json.loads(C.run([SDK/'ffprobe.exe','-v','error','-select_streams','v:0','-show_streams','-of','json',a.input],a.work/'source.log').stdout)['streams'][0]
    if any(info.get(k)!='bt709' for k in ('color_primaries','color_transfer','color_space')) or info.get('color_range')!='tv':raise ValueError('expected declared limited BT.709 SDR input')
    model=json.loads((a.model/'model.json').read_text());
    if model['renderer_sha256']!=C.sha(C.BIN/'state_aware_gpu.exe'):raise ValueError('renderer differs from model contract')
    source=dict(path=str(a.input.resolve()),source_sha256=C.sha(a.input),width=a.width,crop=[info['width'],info['height'],0,0],start=a.start,seconds=a.seconds)
    prefix=analyze(source,a.work); rows,values=predict(a.model,prefix,a.amount); flags=np.loadtxt(a.work/'flags.txt',dtype=int,ndmin=2)
    render(a.work/'model',source,rows,flags,values,a.amount,a.chroma,a.ptw,a.ptw_strength,a.shadow,a.sky)
    save(a.work/'run.json',dict(source=source,model_sha256=C.sha(a.model/'model.json'),weights_sha256=model['weights_sha256'],intent=vars(a)|{'model':str(a.model),'input':str(a.input),'work':str(a.work)}));print(a.work/'model/output.mkv')


if __name__=='__main__': main()
