import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C
from rc_p010_stream import P010HashStream
from rc_reference_check import sample_identity
from rc_temporal_response import recover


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


def dims(source):
    cw, ch, _, _ = source['crop']
    return source['width'], 2*round(ch*source['width']/cw/2)


def analyze(source, directory, timeout=840):
    prefix = directory/'analysis'
    observed,_ = C.render(source,prefix,timeout=timeout)
    if not observed:
        raise ValueError('empty source window')
    np.array([r['histogram'] for r in observed],np.float32).tofile(directory/'histograms.f32')
    C.run([C.BIN/'rc_timeline.exe',directory/'histograms.f32',directory/'flags.txt'],directory/'timeline.log')
    return prefix


def recovery(values, rows, flags, tau):
    out = np.array(values, float)
    for i in range(1, len(out)):
        if not flags[i][0]:
            num, den = rows[i]['time_base']
            out[i] = recover(out[i-1], out[i], (rows[i]['pts']-rows[i-1]['pts'])*num/den, tau)
    return out


def render(work, source, rows, flags, values, amount, chroma=1.25, ptw=True, strength=.25, shadow=True, sky=True, ceiling=1000, capture=0, tau=None):
    if len(values)!=len(rows) or len(flags)!=len(rows) or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
        raise ValueError('invalid plan values or timeline coverage')
    work.mkdir(exist_ok=False); prefix=work/'output'; video=prefix.with_suffix('.mkv'); plan=prefix.with_suffix('.plan')
    C.plan(plan,source,rows,flags,[[float(v),1] for v in values],amount=amount,chroma=chroma,ptw=ptw,strength=strength,ceiling=ceiling,shadow=shadow,sky=sky)
    w,h=dims(source)
    with P010HashStream() as st:
        cmd=[C.BIN/'state_aware_gpu.exe','--input',source['path'],'--output',video,'--width',w,'--crop',':'.join(map(str,source['crop'])),'--rc-plan',plan,'--rc-observe',prefix,'--rc-reference-delivery','--dump-p010',st.path,*(['--rc-dump-every',capture] if capture else []),*(['--rc-guard-control',tau] if tau is not None else [])]
        C.run(cmd, work/'render.log', timeout=840); packed=st.finish(len(rows)*w*h*3)
    save(work/'render.json',dict(command=list(map(str,cmd)),packed=packed))
    return verify(work, rows, w, h)


def deliver(work, source, rows, flags, values, amount, *style, capture=0, tau=None):
    receipt = work/'delivery.json'
    if receipt.exists():
        if not json.loads(receipt.read_text())['passes']:
            raise ValueError(f'failed delivery retained: {receipt}')
        return C.rows(work/'output')
    if (work/'render.json').exists():
        return verify(work, rows, *dims(source))
    shutil.rmtree(work, ignore_errors=True)
    return render(work, source, rows, flags, values, amount, *style, capture=capture, tau=tau)


RULES = {'contact': ([], lambda r: r['channel_ceiling_contact']),
         'guard': (['--rc-reference-delivery'], lambda r: r['encoding_mean_loss_nits'] > 0)}


def probe(work, source, rows, flags, values, amount, rule, chroma, ptw, strength, shadow, sky, ceiling=1000):
    result = work/'probe.npz'
    if not result.exists():
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        prefix = work/'output'
        C.plan(prefix.with_suffix('.plan'),source,rows,flags,[[float(v),1] for v in values],amount=amount,chroma=chroma,ptw=ptw,strength=strength,ceiling=ceiling,shadow=shadow,sky=sky)
        C.run([C.BIN/'state_aware_gpu.exe','--input',source['path'],'--output',prefix.with_suffix('.mkv'),'--width',source['width'],'--crop',':'.join(map(str,source['crop'])),'--rc-plan',prefix.with_suffix('.plan'),'--rc-observe',prefix,*RULES[rule][0]], work/'render.log', timeout=840)
        observed = C.rows(prefix)
        if [r['pts'] for r in observed] != [r['pts'] for r in rows]:
            raise ValueError('probe timeline mismatch')
        prefix.with_suffix('.mkv').unlink()
        np.savez(result, values=values, hit=np.array([RULES[rule][1](r) for r in observed], bool))
    with np.load(result) as saved:
        if not np.array_equal(saved['values'], values):
            raise ValueError('probe values changed; use a new work directory')
        return saved['hit']


def safe_values(work, source, rows, flags, values, amount, rule, *intent, envelope=lambda v: v, rounds=7, repairs=6):
    values = np.asarray(values, float)
    lo, hi, current = np.zeros_like(values), values.copy(), values.copy()
    for k in range(rounds+repairs):
        hit = probe(work/f'probe-{k}', source, rows, flags, current, amount, rule, *intent)
        if k < rounds-1:
            hi, lo = np.where(hit, current, hi), np.where(hit, lo, current)
            if not hit.any() and np.array_equal(lo, hi):
                return current, k+1, hit
            current = (lo+hi)/2 if k < rounds-2 else envelope(lo)
        elif not hit.any():
            return current, k+1, hit
        elif not current[hit].any():
            if probe(work/'zero', source, rows, flags, np.zeros_like(values), amount, rule, *intent)[hit].all():
                return current, k+1, hit
            break
        else:
            current = np.where(hit, np.maximum(current-values/64, 0), current)
    raise RuntimeError(f'{rule} search did not converge')


def checkpoint(path, compute):
    if not path.exists():
        save(path, compute())
    return json.loads(path.read_text())


def verify(work, rows, w, h):
    prefix=work/'output'; video=prefix.with_suffix('.mkv'); plan=prefix.with_suffix('.plan'); decoder=SDK/'ffmpeg.exe'
    record=json.loads((work/'render.json').read_text())
    pts=[r['pts'] for r in rows]; got=C.rows(prefix)
    if [r['pts'] for r in got]!=pts or any(not r['delivery_emitted'] or r['delivery_profile']!='rc-lossless-left/1' for r in got):
        raise ValueError('native replay identity mismatch')
    identity=checkpoint(work/'identity.json',lambda:sample_identity(video,record['packed'],w,h,len(rows),decoder))
    bounds=checkpoint(work/'bounds.json',lambda:C.decoded_bounds(video,w,h,0,decoder))
    info=json.loads(C.run([SDK/'ffprobe.exe','-v','error','-select_streams','v:0','-show_packets','-show_entries','stream=profile,color_space,color_primaries,color_transfer,color_range,chroma_location,time_base:packet=pts','-of','json',video],work/'metadata.log').stdout)
    tags={'profile':'Main 10','color_space':'bt2020nc','color_primaries':'bt2020','color_transfer':'smpte2084','color_range':'tv','chroma_location':'left'}
    from fractions import Fraction
    delivered=[p*Fraction(info['streams'][0]['time_base']) for p in sorted(int(p['pts']) for p in info['packets'])]
    expected=[(t-pts[0])*Fraction(*rows[0]['time_base']) for t in pts]
    timing=len(delivered)==len(expected) and all(abs(a-b)<=Fraction(info['streams'][0]['time_base'])/2 for a,b in zip(delivered,expected))
    passed=(timing and identity['samples_equal'] and bounds['decoded_frames']==len(rows) and max(bounds['decoded_max_channel'],bounds['decoded_max_y'])<=C.ceiling(plan) and all(info['streams'][0].get(k)==v for k,v in tags.items()))
    save(work/'delivery.json',dict(passes=passed,identity=identity,bounds=bounds,timing=timing,tags=info['streams'][0],plan_sha256=C.sha(plan),observations_sha256=C.sha(prefix.with_suffix('.jsonl')),encoded_sha256=C.sha(video),command=record['command']))
    if not passed:
        raise ValueError('reference delivery failed')
    return got


def main():
    ap=argparse.ArgumentParser(description='Render an SDR video window with an RC amplitude policy (lossless reference delivery). Rerun the same command to resume.')
    ap.add_argument('--model',type=Path,help='fitted package; source-analytic policy when omitted');ap.add_argument('--avoid',choices=sorted(RULES),help='lower each frame to the largest endpoint without channel ceiling contact or delivery guard action')
    ap.add_argument('--recovery',type=float,default=.5,help='seconds of exponential recovery after an --avoid reduction; reductions apply immediately')
    ap.add_argument('--input',type=Path,required=True); ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--amount',type=float,required=True,help='Highlight Expansion fraction 0..1'); ap.add_argument('--start',type=float,default=0);ap.add_argument('--seconds',type=float,default=4);ap.add_argument('--width',type=int,default=1920)
    ap.add_argument('--chroma',type=float,default=1.25);ap.add_argument('--ptw',action=argparse.BooleanOptionalAction,default=True);ap.add_argument('--ptw-strength',type=float,default=.25);ap.add_argument('--shadow',action=argparse.BooleanOptionalAction,default=True);ap.add_argument('--sky',action=argparse.BooleanOptionalAction,default=True)
    ap.add_argument('--ceiling',type=float,default=1000,help='Highlight Ceiling in nits, 500..2000')
    a=ap.parse_args()
    if not (0<=a.amount<=1 and 1<=a.chroma<=1.5 and 0<=a.ptw_strength<=1 and 500<=a.ceiling<=2000 and math.isfinite(a.seconds) and a.seconds>0 and math.isfinite(a.start) and a.start>=0 and 240<=a.width<=8192 and a.width%2==0 and 0<=a.recovery<=10):ap.error('invalid intent, dimensions, time window or recovery')
    intent=vars(a)|{'model':a.model and str(a.model),'input':str(a.input),'work':str(a.work)}
    a.work.mkdir(parents=True,exist_ok=True)
    if (a.work/'run.json').exists():
        if json.loads((a.work/'run.json').read_text())['intent']!=intent:raise ValueError('work directory holds a different run')
        print(a.work/('model' if a.model else 'analytic')/'output.mkv');return
    info=json.loads(C.run([SDK/'ffprobe.exe','-v','error','-select_streams','v:0','-show_streams','-of','json',a.input],a.work/'source.log').stdout)['streams'][0]
    if any(info.get(k)!='bt709' for k in ('color_primaries','color_transfer','color_space')) or info.get('color_range')!='tv':raise ValueError('expected declared limited BT.709 SDR input')
    identity={}
    if a.model:
        model=json.loads((a.model/'model.json').read_text());identity=dict(model_sha256=C.sha(a.model/'model.json'),weights_sha256=model['weights_sha256'])
        if model['renderer_sha256']!=C.sha(C.BIN/'state_aware_gpu.exe'):raise ValueError('renderer differs from model contract')
    source=dict(path=str(a.input.resolve()),source_sha256=C.sha(a.input),width=a.width,crop=[info['width'],info['height'],0,0],start=a.start,seconds=a.seconds)
    prefix=a.work/'analysis' if (a.work/'flags.txt').exists() else analyze(source,a.work); flags=np.loadtxt(a.work/'flags.txt',dtype=int,ndmin=2)
    if a.model:rows,values=predict(a.model,prefix,a.amount)
    else:rows,_,raw=source_input(prefix);values=a.amount*raw.clip(0,1)
    style=(a.chroma,a.ptw,a.ptw_strength,a.shadow,a.sky,a.ceiling);requested=values;probes=0;limited=np.zeros(len(values),bool)
    if a.avoid:values,probes,limited=safe_values(a.work/a.avoid,source,rows,flags,values,a.amount,a.avoid,*style,envelope=lambda v:recovery(v,rows,flags,a.recovery))
    out=a.work/('model' if a.model else 'analytic');got=deliver(out,source,rows,flags,values,a.amount,*style)
    if a.avoid and any(RULES[a.avoid][1](r) and not l for r,l in zip(got,limited)):raise ValueError(f'delivered frame fails the {a.avoid} rule')
    save(a.work/'run.json',dict(source=source,**identity,intent=intent,probes=probes,limited=np.flatnonzero(limited).tolist(),requested=[float(v) for v in requested],planned=[float(v) for v in values]));print(out/'output.mkv')


if __name__=='__main__': main()
