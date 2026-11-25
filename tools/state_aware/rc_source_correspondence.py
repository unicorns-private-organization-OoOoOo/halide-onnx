import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

import rc_calibrate as C


SIZE, R = 12, 6


def lookup(now, old, y, x):
    tile = now[y:y+SIZE, x:x+SIZE]
    if tile.std() < 3:
        return 'flat'
    area = old[y-R:y+SIZE+R, x-R:x+SIZE+R]
    costs = cv2.matchTemplate(area, tile, cv2.TM_SQDIFF).ravel()
    i = int(costs.argmin())
    best, second = np.partition(costs, 1)[:2] / SIZE**2
    if best > 16:
        return 'error'
    if second - best < 4:
        return 'ambiguous'
    dy, dx = divmod(i, 2*R+1)
    if dy in (0, 2*R) or dx in (0, 2*R):
        return 'limit'
    return y+dy-R, x+dx-R


def matches(now, old):
    counts, pairs = Counter(), []
    h,w = now.shape
    for y in range(2*R, h-SIZE-2*R+1, SIZE):
        for x in range(2*R, w-SIZE-2*R+1, SIZE):
            pos = lookup(now, old, y, x)
            if isinstance(pos,str):
                counts[pos] += 1
            elif lookup(old, now, *pos) != (y,x):
                counts['reverse'] += 1
            else:
                pairs.append((y,x,*pos))
    return counts,np.asarray(pairs, dtype=np.int32).reshape(-1,4)


def dump(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def chart(root, out):
    raw = root/'temporal-jitter-96/verified-decode.yuv'
    if C.sha(raw)!=C.sha(root/'temporal-jitter-96/signal.yuv'):
        raise ValueError('chart decode changed')
    rows = []
    for i, frame in enumerate(np.memmap(raw,'u1','r',shape=(96,270,320))):
        now = cv2.resize(frame[:180],(160,90),interpolation=cv2.INTER_AREA)
        if i:
            counts,p = matches(now,old)
            dx = 0 if i<48 else -1
            ok = (p[:,2]==p[:,0]) & (p[:,3]==p[:,1]+dx)
            rows.append(dict(frame=i,accepted=len(p),wrong=int((~ok).sum()),rejected=dict(counts)))
        old = now
    passed = all(r['accepted'] and not r['wrong'] for r in rows)
    dump(out/'chart.json',dict(checker=C.sha(__file__),source=C.sha(raw),opencv=cv2.__version__,passed=passed,rows=rows))
    if not passed:
        raise ValueError('chart calibration failed; do not use on F1')


def natural(root,out,start,end):
    check=json.loads((out/'chart.json').read_text()); assert check['passed'] and check['checker']==C.sha(__file__) and check['opencv']==cv2.__version__
    src=np.memmap(out/'source.gray','u1','r',shape=(240,402,960)); flowdir=root/'temporal-f1-r01'; obs=C.rows(flowdir/'replay'); proof=json.loads((out/'inputs.json').read_text()); assert proof['observations']==C.sha(flowdir/'replay.jsonl') and proof['source_gray']==C.sha(out/'source.gray')
    files=[(out/(k+'.gbr16')).open('rb') for k in ('control','replay')]
    h,w=804,1920; lut=C.pq_decode(np.minimum(np.arange(65536)/65280,1)); weights=C.W[[1,2,0]]
    rows=[]
    try:
        for f in files: f.seek((start-1)*h*w*6)
        for i in range(start-1,end):
            ys=[np.einsum('c,cyx->yx',weights,lut[np.frombuffer(f.read(h*w*6),'<u2').reshape(3,h,w)]) for f in files]
            now=ys[1]-ys[0]
            if i>=start:
                r=dict(frame=i,pts=obs[i]['pts'],cut=bool(obs[i]['cut']),dt=(obs[i]['pts']-obs[i-1]['pts'])*.001)
                if not r['cut']:
                    counts,p=matches(src[i],src[i-1]); r.update(accepted=len(p),rejected=dict(counts),coverage=len(p)*(2*SIZE)**2/(w*h),aligned_rms=None,unaligned_rms=None)
                    if len(p):
                        y,x,py,px=(2*p).T; a=np.arange(2*SIZE); iy=y[:,None,None]+a[None,:,None]; ix=x[:,None,None]+a; n=now[iy,ix]; o=old[py[:,None,None]+a[None,:,None],px[:,None,None]+a]; r['aligned_rms']=float(np.sqrt(np.mean((n-o)**2))); r['unaligned_rms']=float(np.sqrt(np.mean((n-old[iy,ix])**2)))
                rows.append(r)
            old=now
    finally:
        for f in files:f.close()
    dump(out/f'intervals-{start}-{end}.json',dict(inputs=C.sha(out/'inputs.json'),checker=C.sha(__file__),rows=rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('out',type=Path);parser.add_argument('--intervals',nargs=2,type=int);args=parser.parse_args();cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    if args.intervals: natural(args.root,args.out,*args.intervals)
    else: chart(args.root,args.out)
