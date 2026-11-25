import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

import rc_temporal_response as T


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(root, out):
    manifest = json.loads((root/'manifest.json').read_text())
    report = dict(scope='fixed-J scalar replay on logged formation moment; not decoded motion error',
                  manifest=digest(root/'manifest.json'), checker=digest(Path(__file__)), recovery=digest(Path(T.__file__)), titles=[])
    for source in manifest['sources']:
        work = root/source['name']; case = work/'delivery/h-1000'
        path = case/'reference.jsonl'; sha = digest(path)
        if sha != json.loads((case/'native.json').read_text())['observations_sha256']:
            raise ValueError('observation identity mismatch')
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        pts = [r['pts'] for r in rows]; expected = source['selected_pts']
        packets = sorted(int(p['pts']) for p in json.loads((work/'input.json').read_text())['packets'])
        start = packets.index(pts[0]); span = packets[start:start+len(rows)+1]
        if pts != expected or pts != span[:-1] or not all(r['time_base']==[1,1000] for r in rows):
            raise ValueError('timestamp support mismatch')
        dt = np.diff(span)/1000
        amp = np.array([r['amplitude'] for r in rows]); m5 = np.array([r['formation_m5'] for r in rows]); cuts = np.array([bool(r['cut']) for r in rows])
        if min(dt)<=0 or not cuts[0] or not np.isfinite(amp).all() or not np.isfinite(m5).all() or min(m5)<0:
            raise ValueError('invalid response data')
        policies = []
        for tau in (0,.1,.5,2):
            values = [amp[0]]
            for i in range(1,len(rows)):
                values.append(T.recover(values[-1],amp[i],dt[i-1],tau,cuts[i]))
            v = np.array(values); delta = (amp-v)*m5
            if np.any(v>amp) or np.any(v[cuts]!=amp[cuts]) or (tau==0 and np.any(delta)):
                raise ValueError('feasibility, reset or immediate baseline failed')
            within = ~cuts[1:]; elapsed = dt[:-1][within].sum()
            policies.append(dict(tau=tau,mean_shortfall_nits=float(np.average(delta,weights=dt)),
                                 max_frame_mean_shortfall_nits=float(delta.max()),worst_pts=pts[int(delta.argmax())] if delta.max()>0 else None,
                                 within_shot_amp_variation_per_s=float(abs(np.diff(v)[within]).sum()/elapsed),
                                 feasible=True,cut_reset_exact=True))
        report['titles'].append(dict(title=source['name'],observation_sha256=sha,frames=len(rows),
            cuts_after_origin=int(cuts[1:].sum()),flash_frames=sum(r['flash'] for r in rows),
            observed_seconds=float(dt.sum()), policies=policies))
    with out.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report['titles'],indent=2))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
