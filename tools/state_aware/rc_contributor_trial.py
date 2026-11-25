import argparse
import json
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_contributor_guard as A
import rc_preservation as P
import rc_preservation_panel as panel_tools


REPORT = 'dc21414aaddcfbcee7d393e0ecfeb85626bb037d8e79d7495d6b7159711200d9'


def verified(path, digest):
    if C.sha(path) != digest:
        raise ValueError(f'identity mismatch: {path}')
    return Path(path)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('index', type=int, choices=range(3))
    parser.add_argument('work', type=Path)
    parser.add_argument('stage', choices=('prepare', 'step', 'finish'))
    args = parser.parse_args()
    out = args.work
    if args.stage == 'prepare':
        out.mkdir(parents=True, exist_ok=False)
    panel = C.ROOT / 'cmake-build-director/rc-v1/phase2/preservation-panel'
    report = json.loads(verified(panel/'panel-report.json', REPORT).read_text())
    worst = next(r for r in report['rows'] if r['case'] == 'worst')
    fragment = worst['fragments'][int(args.index == 2)]
    receipt = json.loads(verified(fragment['path'], fragment['sha256']).read_text())
    proto = receipt['protocol']
    pts = worst['sample_pts'][args.index]
    record = next(r for r in receipt['rows'] if r['pts'] == pts)
    base_file = verified(record['path'], record['result_sha256'])
    base = json.loads(base_file.read_text())
    capture = verified(panel/'capture-worst/reference.stages', proto['capture_sha256'])
    guard = verified(C.BIN/'rc_guard_probe.exe', proto['guard_sha256'])
    verified(C.BIN/'rc_pack_probe.exe', proto['pack_sha256'])
    sdk = C.ROOT/'cmake-build-director/_deps/ffmpegsdk-src/bin'
    decoder = verified(sdk/'ffmpeg.exe', proto['decoder_sha256'])
    if {p.name:C.sha(p) for p in sdk.glob('*.dll')} != proto['decoder_libraries']:
        raise ValueError('SDK library identity mismatch')
    for name, key in [('rc_preservation.py','metrics_sha256'), ('rc_calibrate.py','helper_sha256'),
                      ('rc_temporal_response.py','decode_helper_sha256'), ('rc_reference_check.py','identity_checker_sha256')]:
        verified(Path(__file__).with_name(name), proto[key])
    w, h = proto['width'], proto['height']
    frame = C.captures(capture,w,h)[args.index]
    if frame['pts'] != pts or base['pts'] != pts:
        raise ValueError('unaligned baseline')
    source = frame['images'][0].astype(np.float64)*203
    formed = frame['images'][2]
    raw, prefix = out/'candidate.f32', out/'probe'
    meta = {'candidate':'strongest positive signed ray derivative per violating channel; same eight updates, target 970',
            'protocol':proto, 'baseline_sha256':record['result_sha256'], 'report_sha256':REPORT,
            'trial_sha256':C.sha(__file__), 'algorithm_sha256':C.sha(A.__file__), 'panel_helper_sha256':C.sha(panel_tools.__file__),
            'index':args.index,'pts':pts,'steps':[]}
    if args.stage == 'prepare':
        formed.tofile(raw)
        save(out/'protocol.json',dict(meta, current_sha256=C.sha(raw)))
        return
    saved = json.loads((out/'protocol.json').read_text())
    if any(saved[k] != v for k,v in meta.items() if k != 'steps'):
        raise ValueError('trial protocol changed')
    meta = saved
    verified(raw,meta['current_sha256'])
    current = np.fromfile(raw,'<f4').reshape(formed.shape)
    if args.stage == 'step':
        step = len(meta['steps'])
        if step > 8:
            raise ValueError('completed correction sequence')
        verified(prefix.with_suffix('.guarded.f32'),meta['current_sha256'])
        recon = np.fromfile(prefix.with_suffix('.reconstructed.f32'), '<f4').reshape(current.shape)
        P.rgb_nits(recon)
        row = {'step':step, 'model_max':float(recon.max()), 'above_target_channels':int((recon>970).sum())}
        meta['steps'].append(row)
        if step < 8:
            wx, wy = A.footprint(w, False), A.footprint(h, True)
            scale = A.ray_scale(current,recon,wx,wy,970)
            row['changed_pixels'] = int((scale < 1).sum())
            current *= scale
            current.tofile(raw)
            meta['current_sha256'] = C.sha(raw)
        save(out/'protocol.json',meta)
        return
    if len(meta['steps']) != 9 or (out/'result.json').exists():
        raise ValueError('incomplete steps or duplicate measurement')
    packed = out/'candidate.p010'
    identity = panel_tools.sample_identity(out/'candidate.mkv', {'bytes':w*h*3, 'sha256':C.sha(packed)}, w,h,1,decoder)
    if packed.stat().st_size != w*h*3 or not identity['samples_equal']:
        raise ValueError('lossless sample check failed')
    encoded = {'sample_identity':identity, 'encoded_sha256':C.sha(out/'candidate.mkv')}
    decoded = panel_tools.decode_one(out/'candidate.mkv',w,h,decoder)
    base_decoded = panel_tools.decode_one(verified(base_file.parent/'guarded.mkv',base['guarded_encoding']['encoded_sha256']),w,h,decoder)
    regions = {f'{x}_{y}':(x,y,min(x+64,w),min(y+64,h)) for y in range(0,h,64) for x in range(0,w,64)}
    candidate = P.compare(source,formed,decoded,regions)
    baseline = base['stages']['total_delivery']
    y = P.luminance(decoded)
    result = {'pts':pts,'encoding':encoded,'max_channel':float(decoded.max()),'max_Y':float(y.max()),
              'cap_pass':bool(decoded.max()<=1000 and y.max()<=1000),'candidate':candidate,'baseline_result_sha256':record['result_sha256'],
              'affected_guard_pixels':int(np.count_nonzero((current!=formed).any(axis=0))),
              'delivered_changed_pixels_vs_baseline':int(np.count_nonzero((decoded!=base_decoded).any(axis=0)))}
    for label,img in [('candidate',decoded),('baseline',base_decoded)]:
        residual = P.pq(P.luminance(img))-P.pq(P.luminance(formed))
        np.save(out/f'{label}-residual.npy',residual)
    save(out/'result.json',result)
    print(pts,result['max_channel'],result['max_Y'],candidate['patches']['320_512']['candidate_contrast_pq'],
          baseline['patches']['320_512']['candidate_contrast_pq'], flush=True)
    for path in [raw,out/'candidate.p010',*out.glob('probe.*.f32')]:
        path.unlink()


if __name__ == '__main__':
    main()
