import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_preservation as P
from rc_preservation_panel import decode_one
from rc_reference_check import sample_identity
from rc_contributor_trial import REPORT, verified


W, H = 1920, 1036
VF = ('scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:in_h_chr_pos=0:in_v_chr_pos=128:'
      'flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le')


def put(path, value):
    with path.open('x') as f:
        json.dump(value, f, allow_nan=False, indent=2)


def run(command, path):
    command = list(map(str,command))
    put(path.with_suffix('.command.json'), command)
    subprocess.run(command, stdin=subprocess.DEVNULL, check=True, timeout=60)


def guard(baseline, proposed, formed, upward, regions):
    by, py, fy = map(P.luminance, (baseline, proposed, formed))
    mask = (upward & (proposed.max(axis=0)<=970) & (abs(py-fy)<=abs(by-fy)) &
            np.all(abs(proposed-formed)<=abs(baseline-formed),axis=0))
    qb, qp, qf = map(P.pq,(by, np.where(mask,py,by), fy))
    def contrast(q):
        return (q-q.flat[0]).std()
    for x,y,x1,y1 in regions.values():
        sl = np.s_[y:y1,x:x1]
        f = contrast(qf[sl])
        if abs(contrast(qp[sl])-f)>abs(contrast(qb[sl])-f):
            mask[sl] = False
    return mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('index', type=int, choices=range(3)); parser.add_argument('stage', choices=['prepare','measure'])
    parser.add_argument('work', type=Path); args = parser.parse_args()
    i, out = args.index,args.work/f'frame-{args.index}'
    root = C.ROOT/'cmake-build-director/rc-v1/phase2/preservation-panel'
    report = json.loads(verified(root/'panel-report.json',REPORT).read_text())
    worst = next(r for r in report['rows'] if r['case']=='worst')
    fragment = worst['fragments'][int(i==2)]
    doc = json.loads(verified(fragment['path'],fragment['sha256']).read_text())
    proto = doc['protocol']; pts = worst['sample_pts'][i]
    summary = next(r for r in doc['rows'] if r['pts']==pts)
    base_path = verified(summary['path'],summary['result_sha256']); base = json.loads(base_path.read_text())
    capture = verified(root/'capture-worst/reference.stages',proto['capture_sha256'])
    obs = verified(capture.with_suffix('.jsonl'),proto['observations_sha256'])
    sdk = C.ROOT/'cmake-build-director/_deps/ffmpegsdk-src/bin'; decoder = verified(sdk/'ffmpeg.exe',proto['decoder_sha256'])
    if {p.name:C.sha(p) for p in sdk.glob('*.dll')}!=proto['decoder_libraries']:
        raise ValueError('decoder libraries changed')
    for fn,key in [('rc_calibrate.py','helper_sha256'),('rc_preservation.py','metrics_sha256'),('rc_temporal_response.py','decode_helper_sha256'),('rc_reference_check.py','identity_checker_sha256')]:
        verified(Path(__file__).with_name(fn),proto[key])
    frame = C.captures(capture,W,H)[i]; formed = frame['images'][2]; source = frame['images'][0].astype(float)*203
    if frame['pts']!=pts or base['pts']!=pts:
        raise ValueError('capture alignment failed')
    baseline_file = verified(base_path.parent/'guarded.mkv',base['guarded_encoding']['encoded_sha256'])
    baseline = decode_one(baseline_file,W,H,decoder)
    regions = {f'{x}_{y}':(x,y,min(W,x+64),min(H,y+64)) for y in range(0,H,64) for x in range(0,W,64)}
    packed = out/'final.p010'; final = out/'final.mkv'
    if args.stage=='prepare':
        out.mkdir(parents=True,exist_ok=False)
        planes=[]
        for name in ('guarded','plain'):
            spec=base[name+'_encoding']; path=out/(name+'.p010')
            video=verified(base_path.parent/(name+'.mkv'),spec['encoded_sha256'])
            run([decoder,'-v','error','-nostdin','-n','-threads',1,'-i',video,'-pix_fmt','p010le','-threads',1,'-f','rawvideo',path],path)
            verified(path,spec['sample_identity']['native_sha256'])
            planes.append(np.fromfile(path,'<u2').reshape(H*3//2,W))
        b,p = planes; mixed=b.copy(); mixed[:H]=p[:H]; trial=out/'proposal.p010'; mixed.tofile(trial)
        gbr=out/'proposal.gbr'
        raw=[decoder,'-v','error','-nostdin','-n','-threads',1,'-f','rawvideo','-pixel_format','p010le','-video_size',f'{W}x{H}','-framerate',24,'-color_primaries','bt2020','-color_trc','smpte2084','-colorspace','bt2020nc','-color_range','tv','-chroma_sample_location','left','-i']
        run([*raw,trial,'-vf',VF,'-threads',1,'-f','rawvideo',gbr],gbr)
        code=np.fromfile(gbr,'<u2').reshape(3,H,W)[[2,0,1]].astype(float)/65280
        proposed=C.pq_decode(np.clip(code,0,1)); mask=guard(baseline,proposed,formed,p[:H]>b[:H],regions)
        mixed[:H]=np.where(mask,p[:H],b[:H]); mixed.tofile(packed)
        predicted=np.where(mask,proposed,baseline)
        cmd=[*raw,packed,'-frames:v',1,'-c:v','hevc_nvenc','-preset','p7','-tune','lossless','-profile:v','main10','-rc','constqp','-qp',0,'-b:v',0,'-bf',0,'-color_primaries','bt2020','-color_trc','smpte2084','-colorspace','bt2020nc','-color_range','tv','-bsf:v','hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0:chroma_sample_loc_type=0',final]
        put(out/'encode.json',list(map(str,cmd)))
        put(out/'selection.json',dict(implementation=C.sha(__file__),report=REPORT,pts=pts,baseline=summary['result_sha256'],capture=proto['capture_sha256'],decoder=proto['decoder_sha256'],packed=C.sha(packed),restored=int(mask.sum()),predicted=hashlib.sha256(predicted.tobytes()).hexdigest()))
        return
    sel=json.loads((out/'selection.json').read_text()); verified(packed,sel['packed']); verified(__file__,sel['implementation'])
    identity=sample_identity(final,{'bytes':W*H*3,'sha256':sel['packed']},W,H,1,decoder)
    actual=decode_one(final,W,H,decoder); y=P.luminance(actual)
    technical=identity['samples_equal'] and hashlib.sha256(actual.tobytes()).hexdigest()==sel['predicted'] and actual.max()<=1000 and y.max()<=1000
    metrics=P.compare(source,formed,actual,regions); old=base['stages']['total_delivery']
    regressions=[k for k,a in metrics['patches'].items() if abs(a['candidate_contrast_pq']-a['reference_contrast_pq'])>abs(old['patches'][k]['candidate_contrast_pq']-a['reference_contrast_pq'])]
    records=[json.loads(l) for l in obs.read_text().splitlines()]; rec=next(r for r in records if r['pts']==pts)
    comparison={}
    for label,rgb,m in [('baseline',baseline,old),('guard',actual,metrics)]:
        residual=P.pq(P.luminance(rgb))-P.pq(P.luminance(formed)); previous=None; dt=None; cut=False
        if i:
            previous=np.load(args.work/f'frame-{i-1}'/f'{label}.npy'); prev_pts=worst['sample_pts'][i-1]; n,d=rec['time_base']; dt=(pts-prev_pts)*n/d; cut=any(r['cut'] for r in records if prev_pts<r['pts']<=pts)
        temporal=P.temporal(residual,previous,dt,cut=cut); np.save(out/f'{label}.npy',residual)
        comparison[label]=dict(Y_mae=m['Y_error_nits']['all']['mae'],Y_max_error=m['Y_error_nits']['all']['abs_max'],target_contrast=m['patches']['320_512']['candidate_contrast_pq'],hue_mae=m['colour']['hue_error_degrees']['mae'],lost=m['colour']['candidate']['lost_fraction'],structure_rms=m['structure']['all']['residual_error_pq']['rms'],step=temporal['step'],dt=dt)
    put(out/'result.json',dict(selection=sel,identity=identity,encoded=C.sha(final),technical=bool(technical),max_rgb=float(actual.max()),max_y=float(y.max()),regressed_tiles=regressions,metrics=metrics,comparison=comparison))
    print(pts,sel['restored'],bool(technical),len(regressions),comparison['guard']['target_contrast'],flush=True)


if __name__=='__main__':
    main()
