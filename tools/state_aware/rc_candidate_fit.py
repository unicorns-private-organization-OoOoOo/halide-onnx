import argparse
import json
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_candidate as R


SPLIT = [('train','f1_the_movie','Trailer #2'), ('train','ad_astra','Trailer #1'),
         ('train','toy_story_5','TLR-2'), ('validation','12_12_12','Trailer'), ('test','visionquest','Trailer #2')]


def prepare(root, title_filter=None):
    root.mkdir(parents=True, exist_ok=True)
    phase = C.ROOT/'cmake-build-director/rc-v1/phase2'
    inventory = json.loads(Path('G:/state-aware/inventory-v2.json').read_text())['sources']
    records = []
    for role,title,match in SPLIT:
        if title_filter is not None and title != title_filter:
            continue
        if title=='f1_the_movie':
            s = next(s for s in json.loads((phase/'bright-720/manifest.json').read_text())['sources'] if s['name']==title)
            folder = phase/'bright-720'/title; ref = folder/'delivery/h-1000/reference'
            if not json.loads((folder/'delivery/results.json').read_text())['rows'][0]['passes']:
                raise ValueError('retained F1 reference failed delivery')
        else:
            hits = [s for s in inventory if s['title']==title and match in s['path'] and s['role']=='sdr']
            if len(hits)!=1: raise ValueError(f'ambiguous SDR source: {title}')
            hit = hits[0]; folder = root/title; folder.mkdir(exist_ok=True)
            s = dict(name=title,title=title,path=hit['path'],width=1920,crop=hit['crop'],start=32.,seconds=16.,source_sha256=C.sha(hit['path']))
            tags = json.loads(C.run([R.SDK/'ffprobe.exe','-v','error','-select_streams','v:0','-show_streams','-of','json',s['path']], folder/'input.log').stdout)['streams'][0]
            if any(tags.get(k)!='bt709' for k in ('color_primaries','color_transfer','color_space')) or tags.get('color_range')!='tv': raise ValueError(f'unsupported source colour: {title}')
            if not (folder/'flags.txt').exists(): R.analyze(s,folder)
            ref = folder/'teacher/output'
            if not (folder/'teacher/delivery.json').exists():
                rows = C.rows(folder/'analysis'); flags=np.loadtxt(folder/'flags.txt',dtype=int,ndmin=2)
                R.render(folder/'teacher',s,rows,flags,np.ones(len(rows)),1.)
            if not json.loads((folder/'teacher/delivery.json').read_text())['passes']:
                raise ValueError('invalid teacher delivery')
        prefix=folder/'analysis'; rr=C.rows(ref); sr=C.rows(prefix)
        if [r['pts'] for r in rr]!=[r['pts'] for r in sr] or not rr or any(r['endpoint']!=1500 or abs(r['detail']-1.6)>1e-6 or r['delivery_profile']!='rc-lossless-left/1' or r['ceiling']!=1000 for r in rr):
            raise ValueError('teacher/reference alignment mismatch')
        records.append(dict(role=role,title=title,source=s,prefix=str(prefix),teacher=str(ref),frames=len(rr),
                            features=C.sha(prefix.with_suffix('.features')),analysis=C.sha(prefix.with_suffix('.jsonl')),reference=C.sha(ref.with_suffix('.jsonl')),flags=C.sha(folder/'flags.txt')))
        print('prepared',title,role,len(rr),flush=True)
    if title_filter is not None:
        R.save(root/(title_filter+'-record.json'),records[0]); return
    if len({r['source']['source_sha256'] for r in records})!=len(records):raise ValueError('source overlap')
    R.save(root/'dataset.json',dict(schema='rc-provisional-amplitude-targets/1',records=records,renderer=C.sha(C.BIN/'state_aware_gpu.exe')))


def load(r):
    prefix=Path(r['prefix']); ref=Path(r['teacher']);
    for p,k in ((prefix.with_suffix('.features'),'features'),(prefix.with_suffix('.jsonl'),'analysis'),(ref.with_suffix('.jsonl'),'reference')):
        if C.sha(p)!=r[k]:raise ValueError(f'changed training input: {p}')
    rows,x,raw=R.source_input(prefix); obs=C.rows(ref)
    if [a['pts'] for a in rows]!=[a['pts'] for a in obs]: raise ValueError('unaligned supervision')
    y=np.array([0 if a['no_expansion_support'] else a['amplitude']/1297 for a in obs],np.float32)
    if not np.isfinite(y).all() or np.any((y<0)|(y>1)):raise ValueError('invalid teacher label')
    return x,raw,y


def fit(root):
    import torch
    from torch import nn
    data=json.loads((root/'dataset.json').read_text()); train=[load(r) for r in data['records'] if r['role']=='train']; vx,vr,vy=load(next(r for r in data['records'] if r['role']=='validation'))
    x,raw,y=map(np.concatenate,zip(*train)); mean=x.mean(0); scale=x.std(0).clip(.001,None)
    tensor=torch.from_numpy; x=tensor(((x-mean)/scale).clip(-8,8)); vx=tensor(((vx-mean)/scale).clip(-8,8)); raw,y,vr,vy=map(tensor,(raw,y,vr,vy)); torch.set_num_threads(1);torch.manual_seed(1201)
    net=nn.Sequential(nn.Linear(50,16),nn.ReLU(),nn.Linear(16,1));nn.init.zeros_(net[-1].weight);nn.init.zeros_(net[-1].bias);optim=torch.optim.Adam(net.parameters(),lr=.002,weight_decay=1e-6)
    best=None
    for epoch in range(1,401):
        gain=net(x).ravel().clamp(-.5,.5); pred=(raw*gain.exp()).clamp(0,1);loss=nn.functional.smooth_l1_loss(pred,y,beta=.002)+.00001*gain.square().mean();optim.zero_grad();loss.backward();optim.step()
        with torch.no_grad():
            err=float(((vr*net(vx).ravel().clamp(-.5,.5).exp()).clamp(0,1)-vy).abs().mean());
            if best is None or err<best[0]:best=(err,epoch,[p.detach().numpy().copy() for p in net.parameters()])
    pack=root/'package';pack.mkdir();w1,b1,w2,b2=best[2];np.savez(pack/'weights.npz',mean=mean,scale=scale,w1=w1.T,b1=b1,w2=w2.T,b2=b2)
    R.save(pack/'model.json',dict(schema=R.SCHEMA,status='experimental fitted candidate; not qualified',weights_sha256=C.sha(pack/'weights.npz'),renderer_sha256=data['renderer'],dataset_sha256=C.sha(root/'dataset.json'),input='rc-source grid [12,68,120] pooled 2x2 per channel plus log1p(1000*source_mean,source_m5); source-only',output='amount * clip(raw_source_capacity * exp(clip(mlp,-0.5,0.5)),0,1); J=1.6',reference='N1500 J1.6 H1000; no-support label 0',seed=1201,epochs=400,selected_epoch=best[1],selection='minimum validation normalized endpoint MAE',inference_sha256=C.sha(R.__file__),training_sha256=C.sha(__file__)))
    print('fitted',len(x),'frames; selected epoch',best[1],flush=True)


def evaluate(root, policy=None):
    data=json.loads((root/'dataset.json').read_text()); scores=[]
    for r in data['records'] if not (root/'scores.json').exists() else []:
        prefix=Path(r['prefix']); _,raw,y=load(r);rows,pred=R.predict(root/'package',prefix,1)
        def score(a):return float(np.abs(a-y).mean()*1297)
        scores.append(dict(title=r['title'],role=r['role'],frames=len(rows),native_amplitude_mae_nits=dict(model=score(pred),source_analytic=score(raw.clip(0,1)),fixed_endpoint=score(np.ones_like(y))),bounded=bool(((pred>=0)&(pred<=1)).all())))
    if scores:
        R.save(root/'scores.json',scores);print(json.dumps(scores,indent=2))
    r=next(r for r in data['records'] if r['role']=='test');s=r['source'];pref=Path(r['prefix']);amount=.375
    rows,model=R.predict(root/'package',pref,amount);flags=np.loadtxt(pref.parent/'flags.txt',dtype=int,ndmin=2); _,raw,y=load(r); teacher=C.rows(Path(r['teacher'])); rendered={}
    for label,v in [('model',model),('source-analytic',amount*raw.clip(0,1)),('fixed-endpoint',np.full_like(y,amount)),('teacher',amount*y)]:
        if policy and label!=policy:continue
        work=root/('example-'+label); receipt=work/'delivery.json'
        if receipt.exists():
            proof=json.loads(receipt.read_text()); path=work/'output.jsonl'
            if not proof['passes'] or proof['observations_sha256']!=C.sha(path) or proof['encoded_sha256']!=C.sha(work/'output.mkv'):raise ValueError('changed example delivery')
            result=C.rows(work/'output')
        else:
            result=R.render(work,s,rows,flags,v,amount)
        rendered[label]=dict(mean_abs_frame_mean_expansion_error_nits=float(np.mean([abs(a['amplitude']*a['formation_m5']-amount*b['amplitude']*b['formation_m5']) for a,b in zip(result,teacher)])))
        print('rendered',label,rendered[label],flush=True)
    R.save(root/('rendered-'+policy+'.json' if policy else 'rendered-comparison.json'),rendered)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('prepare','fit','evaluate','collect'));ap.add_argument('root',type=Path);ap.add_argument('--title',choices=[s[1] for s in SPLIT]);ap.add_argument('--policy',choices=('model','source-analytic','fixed-endpoint','teacher'));args=ap.parse_args()
    if args.stage=='collect':
        records=[json.loads((args.root/(title+'-record.json')).read_text()) for _,title,_ in SPLIT]
        if len({r['source']['source_sha256'] for r in records})!=len(records):raise ValueError('duplicate split source')
        R.save(args.root/'dataset.json',dict(schema='rc-provisional-amplitude-targets/1',records=records,renderer=C.sha(C.BIN/'state_aware_gpu.exe')))
    elif args.stage=='prepare': prepare(args.root,args.title)
    elif args.stage=='evaluate': evaluate(args.root,args.policy)
    else: fit(args.root)
