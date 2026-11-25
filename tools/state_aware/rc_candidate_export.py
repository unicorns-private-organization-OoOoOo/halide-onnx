import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

import rc_candidate as R
from sd_net import conv, field, node, tensor, text, value_info


TOLERANCE = 1e-5
BATCH = 256


def graph(m):
    inv = (1/m['scale']).astype(np.float32); eye = np.eye(50, dtype=np.float32); w1 = m['w1'].T
    inits = [('std_w', np.diag(inv)[:,:,None,None]), ('std_b', -m['mean']*inv), ('lin_w', w1[:,:,None,None]), ('lin_b', m['b1']),
             ('edge_w', np.vstack((eye,-eye))[:,:,None,None]), ('edge_b', np.full(100,-8,np.float32)),
             ('excess_w', np.hstack((-w1,w1))[:,:,None,None]), ('excess_b', np.zeros(16,np.float32)),
             ('out_w', m['w2'].T[:,:,None,None]), ('out_b', m['b2'])]
    nodes = [conv(['x','std_w','std_b'],'z',[1,1],1,0), conv(['z','lin_w','lin_b'],'linear',[1,1],1,0),
             conv(['z','edge_w','edge_b'],'edge',[1,1],1,0), node('Relu',['edge'],['outside']),
             conv(['outside','excess_w','excess_b'],'excess',[1,1],1,0), node('Add',['linear','excess'],['h']),
             node('Relu',['h'],['hidden']), conv(['hidden','out_w','out_b'],'log_gain',[1,1],1,0)]
    body = (b''.join(field(1,2,n) for n in nodes) + text(2,'rc_amplitude_candidate') + b''.join(field(5,2,tensor(k,a)) for k,a in inits)
            + field(11,2,value_info('x',[1,50,1,BATCH])) + field(12,2,value_info('log_gain',[1,1,1,BATCH])))
    return field(1,0,6) + text(2,'scene-director') + field(7,2,body) + field(8,2,field(2,0,11))


def inputs(prefixes):
    parts = [R.source_input(p)[1:] for p in prefixes]
    return np.concatenate([x for x,_ in parts]), np.concatenate([r for _,r in parts])


def onnx_gain(model, x):
    opt = ort.SessionOptions(); opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=opt, providers=['CPUExecutionProvider'])
    padded = np.zeros((-(-len(x)//BATCH)*BATCH, 50), np.float32); padded[:len(x)] = x
    chunks = padded.reshape(-1, BATCH, 50).transpose(0, 2, 1)
    return np.concatenate([session.run(['log_gain'], {'x': np.ascontiguousarray(c).reshape(1,50,1,BATCH)})[0].ravel() for c in chunks])[:len(x)]


def fixtures(m):
    u, s = m['mean'], m['scale']; noise = np.random.default_rng(1201).uniform(-12, 12, (60, 50))
    return np.vstack((u, u+20*s, u-20*s, np.zeros(50), u+noise*s)).astype(np.float32)


def error(reference, raw, gain):
    return dict(log_gain=float(np.abs(gain-reference).max()), endpoint=float(np.abs(R.endpoint(raw,gain,1)-R.endpoint(raw,reference,1)).max()))


def export(package, prefixes):
    m = R.tensors(package); path = package/'controller.onnx'; model = graph(m)
    with path.open('xb') as f:
        f.write(model)
    x, raw = inputs(prefixes); measured = error(R.log_gain(m,x), raw, onnx_gain(model,x))
    if measured['endpoint'] > TOLERANCE:
        raise ValueError(f'ONNX parity failed: {measured}')
    receipt = dict(schema='rc-amplitude-onnx/2', onnx_sha256=R.C.sha(path), weights_sha256=R.C.sha(package/'weights.npz'), frames=len(x),
                   ops=['Conv','Relu','Add'], input=f'x [1,50,1,{BATCH}]: frames on the last axis, zero-padded; unstandardized pooled grid and log moments',
                   output=f'log_gain [1,1,1,{BATCH}], unclipped',
                   endpoint='amount*clip(source_capacity*exp(clip(log_gain,-0.5,0.5)),0,1); source_capacity=.6*203*m1/(1297*m5), 0 on empty support; J=1.6',
                   max_abs_error=measured, endpoint_tolerance=TOLERANCE, runtime=ort.__version__, export_sha256=R.C.sha(__file__))
    R.save(package/'export.json', receipt); print(json.dumps(receipt), flush=True)


def parity(package, probe, prefixes):
    m = R.tensors(package); onnx = package/'controller.onnx'; work = package/'parity'
    if R.C.sha(onnx) != json.loads((package/'export.json').read_text())['onnx_sha256']:
        raise ValueError('ONNX identity mismatch')
    x, raw = inputs(prefixes); fx = fixtures(m); x = np.vstack((x, fx)); raw = np.concatenate((raw, np.ones(len(fx), np.float32)))
    work.mkdir(); x.tofile(work/'x.f32'); weights = R.C.BIN.parent
    native = json.loads(R.C.run([probe, weights, work/'x.f32', work/'native.f32'], work/'probe.log', timeout=600).stdout)
    if native['model_sha256'] != R.C.sha(onnx) or native['rows'] != len(x):
        raise ValueError('compiled controller identity mismatch')
    out = np.fromfile(work/'native.f32', '<f4').reshape(len(x), 2); reference = R.log_gain(m, x)
    result = {k: error(reference, raw, v) for k, v in (('onnx', onnx_gain(onnx.read_bytes(), x)), ('cpu', out[:,0]), ('cuda', out[:,1]))}
    receipt = dict(schema='rc-amplitude-parity/2', frames=len(x)-len(fx), boundary_fixtures=len(fx), prefixes=list(map(str, prefixes)), onnx_sha256=R.C.sha(onnx),
                   probe_sha256=R.C.sha(probe), weights_sha256={b: R.C.sha(weights/f'rc_controller_{b}.weights.bin') for b in ('cpu','cuda')},
                   max_abs_error=result, endpoint_tolerance=TOLERANCE, passes=all(v['endpoint'] <= TOLERANCE for v in result.values()))
    R.save(work/'parity.json', receipt); print(json.dumps(receipt), flush=True)
    if not receipt['passes']:
        raise ValueError('native controller parity failed')


if __name__=='__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=('export','parity')); ap.add_argument('package', type=Path)
    ap.add_argument('prefixes', type=Path, nargs='+'); ap.add_argument('--probe', type=Path); args = ap.parse_args()
    if args.stage == 'export': export(args.package, args.prefixes)
    elif args.probe is None: ap.error('parity requires --probe')
    else: parity(args.package, args.probe, args.prefixes)
