import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_candidate as R
import rc_teacher_pilot as T

WINDOWS = ('ad_astra', 'toy_story_5', '12_12_12', 'visionquest')
POLICIES = ('analytic', *R.RULES)
LIMIT = 1
STYLE = (1.25, True, .25, True, True)
DATASET = C.ROOT/'cmake-build-director/rc-v1/candidate-01/dataset.json'
SCRIPTS = (__file__, R.__file__, T.__file__)


def inputs(dataset, name):
    record = next(r for r in json.loads(Path(dataset).read_text())['records'] if r['title'] == name)
    prefix = Path(record['prefix'])
    for path, key in ((prefix.with_suffix('.features'), 'features'), (prefix.with_suffix('.jsonl'), 'analysis'), (prefix.parent/'flags.txt', 'flags')):
        if C.sha(path) != record[key]:
            raise ValueError(f'changed evaluation input: {path}')
    rows, _, raw = R.source_input(prefix)
    return record['source'], rows, np.loadtxt(prefix.parent/'flags.txt', dtype=int, ndmin=2), raw.clip(0, 1)


def protocol(work, policy=None, window=None):
    saved = json.loads((work/'protocol.json').read_text())
    if (saved['scripts'] != [C.sha(p) for p in SCRIPTS] or saved['renderer'] != C.sha(C.BIN/'state_aware_gpu.exe')
            or C.sha(saved['dataset']['path']) != saved['dataset']['sha256']
            or (policy and policy not in saved['policies']) or (window and window not in saved['windows'])):
        raise ValueError('evaluation protocol changed')
    return saved


def register(work, policies, compare, ceiling, recovery, dataset, windows):
    if set(windows) - {r['title'] for r in json.loads(dataset.read_text())['records']}:
        raise ValueError('window missing from dataset')
    work.mkdir(parents=True)
    R.save(work/'protocol.json', dict(
        schema='rc-contact-eval/4', scope='exact endpoint rules on windows outside the teacher pilot; no fitting',
        dataset=dict(path=str(dataset), sha256=C.sha(dataset)), windows=windows, policies=policies, amount=1, ceiling=ceiling,
        recovery_seconds=recovery, limit_pq=LIMIT, capture_every=T.EVERY,
        loss='worst signed 64x64-tile PQ-code contrast loss, formed minus decoded, over tiles containing source highlights',
        limited='frames whose rule hit persists in an all-zero-expansion probe are constraint-limited: planned at zero, every frame of their span scored',
        criterion='a rule passes with every sampled and limited-span loss within the limit, no rule hit outside limited frames and decoded peaks within the ceiling',
        compare=compare and dict(report=str(compare), sha256=C.sha(compare)),
        renderer=C.sha(C.BIN/'state_aware_gpu.exe'), scripts=[C.sha(p) for p in SCRIPTS]))


def search(work, name, rule):
    saved = protocol(work, rule, name)
    source, rows, flags, values = inputs(saved['dataset']['path'], name)
    root = work/name/f'{rule}-search'
    planned, probes, limited = R.safe_values(root, source, rows, flags, values, 1, rule, *STYLE, saved['ceiling'],
                                             envelope=lambda v: R.recovery(v, rows, flags, saved['recovery_seconds']))
    logs = [root/f'probe-{k}/render.log' for k in range(probes)] + ([root/'zero/render.log'] if limited.any() else [])
    seconds = sum(float(re.search(r'"total_seconds": ([\d.]+)', p.read_text())[1]) for p in logs)
    np.savez(work/name/f'{rule}.npz', requested=values, planned=planned, limited=limited)
    R.save(work/name/f'{rule}-search.json', dict(probes=probes, zero_probe=bool(limited.any()), limited=np.flatnonzero(limited).tolist(),
                                                renderer_seconds=seconds, frames=len(values), lowered=int((planned < values).sum())))
    print(name, rule, probes, round(seconds, 1), int((planned < values).sum()), int(limited.sum()), flush=True)


def measure(work, name, policy):
    saved = protocol(work, policy, name)
    source, rows, flags, values = inputs(saved['dataset']['path'], name)
    limited = np.zeros(len(rows), bool)
    if policy != 'analytic':
        with np.load(work/name/f'{policy}.npz') as planned:
            values, limited = planned['planned'], planned['limited']
    out = work/name/policy
    out.mkdir(parents=True)
    C.plan(out/'output.plan', source, rows, flags, [[float(v), 1] for v in values], amount=1, ceiling=saved['ceiling'])
    expected = [r['pts'] for r in rows]
    result = dict(window=name, policy=policy, **T.measure(out, source, expected))
    if limited.any():
        span = np.flatnonzero(limited)
        first, count = int(span[0]), int(span[-1]-span[0]+1)
        (out/'limited').mkdir()
        shutil.copy(out/'output.plan', out/'limited/output.plan')
        T.capture_render(out/'limited', source, expected, 1, first, count)
        result['limited_samples'] = T.score(out/'limited/output', source, C.rows(out/'limited/output'), 1, first, count)['samples']
    R.save(out/'result.json', result)
    samples = result['samples'] + result.get('limited_samples', [])
    print(name, policy, round(max(s['worst_loss_pq'] for s in samples), 3), round(result['decoded_max_channel'], 3), flush=True)


def report(work):
    saved = protocol(work)
    summary = {}
    for name in saved['windows']:
        summary[name] = {}
        for policy in saved['policies']:
            r = json.loads((work/name/policy/'result.json').read_text())
            samples = list({s['pts']: s for s in r['samples'] + r.get('limited_samples', [])}.values())
            summary[name][policy] = dict(contact_frames=sum(f['channel_ceiling_contact'] for f in r['frames']),
                                         guard_frames=sum(f['encoding_mean_loss_nits'] > 0 for f in r['frames']),
                                         mean_amplitude=float(np.mean([f['amplitude'] for f in r['frames']])),
                                         samples=len(samples), limited_samples=len(r.get('limited_samples', [])),
                                         over_limit=sum(s['worst_loss_pq'] > LIMIT for s in samples),
                                         max_worst_loss_pq=max(s['worst_loss_pq'] for s in samples),
                                         decoded_max_channel=r['decoded_max_channel'], cap_pass=r['cap_pass'])
            if policy in R.RULES:
                search = json.loads((work/name/f'{policy}-search.json').read_text())
                limited = set(search['limited'])
                summary[name][policy] |= dict(search=search, limited_frames=len(limited),
                                              rule_frames=sum(R.RULES[policy][1](f) for i, f in enumerate(r['frames']) if i not in limited))
    passes = {p: all(s[p]['over_limit'] == 0 and s[p]['cap_pass'] and s[p]['rule_frames'] == 0 for s in summary.values())
              for p in saved['policies'] if p in R.RULES}
    if saved['compare'] and C.sha(saved['compare']['report']) != saved['compare']['sha256']:
        raise ValueError('comparison report changed')
    R.save(work/'report.json', dict(protocol=C.sha(work/'protocol.json'), passes=passes, summary=summary))
    print(json.dumps(dict(passes=passes, summary=summary), indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('register', 'search', 'measure', 'report'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--window')
    parser.add_argument('--policy', choices=POLICIES)
    parser.add_argument('--policies', nargs='+', choices=POLICIES)
    parser.add_argument('--windows', nargs='+', default=list(WINDOWS))
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--compare', type=Path)
    parser.add_argument('--ceiling', type=float, default=1000)
    parser.add_argument('--recovery', type=float, default=0)
    args = parser.parse_args()
    if not (500 <= args.ceiling <= 2000 and 0 <= args.recovery <= 10):
        parser.error('ceiling outside 500..2000 or invalid recovery')
    if args.stage == 'register':
        register(args.work, args.policies, args.compare, args.ceiling, args.recovery, args.dataset, args.windows)
    elif args.stage == 'search':
        search(args.work, args.window, args.policy)
    elif args.stage == 'measure':
        measure(args.work, args.window, args.policy)
    else:
        report(args.work)


if __name__ == '__main__':
    main()
