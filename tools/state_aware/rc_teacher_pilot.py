import argparse
import json
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_candidate as R
import rc_preservation as P
from rc_temporal_response import decoded_frames

WINDOWS = ('hexed', 'f1_the_movie', 'project_hail_mary')
LEVELS = (0, .25, .5, .75, 1)
LIMITS = (.5, 1, 2, 4, 8)
EVERY = 24
BRIGHT = C.ROOT/'cmake-build-director/rc-v1/phase2/bright-720'
ROW_KEYS = ('pts', 'amplitude', 'endpoint', 'encoding_mean_loss_nits', 'channel_ceiling_contact', 'tone_ceiling_limited',
            'budget_limited', 'endpoint_limited', 'output_mean', 'delivery_mean', 'delivery_max_channel', 'delivery_max_y')


def reference(name):
    return BRIGHT/name/'delivery/h-1000/reference'


def folder(work, name, level):
    return work/name/f'v{round(level*100):03d}'


def register(work):
    work.mkdir(parents=True)
    R.save(work/'protocol.json', dict(
        schema='rc-teacher-pilot/1', scope='calibration-only option B premise test; no training targets or held-out titles',
        windows={n: dict(plan=C.sha(reference(n).with_suffix('.plan')), observations=C.sha(reference(n).with_suffix('.jsonl'))) for n in WINDOWS},
        levels=LEVELS, limits_pq=LIMITS, capture_every=EVERY, tile=64, ceiling=1000,
        renderer=C.sha(C.BIN/'state_aware_gpu.exe'), script=C.sha(__file__), metrics=C.sha(P.__file__),
        loss='worst signed 64x64-tile PQ-code contrast loss, formed minus decoded, over tiles containing source highlights',
        choice='largest level whose loss is within the limit; none is unresolved',
        content_dependent='resolved frames choose at least two different levels',
        analytic_sufficient='every resolved choice equals the largest level without channel ceiling contact'))


def capture_render(out, source, expected, every=EVERY, first=0, count=0):
    prefix = out/'output'
    w, h = R.dims(source)
    C.run([C.BIN/'state_aware_gpu.exe', '--input', source['path'], '--output', prefix.with_suffix('.mkv'), '--width', w,
           '--crop', ':'.join(map(str, source['crop'])), '--rc-plan', prefix.with_suffix('.plan'), '--rc-observe', prefix,
           '--rc-reference-delivery', '--rc-dump-every', every, *(['--rc-dump-first', first, '--rc-dump-count', count] if count else [])],
          out/'render.log', timeout=840)
    rows = C.rows(prefix)
    if [r['pts'] for r in rows] != expected or any(not r['delivery_emitted'] or r['delivery_profile'] != 'rc-lossless-left/1' for r in rows):
        raise ValueError('measured replay mismatch')
    return rows


def score(prefix, source, rows, every=EVERY, first=0, count=0):
    w, h = R.dims(source)
    stages = Path(f'{prefix}.stages')
    captured = C.captures(stages, w, h)
    slot = {i: k for k, i in enumerate(i for i in range(len(rows)) if i % every == 0 and i >= first and (not count or i-first < count))}
    if [int(c['pts']) for c in captured] != [rows[i]['pts'] for i in slot]:
        raise ValueError('capture alignment mismatch')
    tiles = {f'{x}_{y}': (x, y, min(x+64, w), min(y+64, h)) for y in range(0, h, 64) for x in range(0, w, 64)}
    samples, peak, decoded = [], [0., 0.], 0
    for i, frame in enumerate(decoded_frames(prefix.with_suffix('.mkv'), w, h, R.SDK/'ffmpeg.exe')):
        y = P.luminance(frame)
        peak, decoded = [max(peak[0], float(frame.max())), max(peak[1], float(y.max()))], i+1
        if i not in slot:
            continue
        images = captured[slot[i]]['images']
        formed_y = P.luminance(images[2])
        highlight = P.luminance(images[0].astype(np.float64)*203) > 203*.85**2.4
        eligible = {k: r for k, r in tiles.items() if highlight[r[1]:r[3], r[0]:r[2]].any()}
        loss = {k: p['reference_contrast_pq']-p['candidate_contrast_pq'] for k, p in P.patch_contrast(formed_y, y, eligible).items()}
        worst = max(loss, key=loss.get, default=None)
        samples.append(dict(index=i, pts=rows[i]['pts'], highlight_tiles=len(eligible), worst_tile=worst,
                            worst_loss_pq=loss[worst] if worst else 0., tiles_over={str(e): sum(v > e for v in loss.values()) for e in LIMITS},
                            highlight_Y_error_nits=P.stats(y-formed_y, highlight)))
    if decoded != len(rows) or len(samples) != len(captured):
        raise ValueError('decoded frame count mismatch')
    return dict(stages=C.sha(stages), decoded_max_channel=peak[0], decoded_max_y=peak[1], cap_pass=max(peak) <= C.ceiling(prefix.with_suffix('.plan')), samples=samples)


def measure(out, source, expected):
    prefix = out/'output'
    rows = capture_render(out, source, expected)
    return dict(plan=C.sha(prefix.with_suffix('.plan')), observations=C.sha(prefix.with_suffix('.jsonl')), encoded=C.sha(prefix.with_suffix('.mkv')),
                frames=[{k: r[k] for k in ROW_KEYS} for r in rows], **score(prefix, source, rows))


def run(work, name, level):
    protocol = json.loads((work/'protocol.json').read_text())
    if level not in LEVELS or name not in WINDOWS or protocol['script'] != C.sha(__file__) or protocol['renderer'] != C.sha(C.BIN/'state_aware_gpu.exe'):
        raise ValueError('pilot protocol changed')
    ref = reference(name)
    source = next(s for s in json.loads((BRIGHT/'manifest.json').read_text())['sources'] if s['name'] == name)
    out = folder(work, name, level)
    out.mkdir(parents=True)
    lines = ref.with_suffix('.plan').read_text().splitlines()
    lines[2:] = [' '.join([*line.split()[:3], str(level), line.split()[4]]) for line in lines[2:]]
    (out/'output.plan').write_text('\n'.join(lines)+'\n')
    result = dict(window=name, level=level, **measure(out, source, [r['pts'] for r in C.rows(ref)]))
    R.save(out/'result.json', result)
    print(name, level, round(max(s['worst_loss_pq'] for s in result['samples']), 3), round(result['decoded_max_channel'], 3), flush=True)


def report(work):
    results = {(n, v): json.loads((folder(work, n, v)/'result.json').read_text()) for n in WINDOWS for v in LEVELS}
    summary, frames = {}, []
    for n in WINDOWS:
        rows, _, raw = R.source_input(BRIGHT/n/'analysis')
        if [r['pts'] for r in rows] != [f['pts'] for f in results[(n, 1)]['frames']]:
            raise ValueError('analysis alignment mismatch')
        summary[n] = {str(v): dict(mean_amplitude=float(np.mean([f['amplitude'] for f in r['frames']])),
                                   guard_frames=sum(f['encoding_mean_loss_nits'] > 0 for f in r['frames']),
                                   max_guard_loss_nits=max(f['encoding_mean_loss_nits'] for f in r['frames']),
                                   contact_frames=sum(f['channel_ceiling_contact'] for f in r['frames']),
                                   mean_worst_loss_pq=float(np.mean([s['worst_loss_pq'] for s in r['samples']])),
                                   max_worst_loss_pq=max(s['worst_loss_pq'] for s in r['samples']),
                                   decoded_max_channel=r['decoded_max_channel'], cap_pass=r['cap_pass'])
                      for v, r in ((v, results[(n, v)]) for v in LEVELS)}
        for j, s in enumerate(results[(n, 0)]['samples']):
            per = [results[(n, v)] for v in LEVELS]
            loss = [r['samples'][j]['worst_loss_pq'] for r in per]
            amplitude = [r['frames'][s['index']]['amplitude'] for r in per]
            contact = [r['frames'][s['index']]['channel_ceiling_contact'] for r in per]
            choice = {str(e): max((v for v, l in zip(LEVELS, loss) if l <= e), default=None) for e in LIMITS}
            frames.append(dict(window=n, pts=s['pts'], analytic=float(raw[s['index']]), loss_pq=loss, amplitude=amplitude, contact=contact,
                               contact_free=max((v for v, c in zip(LEVELS, contact) if not c), default=None), choice=choice))
    verdict = {}
    for e in map(str, LIMITS):
        resolved = [f for f in frames if f['choice'][e] is not None]
        cut = [f['amplitude'][-1]-f['amplitude'][LEVELS.index(f['choice'][e])] for f in resolved]
        verdict[e] = dict(unresolved=len(frames)-len(resolved), chosen={str(v): sum(f['choice'][e] == v for f in resolved) for v in LEVELS},
                          constrained_by_window={n: sum(f['choice'][e] < 1 for f in resolved if f['window'] == n) for n in WINDOWS},
                          mean_amplitude_cut_nits=float(np.mean(cut)) if cut else None, max_amplitude_cut_nits=max(cut, default=None),
                          content_dependent=len({f['choice'][e] for f in resolved}) > 1,
                          analytic_sufficient=all(f['choice'][e] == f['contact_free'] for f in resolved))
    R.save(work/'report.json', dict(protocol=C.sha(work/'protocol.json'), summary=summary, verdict=verdict, frames=frames))
    print(json.dumps(verdict, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('register', 'run', 'report'))
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--window')
    parser.add_argument('--level', type=float)
    args = parser.parse_args()
    if args.stage == 'register':
        register(args.work)
    elif args.stage == 'run':
        run(args.work, args.window, args.level)
    else:
        report(args.work)


if __name__ == '__main__':
    main()
