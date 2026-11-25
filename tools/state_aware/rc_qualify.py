import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_candidate as R
import rc_teacher_pilot as T

CLIPS = {'dune_part_two': 'DUNE - PART TWO (2023) - Trailer [4K', 'a_quiet_place_-_day_one': '(2024) - Trailer [4K',
         'the_cat_in_the_hat': 'CATastrophe', 'the_end_of_oak_street': 'TLR-1'}
RUNS = (('dune_part_two', 1.), ('a_quiet_place_-_day_one', 1.), ('the_cat_in_the_hat', 1.), ('the_end_of_oak_street', 1.), ('the_end_of_oak_street', .5))
EXCLUDED = ('a_minecraft_movie', 'the_hunger_games_sunrise_on_the_reaping', 'hexed', 'f1_the_movie', 'project_hail_mary',
            'the_fantastic_four_first_steps', 'ad_astra', 'toy_story_5', '12_12_12', 'visionquest', '1992', 'top_gun_maverick')
EVERY, TAU, LIMIT = 48, .5, 1
STYLE = (1.25, True, .25, True, True)
SCRIPTS = (__file__, R.__file__, T.__file__, C.__file__)


def register(work):
    work.mkdir(parents=True)
    inventory = json.loads(Path('G:/state-aware/inventory-v2.json').read_text())['sources']
    clips = {}
    for title, match in CLIPS.items():
        hits = [s for s in inventory if s['title'] == title and s['role'] == 'sdr' and match in s['path']]
        if len(hits) != 1 or title in EXCLUDED:
            raise ValueError(f'ineligible clip: {title}')
        tags = json.loads(C.run([R.SDK/'ffprobe.exe', '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-of', 'json', hits[0]['path']], work/f'{title}.probe.log').stdout)['streams'][0]
        if any(tags.get(k) != 'bt709' for k in ('color_primaries', 'color_transfer', 'color_space')) or tags.get('color_range') != 'tv':
            raise ValueError(f'undeclared SDR colour: {title}')
        clips[title] = dict(path=hits[0]['path'], source_sha256=C.sha(hits[0]['path']), width=1920, crop=hits[0]['crop'], start=0, seconds=hits[0]['duration']+1)
    R.save(work/'protocol.json', dict(
        schema='rc-v1-qualification/1', scope='full-clip standalone qualification of the guard-rule amplitude controller; no fitting',
        clips=clips, runs=RUNS, excluded_titles=EXCLUDED, recovery_seconds=TAU, capture_every=EVERY, limit_pq=LIMIT,
        controller='amount x source-analytic capacity, lowered by the guard-free bisection with the recovery envelope; J1.6, H1000, chroma 1.25, PTW on 0.25, protections on',
        baseline='amount x source-analytic capacity through the same lossless reference delivery',
        gates=dict(delivery='coded-sample identity, decoded channel and Y at most 1000 nits, HDR tags and packet timing',
                   guard_free='no delivered frame with guard action or channel ceiling contact', convergence='search converges within 13 probes',
                   preservation='every captured frame within the 1-code worst highlight-tile loss'),
        report_only='amplitude against the baseline, within-shot amplitude steps, baseline loss, renderer time by stage',
        renderer=C.sha(C.BIN/'state_aware_gpu.exe'), scripts=[C.sha(p) for p in SCRIPTS]))


def protocol(work):
    saved = json.loads((work/'protocol.json').read_text())
    if saved['scripts'] != [C.sha(p) for p in SCRIPTS] or saved['renderer'] != C.sha(C.BIN/'state_aware_gpu.exe'):
        raise ValueError('qualification protocol changed')
    return saved


def seconds(log):
    return float(re.search(r'"total_seconds": ([\d.]+)', log.read_text())[1])


def step(work):
    clips = protocol(work)['clips']
    for title, amount in RUNS:
        source, clip, run = clips[title], work/title, work/title/f'a{round(amount*100):03d}'
        if not (clip/'flags.txt').exists():
            clip.mkdir(exist_ok=True)
            R.analyze(source, clip)
            return f'analyzed {title}'
        rows, _, raw = R.source_input(clip/'analysis')
        flags = np.loadtxt(clip/'flags.txt', dtype=int, ndmin=2)
        request = amount*raw.clip(0, 1)
        if not (run/'planned.npz').exists():
            planned, probes, limited = R.safe_values(run/'search', source, rows, flags, request, amount, 'guard', *STYLE, envelope=lambda v: R.recovery(v, rows, flags, TAU))
            if limited.any():
                raise ValueError(f'{title}: constraint-limited frames need per-frame scoring, which this full-clip protocol lacks')
            np.savez(run/'planned.npz', request=request, planned=planned)
            return f'searched {title} {amount}: {probes} probes'
        with np.load(run/'planned.npz') as saved:
            planned = saved['planned']
        if not (run/'controller/delivery.json').exists():
            R.deliver(run/'controller', source, rows, flags, planned, amount, *STYLE, capture=EVERY)
            return f'delivered {title} {amount}'
        for policy in ('controller', 'baseline'):
            prefix = run/policy/'output'
            if policy == 'baseline' and not (run/'baseline/rendered.json').exists():
                shutil.rmtree(run/'baseline', ignore_errors=True)
                (run/'baseline').mkdir()
                C.plan(prefix.with_suffix('.plan'), source, rows, flags, [[float(v), 1] for v in request], amount=amount)
                T.capture_render(run/'baseline', source, [r['pts'] for r in rows], EVERY)
                R.save(run/'baseline/rendered.json', dict(observations=C.sha(prefix.with_suffix('.jsonl')), encoded=C.sha(prefix.with_suffix('.mkv'))))
                return f'baseline {title} {amount}'
            if not (run/f'{policy}-score.json').exists():
                R.save(run/f'{policy}-score.json', T.score(prefix, source, C.rows(prefix), EVERY))
                return f'scored {policy} {title} {amount}'
    report(work)
    return 'done'


def steps(amplitude, cut):
    d = np.abs(np.diff(amplitude))[cut[1:] == 0]
    return dict(mean=float(d.mean()), p95=float(np.quantile(d, .95)), max=float(d.max()))


def report(work):
    saved = protocol(work)
    runs, passes = {}, True
    for title, amount in RUNS:
        run = work/title/f'a{round(amount*100):03d}'
        cut = np.loadtxt(work/title/'flags.txt', dtype=int, ndmin=2)[:, 0]
        probes = len(list((run/'search').glob('probe-*/probe.npz')))
        result = dict(frames=len(cut), shots=int(cut.sum()), search_probes=probes,
                      renderer_seconds=dict(analysis=seconds(work/title/'analysis.log'), search=sum(seconds(run/f'search/probe-{k}/render.log') for k in range(probes)),
                                            controller=seconds(run/'controller/render.log'), baseline=seconds(run/'baseline/render.log')))
        for policy in ('controller', 'baseline'):
            rows, score = C.rows(run/policy/'output'), json.loads((run/f'{policy}-score.json').read_text())
            amplitude = np.array([r['amplitude'] for r in rows])
            result[policy] = dict(mean_amplitude=float(amplitude.mean()), amplitude_steps=steps(amplitude, cut),
                                  guard_frames=sum(r['encoding_mean_loss_nits'] > 0 for r in rows), contact_frames=sum(r['channel_ceiling_contact'] for r in rows),
                                  samples=len(score['samples']), over_limit=sum(s['worst_loss_pq'] > LIMIT for s in score['samples']),
                                  max_worst_loss_pq=max(s['worst_loss_pq'] for s in score['samples']), decoded_max_channel=score['decoded_max_channel'],
                                  decoded_max_y=score['decoded_max_y'])
        delivery = json.loads((run/'controller/delivery.json').read_text())
        c = result['controller']
        result['gates'] = dict(delivery=delivery['passes'], guard_free=c['guard_frames'] == 0 and c['contact_frames'] == 0,
                               convergence=probes <= 13, preservation=c['over_limit'] == 0)
        passes &= all(result['gates'].values())
        runs[f'{title}@{amount}'] = result
    R.save(work/'report.json', dict(protocol=C.sha(work/'protocol.json'), passes=passes, runs=runs))
    print(json.dumps(dict(passes=passes, runs=runs), indent=1))


def main():
    parser = argparse.ArgumentParser(description='Registered full-clip RC-v1 qualification; run step until it prints done.')
    parser.add_argument('stage', choices=('register', 'step'))
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    print(register(args.work) if args.stage == 'register' else step(args.work), flush=True)


if __name__ == '__main__':
    main()
