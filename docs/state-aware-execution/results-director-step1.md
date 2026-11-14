# Director step 1: observer v0 proof ( Alien vs Barbie, base vs JD4 )

`tools/state_aware/observe.py` (fixed this step): file-based decode (no pipe deadlock),
floored amp denominator `max(n_ref, 0.4)`, shadow-area gate `>= 1%`, sampled-peak keys
renamed `cll_sampled`/`fall_sampled`, per-frame `amp_p10/p50/p90 + amp_n`, per-shot
jsonl logs under `G:/state-aware/director/`.

4 s window per clip, every 8th frame (amp_n = 12). Observer cost ~1.0-1.5 s/frame
(numpy/scipy on 1920-wide float64; Teaser run: 1399-1534 ms/frame).

| clip | variant | shadow_area | amp (median) | amp p10/p50/p90 |
|---|---|---|---|---|
| Alien ROMULUS 29 s | base (F) | 0.333 | 1.025 | 1.016/1.025/1.033 |
| Alien ROMULUS 29 s | jd4 (D>J>F) | 0.333 | 0.317 | 0.279/0.317/0.652 |
| Alien ROMULUS 72 s | base (F) | 0.150 | 1.013 | 1.008/1.013/1.022 |
| Alien ROMULUS 72 s | jd4 (D>J>F) | 0.150 | 0.381 | 0.185/0.381/0.634 |
| Barbie Full Trailer 102 s | base | 0.0001 | NaN (gated) | - |
| Barbie Full Trailer 102 s | jd4 | 0.0001 | NaN (gated) | - |
| Barbie Teaser 27 s | base | 0.0002 | NaN (gated) | - |
| Barbie Teaser 27 s | jd4 | 0.0002 | NaN (gated) | - |

Verdict: the expected "JD4 amplifies shadow noise on Alien" did NOT reproduce.
JD4 *lowers* shadow high-frequency energy to ~0.3x of the SDR reference while base
passes it through at ~1.0x. The D deband stage before J smooths flat dark areas, so
there is less grain left to amplify. Barbie windows have essentially no shadow area
(<0.05%), so the metric correctly gates to NaN there.

Consequence for step 2: rule 1 (amp > 1.15 -> weaken) will never fire on these
windows since JD4 amp is already ~0.3. Step 2 still proceeds as a pipeline sanity
proof (multiplier plumbing + probe loop), but a real dark-grain trigger needs
either no-Deband orders or noisier dark clips. Not scored; numbers above are the proof.
