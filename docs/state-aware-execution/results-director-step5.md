# Director step 5: shots, v3 runtime params, edge-gain trigger, rule 2, review pair

## 1. Shot detection (`tools/state_aware/shots.py`)

Histogram + structure difference on 480x270 source luma; flash guard skips
single-frame spikes. Logs `<title>_shots.json` with cuts + shot spans to
`G:/state-aware/director/`; thumbnails for 5 shots per trailer in
`G:/state-aware/director/cuts/`.

- Alien ROMULUS trailer: 85 cuts / 86 shots. Spot thumbs (shots 0,1,5,20,40)
  are all genuine distinct shots.
- Barbie Full Trailer: dense cuts with burst false-cuts around t=17-18 s and
  t=33-35 s (frames 425-435, 793-801: strobe/flash sequences the guard misses).
  Thumbs for shots 0-4 confirm real cuts at 5.0/6.0/11.0/11.2 s; shot4_11.7s is
  inside the strobe burst — likely a false cut.
- Misses/false cuts not exhaustively quantified; strobe handling is the gap.
- Per-shot observer jsonl keyed by shot id: NOT done — logs remain per-window.

## 2. v3 runtime params (`look`, `amp_max` inputs on sa_formation)

`state_aware_stream` takes `[LOOK] [AMP_MAX]` (defaults 1.25/700);
`chain_main` passes defaults. JD4 joint rule untouched (its N=700/P=1000/B=1.1x
assumptions are budget-side, independent of formation look).

- Bit-identity: new Release exe defaults vs old main exe on Alien 29 s, 48 frames:
  md5 4ac4eb99f776 both — IDENTICAL.
- Look direction (Alien 29 s): look 1.0 vs 1.25 gives outside_709 0.0 vs 0.0032,
  outside_p3 0.0 vs 0.0004; apl_ratio 1.0353 both (budget respected, <= 1.1).
- Barbie 44 s: outside_709 0.0514 (1.25) -> 0.0002 (1.0); apl 1.0796 both.

## 3. Step 5a: edge/flat dark HF gain split (primaries-fixed, raw energies)

| clip | base edge (n_ref->n_out, ratio/p90) | JD4 edge | base flat | JD4 flat |
|---|---|---|---|---|
| Alien 29 s | 2.087->2.089, 1.001/1.001 | 2.087->2.635, 1.252/1.279 | 0.566->0.573, 1.012 | 0.566->0.187, 0.337 |
| Alien 72 s | 1.802->1.803, 1.001/1.002 | 1.802->2.198, 1.220/1.316 | 0.838->0.842, 1.005 | 0.838->0.294, 0.425 |

JD4's edge-pixel dark gain (1.25/1.22, p90 1.28/1.32) is clearly above base
(1.00) — the "JD4 sharpens source blocks" signal. Observer now reports
`edge_gain`/`flat_gain`; `direct.py` trigger switched to edge_gain > 1.15.
Crops (base|JD4 tone-mapped + raw PQ npz) in `G:/state-aware/director/crops/`:
alien29 f10 (32.33 s), f11 (32.67 s); alien72 f11 (75.67 s), f10 (75.33 s).

Probe loop with edge trigger: Alien 29 emult 1.0->0.64, edge 1.252->1.143;
Alien 72 emult 1.0->0.64, edge 1.220->1.096; Barbie 27 emult 0.64, edge 1.238->1.149
(edge_gain needs no shadow gate, so it fires on bright clips too).

## 4. Rule 2 (look step-down on outside_709 > 0.02): FIRES on Barbie 44 s

look 1.25 -> 1.15, out709 0.0514 -> 0.0091 (under threshold, loop stops after
2 probes). apl_ratio 1.0796 unchanged (budget respected).

## 5. Review pair (user request, Barbie 44 s)

- `G:/state-aware/director/review/barbie_full44_JD4.mkv` (copied from AB, jd4=A)
- `G:/state-aware/director/review/barbie_full44_SD.mkv` (D>J>F, emult 1.0, look 1.15)
- Verified: 1920x960, 24000/1001, 9.969 s, smpte2084/bt2020, MaxCLL 698/MaxFALL 111 both.
- README.txt quotes the rule2 decision trace.
- Deleted alien29_SD.mkv (wrong-source render); alien29_JD4.mkv kept.

Observer speed note: subsample-first rewrite + hoisted float32 matrices
(kept Y-based gamut tol); current ms/frame not re-measured this step.
