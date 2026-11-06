# PsychoV feature design

## Coordinates (review §1, §3)
Fixed D65 anchor `a = 0.18 × 203 = 36.54 nits Stockman(D65)`; per-pixel
`q = l/a`, `r = Yf(l)/Yf(a)` (anchor's own Yf — custom anchors normalize
correctly), A2 `(X,Z)`, `rho`, `chi = rho/max(r,eps)`. 36.54-nit neutral
D65 gives q = r = 1. Optional source-neutral-mean path (ablation, NOT
ShotWhite — no held/log-domain state): mean source white-mask XYZ → Y=1 →
CAT16 → inverse → XYZ → Stockman at 36.54 nits. Candidate's own white never
used. D65 diagnostics always retained.

Pinned from reviewed snapshot equations (Lopez, MIT, RenoDX
`psychov/test30.hlsl`); CAT16/BT.2020 are standard published colorimetry.
No code copied — attribution in module docstring/provenance.

## Masks and statistics
Intensity-valid pixels (finite positive cones and usable level on both sides)
contribute to white-tint and Yf placement. Purity growth additionally requires
source chi above its floor; a neutral candidate remains measurable colour loss.
Hue-angle statistics require defined hue on both sides. Neutrals still
participate in tint/Yf measurements. The near-white vector is
`||(Xc,Zc)/r_c − (Xs,Zs)/r_s||` (per-side normalization → intensity-invariant).

## Features (16 aggregates × value/avail = 32 ML columns)
Global/skin/sky `chi` log-growth, near-white vector + chi abs diff,
skin/sky circular drift (+skin |Δθ| p95), Yf-placement log2 ratio in
dark/mid/high source bands (proxy, not JND), over-range overflow fraction /
magnitude at explicit TARGET_PEAK=1000 nits (diagnostic, NOT exact A2
projection), source-neutral-normalized scene `chi` growth + near-white
vector (vary per candidate; shared anchor shifts both q sides).

Missing → ML slot 0.0 + avail 0.0 (documented NOT zero error); diagnostics
carry raw nulls + valid counts. Per-feature valid-frame aggregation, never
silently dropping a decision. Width (32) coordinated with AblationRunner.

## Damage helpers
`purity_scale` (q′=r+δ(q−r)) and `hue_rotate_q` (fixed-(r,ρ), α-weighted)
from the review for unit tests only; NOT ablation damage labels. Existing
`loupe.damage` applied feature-only, same masks/frames.

## Artifact
`{feature_names, decisions:[{id,features:[[...],...],diagnostics}], provenance}`
keyed exactly to v5 decisions (pairs A/B, slider 7 levels, clean/damage);
labels owned by runner. Extraction:
`python psychov_features.py --cache <v5> --out psychov-features.json --threads 1`.
