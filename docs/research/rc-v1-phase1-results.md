# RC-v1 phase 1: native prerequisite evidence

2026-11-16. Implementation and verification under the approved v4 scalar-controller direction.
This is a native prerequisite result, not a trained/qualified RC or a new production default.
Gate 1 passed for the pinned native evaluation contract. Final boundary checks passed and
`cmake-build-director/rc-v1/phase1/identity.json` records the source/binary/package identities.

## Verified

- Independent explicit PTW strength reaches every native premap caller. Legacy omission retains the
  LOOK law; RC observation/plan mode selects 0.25 independently. The actual GPU smoke proved the
  no-override RC value stays 0.25 at chroma requests 1.0 and 1.5.
- `v4_shotwhite_parity` is enabled and passed. Twelve device/CPU/reference states cover valid EMA,
  fallback/recovery, shot-start black, flash hold and cut precedence. The old inverted hold and
  fallback confidence/Y defects are repaired; no threshold was loosened.
- PTW controls passed native/reference checks at k=0/0.25/1. Maximum premap RGB difference was
  2.110404e-6 (gate 1e-5); handoff 2.169380e-5 (gate 5e-5). Fixed-k premap difference between chroma
  requests was exactly zero. On/zero was identity tint but retained nontrivial handoff; Off differed.
- Source-only feature and histogram parity passed eighteen fixtures across 240x136, 257x145 and
  480x272. Maximum normalized feature error was 3.548063e-7. Black, uniform grays, ramp bin edges,
  random RGB and green fixtures cover coefficients, bins, full-grid boundary extents and invalid
  source rejection. Global moments pass 2e-6 absolute; histogram counts pass 2e-6 and scores 2e-5.
- RC intent/output/source-history tests passed: direct-input semantics, exact zero override, invalid
  values, first reset, flash versus sustained change, checkpoint reconstruction and job reset.
  The cut/flash classifier is a declared TV/return policy, not a semantic scene-boundary oracle.
- Native GPU smoke passed on moving synthetic content and a real face-image sequence encoded as
  explicitly signalled SDR. Sixteen-frame full processing and eight emitted frames after identical
  preroll have byte-identical diagnostic PQ pixels and identical per-frame state/control records.
  The face sequence exercised positive detections/coverage at the existing cadence, including a
  cut before the next face update; white flash hold was exact. No skin policy change or review.
- Source hash, exact PTS, first reset, NaN operating controls, plan version, geometry and output-window
  mismatch rejection passed. Output HDR signalling was BT.2020/PQ/NCL. Finite/nonnegative float
  output and budget/ceiling guards passed on these fixtures; decoded 4:2:0 caps are not qualified.
- Existing Session branching CPU/CUDA checks passed. The rebuilt YuNet CPU Session test passed
  exact-weight integrity, wrong key/fingerprint/tag/blob rejection, tensor contracts, lifecycle and
  real detector sample checks. HXM/descriptor validation was not weakened.

## Failures found and addressed

1. New diagnostic float32 sequential sums exceeded the source-moment gate on a uniform frame.
   Double accumulation now supplies FP32 moments. Near-constant variance cancellation was likewise
   repaired with double mean/square sums. Neither failure was hidden by widening its failing gate.
2. The histogram reference initially evaluated exact neutral bin boundaries with a float64
   coefficient sum slightly below one. The specified native domain is FP32; the reference now
   rounds luminance to that domain before binning. Colored fixtures remain in the parity matrix.
3. The synthetic encoder omitted intended primaries/transfer VUI tags despite its option values.
   Strict RC source validation rejected it. The fixture now writes explicit H264 metadata and checks
   it before the renderer runs. The source validator was not relaxed.
4. The retained YuNet test binary embedded the pre-relocation sample path. Rebuilding its own target
   fixed the path; the resulting test passed. No sealed records or old source paths were rewritten.
5. A native smoke stalled. The existing encoder worker could exit on exception without waking a
   producer blocked on a full queue. Its queue now closes with the original exception; a regression
   proves blocked producers wake and receive it. Subsequent bounded full native smoke passed.
   This is a correctness fix, not proof that every earlier timeout had that cause.

## Limits and operating observations

One resource inspection found 91% physical RAM in use (1.38 GiB free) and C: had about 14 GiB free.
An owned rebuild was stopped; no unknown processes were killed. Subsequent builds/checks were
serial under the existing Windows Job supervisor, 768 MiB commit cap, 10% CPU, one logical CPU,
BelowNormal and at most 900 seconds, with whole-tree cleanup. No timing collected under these
conditions is a throughput benchmark. Native debugger attachment was unavailable (only debugpy).

Builds emitted existing MSB8028 shared-intermediate warnings. No build tree cleanup was attempted.
No model fitting, teacher generation, calibration campaign, media review or application work ran.

## Goal review

Reviewed `docs/GOAL.md` and the archived text supplied as `docs/state-aware-execution/goal.md`.
The implementation keeps analytic D>J>V, explicit source/tensor domains, original-source budget,
bounded learned authority, downstream diagnostics and quality-versus-cost evaluation. It does not
revive v3, per-tile maps, order search, uncalibrated artifact objectives or preference labels. Joint
model usefulness remains a calibration/evaluation question; native plumbing alone does not prove it.

## Evidence locations

`cmake-build-director/rc-v1/phase1/`:

- `check-0.log`, `ptw-control-parity.json`, `final-check-1.log`
- `source-feature-parity.json`, `final-check-0.log`
- `native-smoke-r3/result.json`, `face-lifecycle/result.json`, their plans/logs/metadata/PQ samples
- `session-hxm-final.log`, `rc-contract-final.log`
- `encoder-fix-0.log`, `encoder-fix-1.log`, `state-proof-0.log`, `state-proof-1.log`
- `identity.json` binds the final native profile sources, executables and detector HXM.
- Failed build/check records remain alongside the passing results; historical research is untouched.
