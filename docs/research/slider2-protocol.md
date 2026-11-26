# Slider session 2: per-shot colour and white

Status: pre-registered 2026-11-26; rendered and assembled 2026-11-27; not yet rated. The machine-readable record is
in `G:/state-aware/slider2/key/`:
- `preregistration.json`, sha256 `10e3527a39e44040c31bc585fb2fca9043e026e7f4fb1bc72b35365830c1368f`;
- `shots.json`, sha256 `7df9c50c08956c0e0e0eb819ad6f2155fb7ea628978c4c5c90ad21b82e3b3cd8`;
- `amendment-1.json`, sha256 `5213b0b7c8828c414d4e1bdedb5dec99bdc860580d9c5285a8667bbd248338a6`;
- `confirmation-1.json`, sha256 `05e9393acb827d5d8811071cdf8a50444faa316314827e2f1d9090fc981913ca`;
- `amendment-2.json`, sha256 `88baa28b99b7412cfad4f176b8445b27ffcc881ff56fdfe76c38cc642eea50c4`.

Tools: `tools/state_aware/slider2_session.py` (plan, amend, render, assemble, score) and `slider_grid_view.py` with
`slider_grid_view.lua`.

## Why

The user chose D2 (b) on 2026-11-26: per-shot colour learned from the user's own absolute choices
([calibration](colour-gates-calibration.md)). Two things are missing before any fit:
- Path to White evidence. Every earlier session tied PTW strength to look.
- Whether per-shot picks repeat. Retest 1's ten repeats gave 0.090 as pre-registered and 0.067 without the
  recognised one, which cannot decide it ([results-retest1.md](results-retest1.md)).

## Shots

- **Films:** the six brightness2 films, none ever colour-rated: Arrival, Lord of War, Ratatouille, Sicario, The
  Revenant and The Secret Life of Walter Mitty.
- **Selection:**
  - brightness2's segment rule: at least 300 s after content start and 600 s before content end, at least 6.5 s
    long, starting 0.25 s after the cut;
  - at least 300 s from every brightness2 and brightness3 window, and outside the long-form segments widened by
    300 s;
  - ranked by a seeded hash, five per film at least 300 s apart;
  - each shot passes brightness2's 144-frame timing and crop proofs.
- **Why 300 s apart:** retest 1 used 600 s. With the exposure exclusions, Walter Mitty has only four positions
  600 s apart.
- **Colour signalling:** Arrival, Ratatouille, The Revenant and Walter Mitty lack complete colour tags and are read as
  BT.709 limited range under the user's brightness2 authorization. Sicario and Lord of War signal it.

**Amendment 1** (before any affected render and any rating): every shot uses its film's crop.
- **Problem:**
  - The registered per-shot crops came from brightness2's rule, which treats dark rows and columns as borders. It cut
    picture on x04 and x08 (Arrival: shell underside, dark field), x06 (Ratatouille: dark set) and x24 (Lord of
    War: tops of heads). Evidence: `key/evidence/amendment-1-crops.png`.
  - The registered film crops of Lord of War and Walter Mitty miss their letterbox.
- **Rule:** each film's crop is the union of all its per-shot crop proofs in slider 2 and brightness2/3. A dark scene
  can only shrink one detection, never the union. This matches slider 1 and retest 1, which used one crop per film.
- **Result:** Arrival 3840×1608, Lord of War and Walter Mitty 1920×804 at y=136, Ratatouille 3840×1606, Sicario
  1920×800, The Revenant 1920×1080 (open matte). 13 of 30 shots change; x02, the only shot rendered by then,
  does not.

## Renders

- **Source windows:** each shot's 144 source frames are copied losslessly (libx265) to the local disk. The copy is
  verified frame by frame against the film and tagged BT.709 limited range. The renderer re-hashes its input on
  every plan load, which is why the windows are local.
- **Grid:** chroma 1.0, 1.1, 1.2, 1.3, 1.4, 1.5 (the approved control range) × PTW strength 0, 0.25, 0.5, 0.75,
  1.0, so 30 cells per shot.
- **Cells:**
  - RC-v1 analysis runs once per shot.
  - Each cell is an RC reference delivery through the qualified guard-rule controller: amount 1.0, ceiling 1000,
    protections on, `--rc-guard-control 0.5`.
  - Each cell is verified by `rc_candidate.verify`: replay identity, decoded bounds, HDR tags and timing.
  - The guard can lower a frame's brightness where more colour would hit the channel ceiling. A pick therefore
    includes what that colour setting would actually deliver.
- **Viewing copies:**
  - HEVC Main10 NVENC CQ16, as in slider 1 and retest 1. Chroma stays left-sited as delivered.
  - Every cell of a shot carries the same HDR10 metadata. MaxCLL and MaxFALL are the ceilings of the shot's largest
    per-frame output maximum and mean over all 30 cells.
  - Checks: `render_calib2.probe_output` verifies codec, tags, geometry, frame count and the SEI on key frames,
    and each copy to G: is digest-checked.
- **Result (2026-11-27):** all 30 shots `hdr_verified`, with 900 of 900 cells passing delivery verification, in
  9.9 hours of serial rendering. MaxCLL per shot ranges from 38 to 982 nits. The set takes 5.0 GB.

## Verification before rendering the set

- **x02 test render (Ratatouille):** all 30 cells passed delivery verification, in 23 minutes. MaxCLL rose from 618
  to 641 nits with chroma. The guard did not lower any frame in this shot.
- **Viewing transcode:** 48 frames of a lossless RC delivery through the same settings give 59 dB PSNR on Y, U
  and V, so no colour conversion is hidden in it.
- **Partly tagged films:** The Revenant tags only range and matrix. Its first window (x12) carried BT.709 primaries
  and transfer only inside the HEVC stream; its MKV Colour element listed matrix and range alone, and the renderer
  refused the source. Windows now declare all four on the frames (`setparams`), as registered. x02 and x04
  (Ratatouille and Arrival tag only range) and x09 (Sicario, fully tagged) were extracted before the fix and passed
  the same check, which requires the renderer to read all four as BT.709 limited. The frame check still proves
  every window identical to the film.
- **Viewer dry run** on the real mpv window, using x02 under a dry-run ID: the seeded start cell, all four arrows,
  both marks with their bars, the logged record, resume and stop each behaved as designed.
- **ReShade:** the user's ReShade install injects into mpv through `C:\mpv\dxgi.dll` and draws an "SDR Analysis
  (gamma2.2)" overlay over the picture and the OSD. The user ruled it off for rating on 2026-11-26.
  - The viewer runs mpv from a hard-linked mirror of `C:\mpv` without the proxy, reading the user's
    `portable_config`.
  - A test playback and a second dry run left ReShade's log untouched.
  - `RESHADE_DISABLE_GRAPHICS_HOOK` crashed mpv on start, so it is not used.

## Sittings and task

- **Sitting 1:** three shots per film, 18 in total.
- **Sitting 2:** at least one day later. Two new shots per film plus every sitting-1 shot again under new neutral
  IDs, 30 in total.
- **Blinding:** neutral IDs, seeded order and seeded start cells; position bars without values; a fixed window
  title.
- **Amendment 2** (2026-11-27, before any rating): a verification printout showed part of the first sitting-2 key
  (b01–b22) in the session transcript, whose render log also names each shot's sitting. That assembly is void (kept
  as `key/sitting2_key.voided.json`). Sitting 2 was re-assembled with seed 202611272 in place of `SEED + 2`; no
  neutral ID maps to the same shot as before. Sitting 1 is unchanged. The new key is not displayed before scoring.
- **Keys:**
  - Left/Right colour, Up/Down white, Enter accepts.
  - `r` marks a clip recognised from an earlier sitting.
  - `n` marks that the white control made no visible difference.
- Same room and brightness as slider session 1 (normal room), Windows HDR on, ReShade off.

## Rules, fixed before rating

- **Exclusion:** a repeat whose sitting-2 viewing is marked `r` is excluded.
- **Chroma repeatability:** mean |sitting-2 − sitting-1 pick| over kept repeats.
  - At most 0.05: learnable. At least 0.08: not learnable per shot. Between: inconclusive.
  - This is retest 1's rule, unchanged.
- **White repeatability:** the same metric, also reported without repeats marked `n` in either viewing.
  - At most 0.125: learnable. At least 0.2: not learnable per shot.
  - This is retest 1's rule in grid steps (0.5 and 0.8 of 0.25). The user confirmed it on 2026-11-26, before any
    rating (`key/confirmation-1.json`).
- **Report-only:**
  - the constant-predictor error of first picks;
  - drift between sittings;
  - medians per film;
  - counts of `n` marks and of censored picks.
- **Fitting:** picks join slider 1 and retest 1 as colour preference data. Any fit is pre-registered separately
  before it starts, with leave-one-title-out evaluation against the constant predictor.
