# Overnight data work (OvernightData)

## Contract freeze
- `cmake-build-director/overnight-v1/contract.json`: v5 manifest freeze — 26 canonical title groups, regroup errors: none, v5 ratings/slider hashes, model file hashes, evaluation scope (nested held-title groups, same as v5).
- Pretraining exclusions: all 26 rated/slider groups + `blade_runner_2049`, `inside_out_2`, `wonka`, `the_batman`, `top_gun_maverick`, `black_panther_wakanda_forever` (validation/test/nevertrain). Eligible selfsup titles (10): `12_12_12`, `1917`, `1992`, `agatha_all_along`, `ahsoka`, `clayface`, `hexed`, `project_hail_mary`, `the_beekeeper_2`, `the_end_of_oak_street`.

## Self-supervised dataset
- `cmake-build-director/overnight-v1/encoder-data/dataset.json` + `images/<title>/scene_NNN/frame_*.png` + `_resume_state.json` (resumable per-pair).
- Input: fixed 160x96 RGB uint8, aspect-fit LANCZOS + black pad (per-image params in records). No colour jitter, no cross-cut positives.
- Pairs: 649 total (586 ssl_train / 63 ssl_val), 649 scenes, all 10 titles; largest title project_hail_mary 162 = 25.0% of shipped final (iterative 25%-of-final cap, whole scenes, deterministic order).
- Rejections: 5 content-change gate (MAD>60 on 160x96 views, flash/large-change heuristic, declared not a cut guarantee), 5607 ineligible-title frames skipped, 0 unreadable/geometry/single-scene.
- Collision repair: 16 multi-source (title,scene,frame) keys (multi-trailer titles); affected paths now carry an 8-hex source hash and pair_ids a src tag; rebuilt serially from frames-v2; all 649 kept sha_a/b validated against cached PNG bytes; 523 stale dropped-pair files deleted total.
- Convention (verified against loupe.py:504-506/530/546): **S-arrays only** — 53 pair via `pairs[] S`, 20 slider via `sliders[] S`, 50 damage via `shots[] S`. A/B/H are converter HDR renders, never cached here.
- Verified: all 123 source paths + decode identities match the exact S lookup; all identities role=`sdr`; per-record provenance (manifest entry, original source, start/crop, decode role/ss/input/vf) is input-derived, not a literal label.
- Earlier B-array mix-up was deleted and rebuilt; GPU handoff held until this verification passed.
- Quantization caveat: frames-v2 includes 16-bit RGB PNGs; Pillow retains the high byte when preparing the 8-bit training views. Rated-source uint16 arrays use rounded division by 257 at export, differing by at most one 8-bit code. Pretraining resizes from 1920-wide stills; rated sources were first decoded to 640 wide. The common 160x96 aspect-fit/padding does not make these upstream paths identical. The frozen dataset's earlier note calling frames-v2 PNGs 8-bit is incorrect; the dataset bytes remain unchanged to preserve checkpoint provenance.

## Schema for SceneEncoder
- `dataset.json`: `{root, input_shape:[96,160,3], dtype:uint8, colorspace:RGB, transform, splits:{ssl_train,ssl_val}, pairs:[{pair_id,split,title,canonical_group,source,scene,frame_a,frame_b,frame_gap,path_a,path_b,sha_a,sha_b,src_bit_depth,src_size,preprocess,pair_mad,correlated_shot_sample}], stats, eligible_titles}`.
- Comparison refs: `{decision_id,kind,role:frozen_S_array_middle_frame,source_array,frame_index,shape,dtype,sha256,cache_file,decode_identity,provenance}`.

## Hand-off
- Dataset paths/counts messaged; G: read ownership retained through verification, now released — media reads done, all further work is local C:.
- No model fitting, no native builds/tests. No commit (parent coordinates).
