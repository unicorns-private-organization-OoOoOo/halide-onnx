# Ingest v2 (2026-10-21)

- **Library:** 58 files in `G:\trailers`, 31 titles after grouping. One PQ file (VisionQuest #2 HDR) is regression-only. The Boy and the Heron is excluded: it is an 854×480 H.264 file labelled 4K.
- **Output:** `G:\state-aware\inventory-v2.json` (cut threshold 4, crop boxes) and `G:\state-aware\frames-v2\` (100 GB, 16-bit PNG, 1920 wide).
- **Frames:** 13,900 in total (train 10,620; validation 1,385; test 1,895).
- **Split (`tools/state_aware/split.json`):**
  - Train: 22 titles.
  - Validation: Stick S2, The Batman, Top Gun: Maverick, Toy Story 5, 2012.
  - Test: VisionQuest, The Odyssey, Alien: Romulus, Barbie.
- **Titles:** names are normalised (whitespace becomes `_`), so the two Hunger Games folders merge into one title.

## Letterbox crop
`cropdetect` is a GPL filter and is absent from the pinned LGPL FFmpeg SDK. The first inventory pass silently fell back to full frames. `inventory.detect_crop` now decodes keyframes only and takes the union of active rows and columns above luma 28/255 over the whole video; `extract.py` crops before scaling. Boxes found:

| Title | Container | Active picture |
|---|---|---|
| Civil War TLR-1 | 1920×1080 | 1920×1036 at y = 22 |
| Toy Story 5 TLR-1 | 1920×1080 | 1920×1036 at y = 22 |
| Hunger Games TLR-2 (1080) | 1920×1080 | 1920×1012 at y = 34 |
| Project Hail Mary TLR-4/6 | 1920×1080 | 1920×932 / 1920×960 |
| Project Hail Mary TLR-1/2/3 | 1920×876 | 1920×872–874 (2-row edge) |
| The End of Oak Street | 3840×2024 | 3836×2024 |

Because the box is a union over keyframes, a trailer that mixes aspect ratios keeps its widest frame. For example, Toy Story TLR-1 is named 1920x804 but has 1036 active rows.

## USB drive dropout
At 00:01 the WD Elements USB drive (G:) dropped off the bus. The event log shows disk 51 paging errors and NTFS 140. Four parallel full-resolution decodes were running alongside a sweep at the time. The volume reports healthy afterwards. Crop detection now runs serially and the joint sweep resumes from its records. Heavy parallel I/O on G: should be avoided.

## NVDEC exactness
I decoded 96 frames each of Hexed (8-bit HEVC), Oppenheimer (10-bit HEVC) and 2012 (H.264), on the CPU and forced through CUDA (`-hwaccel cuda -hwaccel_output_format cuda`, then `hwdownload`). The per-frame MD5 hashes are identical in all three cases. GPU decode is therefore bit-exact and could be used for extraction.

The speed gain was small on this measurement: 480 4K 10-bit frames took 18.7 s on the GPU against 21.5 s on the CPU, while extraction was loading the CPU. The work is likely I/O- or `-hwaccel` copy-bound. Not switched yet.
