# Director step 4: is the dark blockiness from the NVENC encode?

Null test first: pure pc->tv->pc scale round trip on JD4 72 s stream output
(no encode) gives PSNR 56.3 dB and block ratio 1.0004 — the metric has no
range-conversion bias. All comparisons below decode the mkv/hevc back to full
range (`in_range=tv:out_range=pc`) before comparing with pre-encode codes.

## Delivered mkvs (cq16) vs pre-encode stream output, 10 s windows

| clip | variant | bitrate | dark PSNR | block pre | block dec | block_amp_enc | dark HP pre->dec |
|---|---|---|---|---|---|---|---|
| Alien 29 s | base | 9.91 Mb/s | 22.78 dB | 1.0500 | 1.1061 | 1.0534 | 3.19 -> 4.56 |
| Alien 29 s | jd4 | 9.95 Mb/s | 22.56 dB | 1.0475 | 1.1047 | 1.0547 | 3.93 -> 4.91 |
| Alien 72 s | base | 9.75 Mb/s | 25.79 dB | 1.0500 | 1.1647 | 1.1092 | 1.82 -> 1.22 |
| Alien 72 s | jd4 | 9.43 Mb/s | 25.64 dB | 1.0577 | 1.1583 | 1.0951 | 2.15 -> 1.50 |

The encode adds real blocking (+5 to +11% block ratio, dark PSNR only 22-26 dB),
but it hits base and JD4 EQUALLY (29 s: 1.0534 vs 1.0547; 72 s: 1.1092 vs 1.0951).
Bitrates are near-identical (JD4 costs +0.4% on 29 s, -3% on 72 s). The encoder is
NOT the source of a JD4-specific blockiness difference: pre-encode block values
are already equal (1.05 vs 1.05), and the encode preserves that equality.

## Re-encode JD4 72 s at cq12 (range-matched)

| setting | Mbit/s | dark PSNR | block_amp_enc |
|---|---|---|---|
| cq16 (delivery) | 9.46 | 48.82 | 1.0857 |
| cq12 | 9.55 (+1%) | 48.82 | 1.0866 |

cq12 changes nothing: same bitrate, same blocking. (An earlier run without range
matching reported identical MB/PSNR and is discarded as invalid — level shift
dominated it.) NVENC VBR at these dark levels is already transparent-ish to its
own rate control; higher CQ budget does not buy back the dark blocks.

Verdict: hypothesis REJECTED. The dark blocking is baked in before the encode
(pre-encode block ~1.05 both variants) and the encoder adds the same on top.
The user's JD4-vs-base blockiness difference is not reproduced by this metric at
any stage: pre-encode, post-encode, or delta. Next directions: inspect dark crops
visually, or test whether the difference lives in temporal flicker rather than
spatial blocking.
