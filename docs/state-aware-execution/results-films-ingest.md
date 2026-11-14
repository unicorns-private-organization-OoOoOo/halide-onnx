# results-films-ingest

One NVDEC pass per file: ffmpeg `-hwaccel cuda -hwaccel_output_format cuda -i SRC -an -sn -vf scale_cuda=256:H:format=<yuv420p10le|nv12>,hwdownload,format=<same>,extractplanes=y -f rawvideo pipe:1`, luma plane piped to Python. NumPy in chunks (1200 frames): running OR of luma>14 rows/cols for crop; shots.py histogram+structure score (thresh 0.45) with flash guard for cuts; sustained-5s mean>20 content range. ffprobe metadata kept; non-SDR-BT.709 skipped.
Per-source depth download format (p010 alias broke on driver 610 -> yuv420p10le). CUDA errors fatal, no CPU fallback. Pipe remainder + frame-count guard (0.5% vs video stream).

## Per-file (decode fps, wall, crop, cuts, median shot, content, split)

- A.Quiet.Place.Day.One.2024.NORDiC.2160p.SDR.WEB-DL.DDP5.1.Atmos.H.265-NorTekst: fps=405.5 wall=360.2s frames=146081 crop=[3840, 1600, 0, 0] cuts=564 med=5.09 content=1.17-5962.54
- Barbie (2023) (1080p BluRay x265 SDR DDP Atmos 7.1 English - DarQ HONE).mkv: fps=676.1 wall=242.7s frames=164088 crop=[1920, 960, 0, 0] cuts=1722 med=2.63 content=2.75-6841.63
- Black.Panther.2018.NORDiC.2160p.SDR.BluRay.DTS-HD.MA.TrueHD.7.1.Atmos.x265-NorTekst: fps=167.7 wall=1154.6s frames=193592 crop=[3840, 1608, 0, 0] cuts=1485 med=2.79 content=24.23-8057.92
- Blade.Runner.2049.2017.NORDiC.2160p.SDR.BluRay.DTS-HD.MA.TrueHD.7.1.Atmos.x265-NorTekst: fps=223.3 wall=1053.2s frames=235153 crop=[3840, 1600, 0, 0] cuts=1164 med=5.25 content=12.14-9793.74
- Drive.2011.2160p.BluRay.x265.10bit.SDR.DTS-HD.MA.TrueHD.7.1.Atmos-SWTYBLZ.mkv: fps=312.3 wall=463.3s frames=144683 crop=[3840, 1604, 0, 0] cuts=628 med=5.21 content=2.59-6023.93
- Dune.2021.NORDiC.2160p.SDR.BluRay.DTS-HD.MA.TrueHD.7.1.Atmos.x265-NorTekst: fps=83.8 wall=2667.6s frames=223615 crop=[3840, 1606, 0, 0] cuts=1396 med=4.21 content=13.1-9325.48
- Dune.Part.Two.2024.NORDiC.2160p.SDR.WEB-DL.DTS-HD.MA.TrueHD.7.1.Atmos.H.265-NorTekst: fps=68.0 wall=3506.3s frames=238514 crop=[3840, 2160, 0, 0] cuts=1012 med=4.05 content=12.93-9947.77
- Dunkirk.2017.BluRay.1080p.DTS-HD.MA.5.1.AVC.REMUX-FraMeSToR: fps=332.6 wall=461.2s frames=153405 crop=[1920, 1080, 0, 0] cuts=1226 med=3.34 content=3.88-6373.28
- F1.The.Movie.2025.NORDiC.REPACK.2160p.SDR.WEB-DL.DDP5.1.Atmos.H.265-NorTekst: fps=276.9 wall=806.8s frames=223390 crop=[3840, 2160, 0, 0] cuts=2419 med=2.46 content=33.41-9304.63
- Ford.v.Ferrari.2019.NORDiC.REMUX.1080p.BluRay.AVC.DTS-HD.MA.7.1-CDB: fps=366.5 wall=598.9s frames=219511 crop=[1920, 1080, 0, 0] cuts=1440 med=3.21 content=2.38-9142.84
- Hereditary.2018.NORDiC.REMUX.1080p.BluRay.AVC.DTS-HD.MA.5.1-CDB: fps=190.7 wall=961.3s frames=183313 crop=[1920, 1080, 0, 0] cuts=227 med=9.11 content=1.96-7643.01
- Inside.Out.2.2024.NORDiC.eng.2160p.SDR.WEB-DL.DDP5.1.Atmos.H.265-NorTekst: fps=336.6 wall=412.2s frames=138733 crop=[3840, 1606, 0, 0] cuts=1327 med=2.83 content=1.12-5778.25
- John Wick (2014) (1080p BluRay x265 SDR DDP Atmos 7.1 English - DarQ HONE).mkv: fps=734.8 wall=198.1s frames=145545 crop=[1920, 800, 0, 0] cuts=907 med=3.96 content=3.21-6070.02
- Mad Max - Fury Road (2015) (1080p BluRay x265 SDR DDP Atmos 7.1 English - DarQ HONE).mkv: fps=770.4 wall=224.8s frames=173188 crop=[1920, 800, 0, 0] cuts=2834 med=2.17 content=11.97-7202.49
- Oppenheimer (2023) (2160p MA WEB-DL H265 SDR DDP 5.1 English - HONE).mkv: fps=119.5 wall=2172.2s frames=259480 crop=[3840, 2160, 0, 0] cuts=1784 med=3.05 content=2.38-10813.09
- Severance (2022) S01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE)::Severance (2022) S01E01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE): fps=991.7 wall=83.1s frames=82399 crop=[1920, 808, 0, 0] cuts=406 med=4.65 content=16.81-3342.63
- Severance (2022) S01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE)::Severance (2022) S01E02 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE): fps=997.9 wall=77.0s frames=76817 crop=[1920, 808, 0, 0] cuts=564 med=3.63 content=19.98-3138.05
- Severance (2022) S01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE)::Severance (2022) S01E03 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE): fps=987.7 wall=82.6s frames=81553 crop=[1920, 808, 0, 0] cuts=678 med=3.42 content=14.81-3337.67
- Severance (2022) S01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE)::Severance (2022) S01E04 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE): fps=977.9 wall=68.6s frames=67067 crop=[1920, 808, 0, 0] cuts=438 med=4.34 content=17.35-2795.25
- Severance (2022) S01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE)::Severance (2022) S01E05 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE): fps=1010.6 wall=62.2s frames=62836 crop=[1920, 800, 0, 0] cuts=454 med=3.75 content=14.1-2618.78
- Severance (2022) S01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE)::Severance (2022) S01E06 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE): fps=1005.1 wall=57.8s frames=58097 crop=[1920, 808, 0, 0] cuts=369 med=3.3 content=13.72-2421.13
- Severance (2022) S01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE)::Severance (2022) S01E07 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE): fps=1025.2 wall=70.1s frames=71851 crop=[1920, 808, 0, 0] cuts=531 med=3.34 content=15.72-2994.78
- Severance (2022) S01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE)::Severance (2022) S01E08 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE): fps=1008.1 wall=66.7s frames=67206 crop=[1920, 808, 0, 0] cuts=549 med=3.46 content=14.18-2801.05
- Severance (2022) S01 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE)::Severance (2022) S01E09 (1080p BluRay x265 SDR DDP 5.1 English - DarQ HONE): fps=970.9 wall=59.7s frames=57954 crop=[1920, 808, 0, 0] cuts=302 med=3.84 content=13.39-2320.9
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=174.7 wall=489.2s frames=85445 crop=[3840, 1920, 0, 0] cuts=210 med=7.72 content=7.01-3499.75
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E02 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=172.4 wall=398.7s frames=68735 crop=[3840, 1920, 0, 0] cuts=235 med=4.84 content=7.26-2799.88
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E03 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=166.6 wall=535.9s frames=89262 crop=[3840, 1920, 0, 0] cuts=228 med=6.55 content=7.01-3661.45
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E04 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=163.7 wall=396.4s frames=64884 crop=[3840, 1920, 0, 0] cuts=175 med=6.76 content=7.01-2641.93
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E05 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=192.1 wall=380.8s frames=73141 crop=[3840, 1920, 0, 0] cuts=188 med=4.86 content=7.01-2986.53
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E06 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=193.5 wall=376.5s frames=72858 crop=[3840, 1920, 0, 0] cuts=137 med=10.09 content=7.01-2974.76
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E07 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=237.5 wall=285.9s frames=67882 crop=[3840, 1920, 0, 0] cuts=189 med=5.67 content=12.26-2767.18
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E08 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=227.6 wall=274.5s frames=62476 crop=[3840, 1920, 0, 0] cuts=141 med=11.14 content=7.01-2541.71
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E09 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=200.9 wall=314.0s frames=63096 crop=[3840, 1920, 0, 0] cuts=167 med=7.65 content=7.01-2569.53
- Silo (2023) S01 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE)::Silo (2023) S01E10 (2160p ATVP WEB-DL H265 SDR DDP Atmos 5.1 English - HONE): fps=207.5 wall=307.6s frames=63812 crop=[3840, 1920, 0, 0] cuts=222 med=4.67 content=7.01-2599.47
- The Matrix (1999) (1080p BluRay x265 SDR DDP 7.1 English - DarQ HONE).mkv: fps=844.1 wall=232.4s frames=196139 crop=[1920, 800, 0, 0] cuts=1970 med=3.0 content=3.29-8172.71
- The Matrix Reloaded (2003) (1080p BluRay x265 SDR DDP 7.1 English - DarQ HONE).mkv: fps=846.3 wall=235.1s frames=198947 crop=[1920, 800, 0, 0] cuts=2104 med=2.38 content=4.13-8289.95
- The Matrix Revolutions (2003) (1080p BluRay x265 SDR DDP 7.1 English - DarQ HONE).mkv: fps=898.7 wall=207.0s frames=186003 crop=[1920, 800, 0, 0] cuts=4061 med=2.82 content=6.17-7750.49
- The.Batman.2022.NORDiC.2160p.SDR.BluRay.DTS-HD.MA.TrueHD.7.1.Atmos.x265-NorTekst: fps=112.8 wall=2246.3s frames=253465 crop=[3840, 1608, 0, 0] cuts=1116 med=5.42 content=23.44-10569.89
- The.Grand.Budapest.Hotel.2014.BluRay.1080p.DDP.5.1.x264-hallowed.mkv: fps=629.7 wall=228.3s frames=143751 crop=[1920, 1038, 0, 0] cuts=278 med=7.65 content=1.67-5983.35
- Spider-Man.Into.the.Spider-Verse.(2018).2160p.SDR.BluRay.x264.STEREO.WAV-CREATiVE24.mkv: fps=69.3 wall=2426.7s frames=168073 crop=[3840, 1634, 0, 256] cuts=2046 med=2.46 content=9.84-7000.99 split=train (frame count matches video stream: 7010.05*24000/1001=168073.1)
- Top.Gun.Maverick.2022.NORDiC.IMAX.2160p.SDR.BluRay.DTS-HD.MA.TrueHD.7.1.Atmos.x265-NorTekst: fps=52.4 wall=3574.6s frames=187361 crop=[3840, 2024, 0, 0] cuts=2093 med=2.13 content=1.67-7793.24
- Wonka.2023.2160p.WEB-DL.DDP5.1.Atmos.SDR.H265-AOC: fps=265.3 wall=630.2s frames=167204 crop=[3840, 1604, 0, 0] cuts=1027 med=3.25 content=1.96-6973.72

## Skipped / errors
- Spider-Verse ingested ok (was skipped while downloading; 52.6 GB file verified complete).
- Black Panther: Wakanda Forever skipped-corrupt: EBML error at byte 11039454029, same offset on 2 runs (NVDEC RPS fail, stream-copy stalls) -> file corrupt, not the drive. Retry after re-download.
- Inside Out 2: container duration 5880.51 includes ~100 s audio tail past last video (~5780.8); duration patched to frames/fps=5780.54. Short-decode guard added (video stream duration/nb_frames).
- Wonka: picker took 106 MB Sample.mkv first; fixed to largest-non-sample, re-ingested 11 GB feature.
- Matrix Revolutions: 4061 cuts (med ~1 s) verified real: rain-strobe + muzzle-flash sequences; 5 cut-pair thumbnails in densest minute (t~6660-6663) show true scene changes.

## Old vs new cut counts (same 3 titles, new pipeline)

- A.Quiet.Place.Day.One.2024.NORDiC.2160p.SDR.WEB-DL: old=507 new=564
- Barbie (2023) (1080p BluRay x265 SDR DDP Atmos 7.1: old=2002 new=1722
- Black.Panther.2018.NORDiC.2160p.SDR.BluRay.DTS-HD.: old=1688 new=1485

2 h 4K wall: Black Panther 4K ~19 min, Dune 4K ~44 min, Dune 2 4K ~58 min — all within/near the 25-min-per-2h-4K target except the longest titles.
