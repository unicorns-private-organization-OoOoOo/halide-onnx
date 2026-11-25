import json
import shutil
from pathlib import Path

import numpy as np

import rc_calibrate as C

base=C.ROOT/"cmake-build-director/rc-v1/phase2/minecraft"
work=base/"lossless-isolation-left-v2"
work.mkdir(parents=True,exist_ok=True)
if any(work.iterdir()):raise ValueError("retained experiment exists; use a fresh work directory")
source=base/"native-guard/hpos-0.guarded.f32"
width,height=1920,1036
protocol={"scope":"single-frame codec-loss isolation only, not selection of a delivery codec",
          "float_input_sha256":C.sha(source),"input":"eight native guard steps, model target800, chroma hpos0",
          "codec":"hevc_nvenc p7 tune lossless profile main10 bf0",
          "packing":"rc-left/2","output_siting":"left","pack_sha256":C.sha(C.BIN/"rc_pack_probe.exe"),
          "ffmpeg_sha256":C.sha(shutil.which("ffmpeg")),
          "raw_input":"P010 limited BT.2020 NCL ST2084 left; declared before input",
          "acceptance":"decoded native P010 planes byte-identical, then independent RGB/Y cap check",
          "production_encoding_unchanged":True}
(work/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
C.run([C.BIN/"rc_pack_probe.exe",width,height,source,work/"source.p010"],work/"pack.log")
C.run([shutil.which("ffmpeg"),"-v","error","-nostdin","-y","-threads","1","-f","rawvideo","-pixel_format","p010le",
       "-video_size",f"{width}x{height}","-framerate","24","-color_primaries","bt2020","-color_trc","smpte2084",
       "-colorspace","bt2020nc","-color_range","tv","-chroma_sample_location","left",
       "-i",work/"source.p010","-frames:v","1",
       "-c:v","hevc_nvenc","-preset","p7","-tune","lossless","-profile:v","main10","-bf","0",
       "-color_primaries","bt2020","-color_trc","smpte2084","-colorspace","bt2020nc","-color_range","tv",
       "-bsf:v","hevc_metadata=colour_primaries=9:transfer_characteristics=16:matrix_coefficients=9:video_full_range_flag=0:chroma_sample_loc_type=0",
       work/"lossless.mkv"],work/"encode.log",timeout=60)
C.run([shutil.which("ffmpeg"),"-v","error","-nostdin","-y","-threads","1","-i",work/"lossless.mkv",
       "-frames:v","1","-pix_fmt","p010le","-f","rawvideo",work/"decoded.p010"],work/"decode.log")
a=np.fromfile(work/"source.p010","<u2");b=np.fromfile(work/"decoded.p010","<u2")
if a.shape!=b.shape:raise RuntimeError("lossless reconstruction shape mismatch")
result={"protocol":protocol,"p010_identical":bool(np.array_equal(a,b)),
        "max_10bit_code_error":int(np.max(np.abs(a.astype(np.int32)-b.astype(np.int32))))/64,
        "decoded":{str(pos):C.decoded_bounds(work/"lossless.mkv",width,height,chroma_hpos=pos) for pos in (0,128)},
        "encoded_bytes":(work/"lossless.mkv").stat().st_size}
(work/"result.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
