import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import rc_calibrate as C


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--work",type=Path,default=C.ROOT/"cmake-build-director/rc-v1/phase2")
    parser.add_argument("--decoder",type=Path,default=shutil.which("ffmpeg"))
    args=parser.parse_args();args.work.mkdir(parents=True,exist_ok=True)
    if args.decoder is None:parser.error("FFmpeg decoder unavailable; supply --decoder")
    if (args.work/"decode-normalization-control.json").exists():raise ValueError("use a fresh control directory")
    codes=[64,128,256,512,720,876,940]
    records=[]
    with tempfile.TemporaryDirectory(dir=args.work) as folder:
        source=Path(folder)/"neutral.p010"
        with source.open("wb") as stream:
            for code in codes:
                np.full((64,64),code*64,"<u2").tofile(stream)
                np.full((32,64),512*64,"<u2").tofile(stream)
        command=[str(args.decoder),"-v","error","-nostdin","-threads","1","-f","rawvideo","-pixel_format","p010le",
                 "-video_size","64x64","-framerate","1","-i",str(source),"-vf",
                 "scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd+full_chroma_int+bitexact,format=gbrp16le",
                 "-threads","1","-f","rawvideo","-"]
        result=subprocess.run(command,capture_output=True,timeout=30,check=True)
        decoded=np.frombuffer(result.stdout,"<u2").reshape(len(codes),3,64,64)
        for code,rgb in zip(codes,decoded):
            expected=(code-64)/876
            records.append({"limited_y10":code,"expected_normalized_neutral":expected,
                            "gbr16_min":int(rgb.min()),"gbr16_max":int(rgb.max()),
                            "normalized_65535_error":float(np.max(np.abs(rgb.astype(float)/65535-expected))),
                            "normalized_65280_error":float(np.max(np.abs(rgb.astype(float)/65280-expected)))})
    output={"scope":"uncompressed neutral P010-to-GBR16 scale calibration, independent of renderer/codec",
            "decoder_sha256":C.sha(args.decoder),"command":command,"rows":records}
    (args.work/"decode-normalization-control.json").write_text(json.dumps(output,indent=2)+"\n")
    print(json.dumps(output))


if __name__=="__main__":main()
