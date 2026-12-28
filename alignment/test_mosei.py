"""ASR word anchors on MOSEI test clips. Run from the project root."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import os
import nltk
import torch
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from whisperx.alignment import align, load_align_model
from match import align_sequences, norm_token


def read_clip(archive,name):
    import struct,zlib,inflate64
    info=archive.getinfo(name)
    if info.compress_type!=9:
        return archive.read(name)
    fp=archive.fp
    fp.seek(info.header_offset+26)
    fp.seek(sum(struct.unpack("<HH",fp.read(4))),1)
    data=inflate64.Inflater().inflate(fp.read(info.compress_size))
    if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:
        raise ValueError(name)
    return data


def main():
    import hashlib
    path=Path("data/raw_mosei.zip")
    if path.stat().st_size != 27280713458:
        raise ValueError("Incomplete archive. Run python download.py MOSEI --raw")
    with path.open("rb") as src:
        if hashlib.file_digest(src,"sha256").hexdigest() != "494d5eca2d16ccd5834273aca5b7e845d48209fb92292cba8aada86bf6c9c776":
            raise ValueError("MOSEI archive checksum mismatch")
    print("Archive verified",flush=True)
    os.environ["TORCH_HOME"] = str(Path("data/torch").resolve())
    nltk.data.path.insert(0, str(Path("data/nltk").resolve()))
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperModel("data/small" if Path("data/small/model.bin").exists() else "small.en",
                         device=device, compute_type="float16" if device == "cuda" else "int8")
    ctc, meta = load_align_model("en", device, model_name="WAV2VEC2_ASR_BASE_960H")
    with open("data/MOSEI.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "test"]
    total = matched = 0
    Path("results").mkdir(exist_ok=True)
    names=["{video_id}/{clip_id}.mp4".format(**row) for row in rows]
    assert len(set(names))==len(names)==4659
    cache=Path("data/mosei_anchors")
    cache.mkdir(exist_ok=True)
    with ZipFile(path) as archive:
        mapping={"/".join(n.split("/")[-2:]):n for n in archive.namelist() if n.endswith(".mp4")}
        missing=set(names)-set(mapping)
        if missing:
            raise ValueError((len(missing),list(missing)[:3],list(mapping)[:3]))
        for i, row in enumerate(rows, 1):
            name=mapping[names[i-1]]
            dest=cache/f"{i}.json"
            if dest.exists():
                rec=json.loads(dest.read_text())
                assert rec["clip"]==name
                total+=rec["words"]
                matched+=len(rec["anchors"])
                continue
            audio = decode_audio(io.BytesIO(read_clip(archive,name)), sampling_rate=16000)
            segments, _ = model.transcribe(audio, language="en", beam_size=5)
            text = " ".join(s.text.strip() for s in segments).strip()
            words = []
            if text:
                segment = dict(start=0.0, end=len(audio)/16000, text=text)
                aligned = align([segment], ctc, meta, audio, device, interpolate_method="ignore")
                words = [w for w in aligned["word_segments"] if norm_token(w["word"])
                         and "start" in w and "end" in w and w["end"] > w["start"]]
            ref = list(filter(None, map(norm_token, row["text"].split())))
            pairs, _, _ = align_sequences(ref, [norm_token(w["word"]) for w in words])
            anchors = [(a, words[b]["start"], words[b]["end"]) for a,b,score in pairs
                       if score > 0 and words[b]["end"] > words[b]["start"]]
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(clip=name,words=len(ref),anchors=anchors)))
            tmp.replace(dest)
            total += len(ref)
            matched += len(anchors)
            if i % 25 == 0:
                print(i, matched, total, flush=True)
    result = dict(asr="small.en", aligner="WAV2VEC2_ASR_BASE_960H", split="test", clips=len(rows), matched=matched, words=total, coverage=matched/total)
    Path("results/mosei_alignment.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()

