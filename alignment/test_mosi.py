"""ASR word anchors on MOSI test clips. Run from the project root."""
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


def main():
    os.environ["TORCH_HOME"] = str(Path("data/torch").resolve())
    nltk.data.path.insert(0, str(Path("data/nltk").resolve()))
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WhisperModel("data/small" if Path("data/small/model.bin").exists() else "small.en",
                         device=device, compute_type="float16" if device == "cuda" else "int8")
    ctc, meta = load_align_model("en", device, model_name="WAV2VEC2_ASR_BASE_960H")
    with open("data/MOSI.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "test"]
    total = matched = 0
    Path("results").mkdir(exist_ok=True)
    with ZipFile("data/raw_mosi.zip") as archive, open("data/anchors.jsonl", "w") as out:
        for i, row in enumerate(rows, 1):
            name = "Raw/{video_id}/{clip_id}.mp4".format(**row)
            audio = decode_audio(io.BytesIO(archive.read(name)), sampling_rate=16000)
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
            out.write(json.dumps(dict(clip=name, anchors=anchors)) + "\n")
            total += len(ref)
            matched += len(anchors)
            if i % 25 == 0:
                print(i, matched, total, flush=True)
    result = dict(asr="small.en", aligner="WAV2VEC2_ASR_BASE_960H", split="test", clips=len(rows), matched=matched, words=total, coverage=matched/total)
    Path("results/mosi_alignment.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
