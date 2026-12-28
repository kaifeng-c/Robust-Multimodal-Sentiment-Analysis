"""Offline checks on one MOSI test clip. Run from the repository root."""
import csv
import io
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = str(Path("data/torch").resolve())
import torch
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from transformers import AutoTokenizer, BertModel, WavLMModel, Wav2Vec2FeatureExtractor
from whisperx.alignment import load_align_model


def face_features(clip):
    exe = Path(os.environ.get("OPENFACE_EXE", "data/openface/OpenFace_2.2.0_win_x64/FeatureExtraction.exe")).resolve()
    with TemporaryDirectory(dir=exe.parent) as tmp:
        src = Path(tmp) / "sample.mp4"
        src.write_bytes(clip)
        relative = src.relative_to(exe.parent)
        subprocess.run(["./" + exe.name, "-f", str(relative), "-out_dir", str(relative.parent),
                        "-aus"], executable=str(exe), cwd=exe.parent, check=True, timeout=150)
        with src.with_suffix(".csv").open() as f:
            rows = list(csv.DictReader(f, skipinitialspace=True))
        cols = [k for k in rows[0] if k.startswith("AU") and k.endswith(("_r","_c"))]
        assert len(cols) == 35
        return rows, cols


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    with open("data/MOSI.csv", encoding="utf-8-sig") as f:
        row = next(r for r in csv.DictReader(f) if r["mode"] == "test")
    with ZipFile("data/raw_mosi.zip") as archive:
        clip = archive.read("Raw/{video_id}/{clip_id}.mp4".format(**row))
    rows, cols = face_features(clip)
    ok = sum(int(float(row["success"])) for row in rows)
    assert ok > 0
    print("OpenFace", ok, "/", len(rows), "frames,", len(cols), "AU features")
    tok = AutoTokenizer.from_pretrained("data/bert", local_files_only=True)
    encoder = BertModel.from_pretrained("data/bert", add_pooling_layer=False, local_files_only=True).eval()
    text = encoder(**tok(row["text"], return_tensors="pt")).last_hidden_state
    assert text.shape[-1] == 768 and torch.isfinite(text).all()
    print("BERT", tuple(text.shape))
    del encoder
    audio = decode_audio(io.BytesIO(clip), sampling_rate=16000)
    proc = Wav2Vec2FeatureExtractor.from_pretrained("data/wavlm", local_files_only=True)
    encoder = WavLMModel.from_pretrained("data/wavlm", local_files_only=True).eval()
    speech = encoder(**proc(audio, sampling_rate=16000, return_tensors="pt")).last_hidden_state
    assert speech.shape[-1] == 768 and torch.isfinite(speech).all()
    print("WavLM", tuple(speech.shape))
    del encoder
    WhisperModel("data/small", device="cpu", compute_type="int8", local_files_only=True)
    load_align_model("en", "cpu", model_name="WAV2VEC2_ASR_BASE_960H")
    print("Whisper small.en and wav2vec2 loaded")


if __name__ == "__main__":
    main()
