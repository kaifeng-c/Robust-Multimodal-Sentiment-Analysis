"""Pool raw MOSI features on the reference-word axis using saved time anchors."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from check_models import (AutoTokenizer, BertModel, WavLMModel, Wav2Vec2FeatureExtractor,
                          decode_audio, face_features, torch)
from match import norm_token


def pool(frames, times, spans):
    output = np.zeros((len(spans), frames.shape[1]), dtype=np.float32)
    valid = np.zeros(len(spans), dtype=bool)
    fallback = valid.copy()
    for i, (start, end) in enumerate(spans):
        if start < 0 or end <= start or not len(times):
            continue
        inside = (times >= start) & (times < end)
        if inside.any():
            output[i] = frames[inside].mean(axis=0)
        else:
            output[i] = frames[np.argmin(abs(times - (start + end) / 2))]
            fallback[i] = True
        valid[i] = True
    return output, valid, fallback


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Process the first N test clips")
    args = parser.parse_args()
    torch.set_num_threads(4)
    anchors = {}
    for line in Path("data/anchors.jsonl").read_text().splitlines():
        item = json.loads(line)
        anchors[item["clip"]] = item["anchors"]
    with open("data/MOSI.csv", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "test"]
    out = Path("data/bert_word_features")
    out.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained("data/bert", local_files_only=True)
    text_model = BertModel.from_pretrained("data/bert", add_pooling_layer=False, local_files_only=True).eval()
    proc = Wav2Vec2FeatureExtractor.from_pretrained("data/wavlm", local_files_only=True)
    wav = WavLMModel.from_pretrained("data/wavlm", local_files_only=True).eval()
    with ZipFile("data/raw_mosi.zip") as archive:
        for row in rows[:args.limit]:
            name = "Raw/{video_id}/{clip_id}.mp4".format(**row)
            words = [m for m in re.finditer(r"\S+", row["text"]) if norm_token(m.group())]
            spans = np.full((len(words), 2), -1., dtype=np.float64)
            for index, start, end in anchors[name]:
                spans[index] = start, end
            tokens = tok(row["text"], return_offsets_mapping=True, return_tensors="pt")
            offsets = tokens.pop("offset_mapping")[0].numpy()
            hidden = text_model(**tokens).last_hidden_state[0].numpy()
            text = np.stack([hidden[(offsets[:,0] < w.end()) & (offsets[:,1] > w.start())].mean(0)
                             for w in words])
            clip = archive.read(name)
            audio = decode_audio(io.BytesIO(clip), sampling_rate=16000)
            frames = wav(**proc(audio, sampling_rate=16000, return_tensors="pt")).last_hidden_state[0].numpy()
            speech, am, af = pool(frames, (np.arange(len(frames)) + .5) / 50, spans)
            faces, cols = face_features(clip)
            good = [r for r in faces if float(r["success"]) == 1]
            features = np.array([[float(r[c]) for c in cols] for r in good]).reshape(-1,35)
            vision, vm, vf = pool(features, np.array([float(r["timestamp"]) for r in good]), spans)
            if not all(np.isfinite(x).all() for x in (text, speech, vision)):
                raise ValueError(name)
            dest = out / "{video_id}_{clip_id}.npz".format(**row)
            np.savez_compressed(dest, words=[w.group() for w in words], spans=spans,
                                text=text, audio=speech, vision=vision, au_names=cols,
                                audio_mask=am, vision_mask=vm, audio_fallback=af, vision_fallback=vf)
            print(dest, text.shape, speech.shape, vision.shape, flush=True)


if __name__ == "__main__":
    main()
