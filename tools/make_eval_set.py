"""Build the speech evaluation set: synthetic multi-speaker "meetings" from real LibriSpeech recordings.

    python tools/make_eval_set.py [out_dir] [--parquet PATH]

Downloads the LibriSpeech dev-clean split (CC BY 4.0, ~340 MB parquet from Hugging Face) unless
``--parquet`` points to a local copy, then writes 12 meetings (3-4 speakers, ~18 turns each, short
gaps, light background noise) with a reference ``.json`` of who said what and when. Meetings 1-4
(the *tune* split) are used to pick clustering thresholds; meetings 5-12 (*test*) use different speakers
and are the ones reported in the README.

Needs ``pyarrow`` (pip install pyarrow); FLAC is decoded with PyAV (installed with faster-whisper).
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from meetnote.core.audio import SR, decode, write_wav  # noqa: E402

URL = "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/clean/validation/0000.parquet"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="eval/meetings")
    ap.add_argument("--parquet", default="")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    import pyarrow.parquet as pq

    pq_path = Path(args.parquet) if args.parquet else Path.home() / ".cache" / "meetnote" / "librispeech_dev_clean.parquet"
    if not pq_path.exists():
        pq_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading LibriSpeech dev-clean to {pq_path} (~340 MB)...")
        urllib.request.urlretrieve(URL, pq_path)  # noqa: S310
    table = pq.read_table(pq_path).to_pydict()
    rng = random.Random(args.seed)
    by_spk: dict[int, list[int]] = {}
    for i, spk in enumerate(table["speaker_id"]):
        by_spk.setdefault(spk, []).append(i)
    speakers = sorted(by_spk)
    rng.shuffle(speakers)
    tune_pool, test_pool = speakers[:12], speakers[12:]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nprng = np.random.default_rng(args.seed)
    cache: dict[int, np.ndarray] = {}

    def audio(i: int) -> np.ndarray:
        if i not in cache:
            cache[i] = decode(io.BytesIO(table["audio"][i]["bytes"]), SR)
        return cache[i]

    for m in range(12):
        split = "tune" if m < 4 else "test"
        pool = tune_pool if split == "tune" else test_pool
        k = 3 if m % 2 == 0 else 4
        spk = rng.sample(pool, k)
        gain = {s: 10 ** (rng.uniform(-4, 4) / 20) for s in spk}
        used: set[int] = set()
        pieces, turns, t, last = [], [], 0.0, None
        for _turn in range(18):
            s = rng.choice([x for x in spk if x != last])
            cands = [i for i in by_spk[s] if i not in used and 3 * SR <= len(audio(i)) <= 14 * SR] or \
                    [i for i in by_spk[s] if i not in used]
            i = rng.choice(cands)
            used.add(i)
            a = audio(i)
            a = a / (np.sqrt(np.mean(a ** 2)) + 1e-9) * 0.05 * gain[s]
            gap = rng.uniform(0.2, 0.7)
            pieces += [np.zeros(int(gap * SR), np.float32), a.astype(np.float32)]
            t += gap
            turns.append({"start": round(t, 3), "end": round(t + len(a) / SR, 3), "speaker": f"spk{s}",
                          "text": table["text"][i].lower()})
            t += len(a) / SR
            last = s
        mix = np.concatenate(pieces + [np.zeros(SR // 2, np.float32)])
        mix = mix + nprng.normal(0, 10 ** (-52 / 20), len(mix)).astype(np.float32)  # quiet room noise
        name = f"meeting_{m + 1:02d}"
        write_wav(out / f"{name}.wav", mix)
        (out / f"{name}.json").write_text(json.dumps({"split": split, "speakers": k, "duration": round(len(mix) / SR, 2),
                                                      "turns": turns}, indent=1), encoding="utf-8")
        print(f"{name}: {split}, {k} speakers, {len(mix) / SR / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
