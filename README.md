# MeetNote: private meeting notes that never leave your PC

MeetNote is a Windows desktop app that records your microphone **and** whatever your computer is playing (Zoom, Teams, Google Meet, YouTube), transcribes it locally with Whisper, works out **who spoke when**, and writes the notes: a summary, decisions, **action items with owners and due dates**, and open questions. Nothing is uploaded unless you choose a cloud model for the notes.

![CI](https://github.com/rrachitp/meetnote/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

| Notes (light) | Transcript with speakers (dark) |
|---|---|
| ![notes](docs/screenshots/notes.png) | ![transcript](docs/screenshots/transcript.png) |
| **Recording with live levels and captions (dark)** | **Speakers: talk time, rename, merge (light)** |
| ![record](docs/screenshots/record.png) | ![speakers](docs/screenshots/speakers.png) |

The **Evaluate** page ([screenshot](docs/screenshots/evaluate.png)) shows the measured accuracy below.

## Features

| | |
|---|---|
| **Two-track recording** | Your microphone and the PC's own output (WASAPI loopback) are recorded at the same time to separate tracks, with live level meters. No virtual audio cable needed |
| **Local transcription** | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (tiny to large-v3) on CPU or an NVIDIA GPU, with word timestamps. Language is detected automatically, or you can pick one (Hindi, Tamil and more) |
| **Live captions** | Draft captions every ~15 s while you record, with chunks cut at the quietest moment so no word is split. The whole recording is transcribed again at the end for the final version |
| **Who spoke when** | Speaker embeddings (WeSpeaker ResNet34 via ONNX Runtime, or built-in MFCC statistics) are clustered with average linkage. Whisper segments that span two people are **split at the word where the speaker changes**. On two-track recordings, your own voice is labelled **You** from the mic track |
| **Notes** | Offline by default: TextRank key points plus rules for commitments (*"I'll send…"*, *"Priya, can you…"*, *"we need to…"*), decisions, due dates and open questions. With **Ollama** (local), OpenAI, Anthropic or any OpenAI-compatible server, a model writes the same JSON structure, using map-reduce for long meetings. If the model fails you still get offline notes |
| **Meeting library** | Search across all meetings, click any timestamp to play from that moment, tick off action items, rename speakers, merge two speakers that were split, and re-process with other settings |
| **Import** | mp3, m4a, wav, mp4, webm… or Teams / Zoom / YouTube `.vtt` / `.srt` transcripts (speaker names are kept) |
| **Export** | Markdown notes, WebVTT, SRT, plain text, JSON |
| **Measured, not claimed** | Word error rate, diarization error rate and action-item precision/recall come from the built-in evaluation harness ([numbers below](#results)) |
| **Desktop UI** | PySide6 with Material You dynamic colour: light, dark or system mode, 12 accents, a custom accent or **your Windows accent colour**, and a title bar that follows the theme |

## Architecture

```mermaid
flowchart LR
    subgraph Capture
      MIC[Microphone] --> R[Recorder<br/>one thread per source<br/>48k → 16 kHz]
      SYS[Speakers via<br/>WASAPI loopback] --> R
      R --> W1[mic.wav] & W2[system.wav]
      R -. 0.1 s chunks .-> LC[Live captions<br/>15 s chunks cut at silence]
    end
    F[Imported audio / video] --> A
    W1 & W2 --> MIX[Mix] --> A[audio.wav]
    A --> T[faster-whisper<br/>segments + word times]
    T --> CH{Two tracks?}
    CH -- mic louder --> YOU[Label: You]
    CH --> E[Embeddings: 1.5 s windows<br/>WeSpeaker ONNX or MFCC stats]
    E --> C[Average-linkage clustering<br/>NN-chain, O n²]
    C --> AS[Word-level assignment<br/>split at speaker changes]
    VTT[.vtt / .srt] --> N
    YOU & AS --> N[Notes<br/>offline rules + TextRank<br/>or LLM JSON]
    N --> L[(Library<br/>meeting.json + audio)]
    L --> UI[Desktop app · CLI · exports]
```

## Quick start (Windows)

```bat
git clone https://github.com/rrachitp/meetnote.git
cd meetnote
setup.bat      :: creates .venv and installs dependencies
run.bat        :: launches the app
```

Press **Load sample** on the Meetings page to see notes for a sample product meeting straight away. To record, open **Record**, keep both sources ticked and press the big button (or **Ctrl+R**). When you stop, MeetNote transcribes the recording, finds the speakers and writes the notes. The Whisper model (~140 MB for `base`) and the speaker model (26 MB) download once on first use, then everything runs offline.

| Goal | Do this |
|---|---|
| Better notes, fully local | Install [Ollama](https://ollama.com), run `ollama pull qwen2.5:7b`, then choose **Ollama** under Settings → Notes |
| Faster or more accurate transcripts | Settings → Transcription: `small` or `large-v3` on an NVIDIA GPU (CUDA is detected automatically) |
| Know the number of speakers | Settings → Speakers → Number of speakers, which removes the guesswork |
| Standalone app | `build_exe.bat` → `dist\MeetNote\MeetNote.exe` |

## CLI

```bash
python -m meetnote devices                         # microphones and speakers
python -m meetnote record --minutes 45 --title "Design review"
python -m meetnote import interview.m4a            # transcribe + speakers + notes
python -m meetnote import teams-call.vtt
python -m meetnote list
python -m meetnote export 20261208 --format md --out notes.md
python -m meetnote eval-notes eval/notes_heldout.jsonl
python tools/make_eval_set.py eval/meetings        # build the speech test set (downloads LibriSpeech dev-clean)
python -m meetnote eval-speech eval/meetings --whisper base
```

## Results

All numbers come from the commands shown, run on a 2 vCPU cloud VM (Xeon @ 2.3 GHz, Whisper int8 on CPU).
They are recorded in [`eval/speech_results.json`](eval/speech_results.json).

**Speech** · 8 test meetings built by `tools/make_eval_set.py` from **real LibriSpeech recordings** (3-4 speakers each, 18.9 minutes in total, short pauses between turns, light background noise). The speaker thresholds were tuned on 4 *separate* meetings with *different* people. This is read speech without crosstalk, so it is easier than a real meeting: treat these as best-case numbers.

| Whisper model | Word error rate | Processing time (× audio length) |
|---|---|---|
| tiny | 7.6% | 0.06× |
| base *(default)* | 5.5% | 0.09× |
| small | 3.5% | 0.23× (CPU shared with another job) |

| Speaker model | DER, reference segments | DER, Whisper segments (end to end) | DER, speakers known | Speaker count right |
|---|---|---|---|---|
| MFCC statistics (built in) | 21.5% | 27.4% | 21.3% | 4 / 8 |
| **WeSpeaker ResNet34 (ONNX)** | **0.0%** | **6.8%** | 0.0% | **8 / 8** |

DER is the diarization error rate (missed speech + false alarm + wrong speaker), frame-based with a 0.25 s collar. With the reference segmentation, the neural model labelled every turn correctly. End to end, most of the 6.8% comes from Whisper's segment boundaries not matching the reference turns exactly, not from wrong speakers.

**Notes** · Hand-labelled meetings in [`eval/`](eval/) with the expected owner and task keywords for every action item:

| Set | Action items P / R / F1 | Decisions P / R / F1 |
|---|---|---|
| Development (6 meetings, used while writing the rules) | 0.89 / 0.94 / 0.91 | 1.00 / 1.00 / 1.00 |
| **Held-out** (4 meetings, written afterwards, not tuned on) | **0.77 / 0.83 / 0.80** | 1.00 / 1.00 / 1.00 (3 decisions) |

The sets are small and were written by the author, so read the held-out row as "works on typical phrasing", not as a benchmark.

## Project structure

```
meetnote/
├── src/meetnote/
│   ├── core/
│   │   ├── audio.py        # WAV I/O, resampling, PyAV decoding, VTT/SRT parse + export
│   │   ├── features.py     # Kaldi-style fbank, MFCC, deltas, energy VAD (NumPy)
│   │   ├── embeddings.py   # MFCC-statistics and WeSpeaker ONNX speaker embeddings
│   │   ├── cluster.py      # average-linkage clustering with the NN-chain algorithm
│   │   ├── diarize.py      # windows → clusters → word-level speaker assignment, DER
│   │   ├── transcribe.py   # faster-whisper wrapper, live captioner, WER
│   │   ├── summarize.py    # TextRank, action items / decisions / questions, LLM notes
│   │   ├── recorder.py     # mic + loopback capture threads
│   │   ├── library.py      # meetings on disk, import, search, exports
│   │   ├── engine.py       # the pipeline
│   │   ├── evaluation.py   # notes P/R and speech WER/DER harnesses
│   │   └── llm.py          # Ollama / OpenAI / Anthropic over plain HTTP
│   ├── ui/                 # PySide6 app: Record, Meetings, Evaluate, Settings + shared kit
│   └── __main__.py         # no args = GUI, args = CLI
├── eval/                   # labelled notes sets + measured speech results
├── samples/product-sync.vtt
├── tools/                  # make_eval_set.py, screenshots.py
└── tests/                  # pytest, incl. an off-screen UI test (no models needed)
```

## Design notes

- **Two tracks instead of one mix.** Recording the mic and the loopback separately makes "who is *me*?" almost free: if a segment is clearly louder on the mic track (levels are normalised per track), it is you. This only works with headphones; through laptop speakers the call leaks into the mic, and MeetNote falls back to clustering.
- **Cluster windows, then assign words.** Whisper segments often run across a speaker change. Embedding 1.5 s windows and giving each *word* the speaker of the nearest window lets a segment be split exactly where the voice changes. Very short runs (≤ 3 words, < 0.6 s) are absorbed into their neighbours to avoid flicker.
- **NN-chain clustering, no SciPy.** Average linkage via the nearest-neighbour-chain algorithm builds the whole tree in O(n²), so an hour of audio (a few thousand windows) clusters in about a second. The tests check it against a naive O(n³) implementation, and it was cross-checked against SciPy during development.
- **Thresholds were tuned on separate data.** The cosine-distance cut-off for each speaker model was chosen on four "tune" meetings with different speakers from the eight reported. If you know how many people were on the call, setting it removes the threshold entirely.
- **Our own audio decoder.** `faster_whisper.decode_audio` passes an argument that recent PyAV releases removed, so MeetNote decodes with PyAV's stable API itself instead of pinning an old PyAV.
- **Rules first, LLM optional.** Offline notes are predictable and instant. A model writes better summaries, but it can invent things, so its prompt forbids names, dates or numbers that are not in the transcript, and any failure falls back to the offline notes. An acknowledgement like *"Sure, I'll take it"* is merged into the request it answers, instead of becoming a second task.
- **Limitations.** Overlapping speech gets one speaker. Diarization on real meetings (crosstalk, laughter, bad microphones) will be worse than on the LibriSpeech test. The action-item rules are tuned for English phrasing. See [FUTURE_ADDONS.md](FUTURE_ADDONS.md) for planned work.

## Development

```bash
pip install -r requirements-dev.txt
ruff check src tests tools
pytest -q                                  # offline: no Whisper or model downloads needed
python tools/screenshots.py docs/screenshots --audio eval/meetings/meeting_05.wav
```

CI runs lint and tests on Windows and Ubuntu with Python 3.11 and 3.12, plus `pip-audit`. Dependabot proposes grouped minor and patch updates every month.

## Licence

MIT © rrachitp. Speech evaluation data comes from [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0) and is downloaded by the script, not shipped. The WeSpeaker model is Apache-2.0.
