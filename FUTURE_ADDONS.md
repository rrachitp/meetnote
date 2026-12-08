# Future add-ons

A backlog written so a contributor (human or AI) can pick an item up without extra context. Each item says why it
matters, where the code goes, a suggested approach and how to tell it is done.

## How to work on this repo

1. Read `README.md` (architecture, design notes), then `src/meetnote/core/engine.py` (the pipeline),
   `core/diarize.py` and `core/summarize.py`.
2. Layering: `core/` never imports Qt. The UI calls `MeetNote` methods from a `Worker` thread and only touches
   widgets in the main thread (see `RecordPage._poll`, which drains queues filled by recorder threads).
3. Storage: one folder per meeting with `meeting.json` (written atomically) and the audio files. A format change
   must keep `Meeting.from_dict` able to read old files (use `.get()` with defaults).
4. Definition of done for every item:
   - `ruff check src tests tools` and `pytest -q` are clean, and tests still run offline (no Whisper or model
     downloads in tests: use `FakeTranscriber` and the MFCC embedder).
   - New behaviour has a test; new UI flows are exercised in `tests/test_ui_smoke.py`.
   - Any number in the README comes from an actual run (`eval-notes`, `eval-speech`), with the command shown.
   - Screenshots regenerated with `python tools/screenshots.py docs/screenshots --audio <wav>`.

Priorities: **P1** next release, **P2** soon, **P3** later.

---

## P1

### F1. Overlapping speech
- **Why:** real meetings have people talking over each other; today every 10 ms frame gets exactly one speaker.
- **Where:** `core/diarize.py` (`_frame_labels`, `assign`), scoring in `der()` (currently ignores overlap).
- **Approach:** mark windows whose embedding is far from every centroid but close to two as "overlap"; or add the
  pyannote segmentation ONNX model as an optional step. Extend `make_eval_set.py` with a `--overlap` option that
  lets turns overlap by 0.3-1.0 s.
- **Done when:** DER on an overlap version of the test set is reported for both modes, and the transcript shows
  both names on overlapped turns.

### F2. Calendar and app detection
- **Why:** users forget to press Record.
- **Where:** new `core/watch.py`, tray integration in `ui/app.py`.
- **Approach:** poll the foreground window title every few seconds (`ctypes` `GetForegroundWindow` /
  `GetWindowTextW`) for Zoom, Teams and "Meet - " in browsers; show a toast "Record this call?". Optional: read
  today's events from an `.ics` URL and pre-fill the title and attendee names (used as speaker name suggestions).
- **Done when:** a unit test feeds fake window titles; starting a Teams call shows the prompt within 5 s.

### F3. Speaker profiles across meetings
- **Why:** renaming "Speaker 2" to "Rahul" every week is tedious.
- **Where:** `core/library.py` (store mean embeddings per named speaker in `home/voices.json`), `core/diarize.py`.
- **Approach:** when a speaker is renamed, save the cluster centroid (neural embeddings only). After clustering a new
  meeting, match centroids with cosine similarity > 0.75 and pre-fill names, marked "suggested".
- **Done when:** test with synthetic voices: rename in meeting 1, meeting 2 gets the name automatically.

## P2

### F4. Ask your meetings
- Search exists; add "What did we decide about pricing last month?" with retrieval over all transcripts (BM25 over
  turns, the same `make_client` LLM), answering with links to timestamps. Reuse the approach from `ragdesk`.

### F5. Better offline notes with a small local model
- Package an optional `llama.cpp` server launcher (Qwen2.5 1.5B GGUF) so notes improve without installing Ollama.
  Compare against the rules on `eval/notes_heldout.jsonl` and report both in the README.

### F6. Hinglish evaluation
- Add a small Hindi-English code-switched test set (recorded with consent) and report WER for `small` vs
  `large-v3` with and without `language="hi"`.

## P3

### F7. Export to Notion / Google Docs / email
### F8. Audio clean-up before transcription (RNNoise-style noise suppression via ONNX)
### F9. Live captions overlay window (always-on-top, click-through)
