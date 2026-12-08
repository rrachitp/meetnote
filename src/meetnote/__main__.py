"""MeetNote command line.

    python -m meetnote                                  # launch the desktop app
    python -m meetnote devices                          # list microphones and speakers (loopback)
    python -m meetnote record --minutes 30 --title "Standup"
    python -m meetnote import call.m4a                  # audio/video file or Teams/Zoom .vtt/.srt
    python -m meetnote process <id>                     # transcribe + speakers + notes
    python -m meetnote list
    python -m meetnote show <id>
    python -m meetnote export <id> --format md|vtt|srt|txt|json [--out file]
    python -m meetnote eval-notes eval/notes_heldout.jsonl
    python -m meetnote eval-speech eval/meetings --whisper base
"""
from __future__ import annotations

import argparse
import sys
import time


def _bar(i: int, n: int, msg: str) -> None:
    print(f"\r[{i:>3}/{n}] {msg[:60]:<60}", end="", flush=True)


def _cli(argv: list[str]) -> int:
    from .core.audio import fmt_time
    from .core.engine import MeetNote

    p = argparse.ArgumentParser(prog="meetnote", description="Offline meeting assistant.")
    p.add_argument("--home", help="Data folder (default: %%APPDATA%%\\MeetNote or ~/.meetnote)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices", help="List audio devices")
    pr = sub.add_parser("record", help="Record mic + system audio, then process")
    pr.add_argument("--minutes", type=float, default=60)
    pr.add_argument("--title", default="")
    pr.add_argument("--no-system", action="store_true")
    pr.add_argument("--no-mic", action="store_true")
    pi = sub.add_parser("import", help="Import an audio/video file or a .vtt/.srt transcript")
    pi.add_argument("path")
    pi.add_argument("--title", default="")
    pi.add_argument("--no-process", action="store_true")
    pp = sub.add_parser("process", help="Transcribe, find speakers and write notes")
    pp.add_argument("id")
    pp.add_argument("--retranscribe", action="store_true")
    sub.add_parser("list", help="List meetings")
    ps = sub.add_parser("show", help="Print a meeting's notes")
    ps.add_argument("id")
    pe = sub.add_parser("export", help="Export notes or transcript")
    pe.add_argument("id")
    pe.add_argument("--format", default="md", choices=["md", "vtt", "srt", "txt", "json"])
    pe.add_argument("--out")
    pn = sub.add_parser("eval-notes", help="Precision/recall of action items and decisions")
    pn.add_argument("file")
    pv = sub.add_parser("eval-speech", help="WER and diarization error rate on the LibriSpeech meetings")
    pv.add_argument("folder")
    pv.add_argument("--whisper", default="", help="Whisper model to score (omit to score diarization only)")
    pv.add_argument("--split", default="test", choices=["tune", "test", "all"])
    pv.add_argument("--known-speakers", action="store_true")
    args = p.parse_args(argv)
    eng = MeetNote(home=args.home)

    def find(mid: str):
        ms = [m for m in eng.library.all() if m.id.startswith(mid)]
        if len(ms) != 1:
            raise SystemExit(f"No unique meeting matches '{mid}'")
        return ms[0]

    if args.cmd == "devices":
        from .core.recorder import list_devices

        mics, spk = list_devices()
        print("Microphones:")
        for d in mics:
            print(f"  {d.name}   [{d.id}]")
        print("Speakers (recorded via loopback):")
        for d in spk:
            print(f"  {d.name}   [{d.id}]")
        if not mics and not spk:
            print("  no audio devices found")
    elif args.cmd == "record":
        eng.settings.record_mic = not args.no_mic
        eng.settings.record_system = not args.no_system
        m = eng.library.new(args.title)
        rec = eng.recorder(m)
        rec.start()
        print(f"Recording '{m.title}'. Press Ctrl+C to stop.")
        try:
            while rec.elapsed < args.minutes * 60:
                time.sleep(0.5)
                print(f"\r  {fmt_time(rec.elapsed)}", end="", flush=True)
        except KeyboardInterrupt:
            pass
        paths = rec.stop()
        for k, e in rec.errors.items():
            print(f"\n  ! {k}: {e}")
        eng.finish_recording(m, paths)
        eng.process(m, _bar)
        print(f"\nSaved {m.id}")
    elif args.cmd == "import":
        m = eng.library.import_file(args.path, args.title)
        if not args.no_process:
            eng.process(m, _bar)
        print(f"\nImported {m.id}: {m.title}")
    elif args.cmd == "process":
        m = eng.process(find(args.id), _bar, retranscribe=args.retranscribe)
        print(f"\n{len(m.segments)} segments, {len(m.speakers)} speakers, {len(m.notes.action_items)} action items")
    elif args.cmd == "list":
        for m in eng.library.all():
            print(f"{m.id}  {fmt_time(m.duration):>8}  {m.status:<10} {m.title}")
    elif args.cmd == "show":
        print(find(args.id).to_markdown())
    elif args.cmd == "export":
        text = find(args.id).export(args.format)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text)
            print(f"Wrote {args.out}")
        else:
            print(text)
    elif args.cmd == "eval-notes":
        from .core.evaluation import eval_notes

        r = eval_notes(args.file)
        print(f"{r.meetings} meetings")
        print("Action items:", r.actions.as_dict())
        print("Decisions:   ", r.decisions.as_dict())
    elif args.cmd == "eval-speech":
        import json

        from .core.embeddings import MfccEmbedder, NeuralEmbedder
        from .core.evaluation import eval_speech

        t = None
        if args.whisper:
            from .core.transcribe import WhisperTranscriber

            t = WhisperTranscriber(args.whisper, "en", eng.settings.device)
        embs = {"mfcc": MfccEmbedder(), "neural": NeuralEmbedder(eng.models_dir)}
        thr = {"mfcc": eng.settings.mfcc_threshold, "neural": eng.settings.neural_threshold}
        r = eval_speech(args.folder, t, embs, thr, args.split, args.known_speakers, _bar)
        print("\n" + json.dumps(r, indent=2))
    return 0


def main() -> int:
    if len(sys.argv) > 1:
        return _cli(sys.argv[1:])
    from .ui.app import main as gui_main

    return gui_main()


if __name__ == "__main__":
    sys.exit(main())
