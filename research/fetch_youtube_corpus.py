"""Grow the YouTube corpus (ytb_videos/) with transcripts AND the metadata AgriSignal needs.

Run it on a machine that can reach YouTube (the cloud session that built the extract could not):

    uv sync --inexact --extra transcribe
    uv run python research/fetch_youtube_corpus.py --out ytb_videos \
        --search "Cùng nông dân ra đồng" --search "kỹ thuật trồng sầu riêng" --per-query 30
    uv run python research/fetch_youtube_corpus.py --out ytb_videos --urls links.txt   # one URL per line

For every video it writes `youtube-<id>.txt` (same format as the existing files) and appends a row
to `ytb_videos/metadata.csv`: video_id, url, title, channel, channel_id, upload_date, duration_s,
transcript_source. Upload date and channel are what the emergence ranking needs (growth,
recency, independent sources); the first 29 files had none.

Transcript source, in order: Vietnamese subtitles uploaded by the channel, YouTube's automatic
Vietnamese captions, then (with --whisper) the audio transcribed by Whisper through Starfarm's
transcription service. Videos already present in --out are skipped.
"""
from __future__ import annotations

import argparse
import csv
import html
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIELDS = ["video_id", "url", "title", "channel", "channel_id", "upload_date", "duration_s", "transcript_source"]


def vtt_to_text(vtt: str) -> str:
    """WebVTT captions -> plain text, without timing lines, tags or the rolling duplicates of auto-captions."""
    out: list[str] = []
    for line in vtt.splitlines():
        line = line.strip()
        if (not line or line == "WEBVTT" or "-->" in line or line.isdigit()
                or re.match(r"^(Kind|Language|NOTE|STYLE)\b", line)):
            continue
        line = html.unescape(re.sub(r"<[^>]+>", "", line)).strip()
        if line and (not out or line != out[-1]):
            out.append(line)
    # auto-captions repeat the previous line as the start of the next one: drop exact prefixes
    merged: list[str] = []
    for line in out:
        if merged and line.startswith(merged[-1]):
            merged[-1] = line
        else:
            merged.append(line)
    return "\n".join(merged)


def video_ids(args) -> list[str]:
    import yt_dlp
    urls: list[str] = []
    if args.urls:
        urls += [u.strip() for u in Path(args.urls).read_text(encoding="utf-8").splitlines() if u.strip()]
    urls += [f"ytsearch{args.per_query}:{q}" for q in args.search]
    urls += args.channel
    ids: list[str] = []
    with yt_dlp.YoutubeDL({"quiet": True, "extract_flat": True, "skip_download": True}) as ydl:
        for u in urls:
            info = ydl.extract_info(u, download=False)
            entries = info.get("entries") or [info]
            for e in entries:
                if e and e.get("id") and len(e["id"]) == 11:
                    ids.append(e["id"])
    return list(dict.fromkeys(ids))


def fetch(vid: str, out: Path, max_minutes: int, whisper: bool) -> dict | None:
    import yt_dlp
    url = f"https://www.youtube.com/watch?v={vid}"
    with tempfile.TemporaryDirectory() as tmp:
        opts = {"quiet": True, "skip_download": True, "noplaylist": True,
                "writesubtitles": True, "writeautomaticsub": True, "subtitleslangs": ["vi", "vi-VN"],
                "subtitlesformat": "vtt", "outtmpl": f"{tmp}/%(id)s.%(ext)s"}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        if info.get("duration") and info["duration"] > max_minutes * 60:
            print(f"skip {vid}: {info['duration'] // 60} min > {max_minutes} min")
            return None
        manual = set((info.get("subtitles") or {}).keys())
        vtts = sorted(Path(tmp).glob(f"{vid}*.vtt"))
        text, source = "", ""
        if vtts:
            text = vtt_to_text(vtts[0].read_text(encoding="utf-8", errors="replace"))
            source = "subtitles" if manual & {"vi", "vi-VN"} else "auto-captions"
        if not text.strip() and whisper:
            from src.services import transcribe as tr
            meta: dict = {}
            audio, _ = tr.download_audio_from_youtube(url, tmp, meta)
            text = tr.transcribe_audio(audio, "small", tr.get_available_devices()[0]).get("text", "")
            source = "whisper-small"
        if not text.strip():
            print(f"skip {vid}: no Vietnamese transcript (use --whisper)")
            return None
    (out / f"youtube-{vid}.txt").write_text(text, encoding="utf-8")
    raw = info.get("upload_date") or ""
    return {"video_id": vid, "url": url, "title": info.get("title", ""), "channel": info.get("channel") or info.get("uploader", ""),
            "channel_id": info.get("channel_id", ""), "duration_s": info.get("duration", ""),
            "upload_date": f"{raw[:4]}-{raw[4:6]}-{raw[6:]}" if len(raw) == 8 else "", "transcript_source": source}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=Path("ytb_videos"))
    ap.add_argument("--urls", help="text file with one video / playlist / channel URL per line")
    ap.add_argument("--search", action="append", default=[], help="YouTube search query (repeatable)")
    ap.add_argument("--channel", action="append", default=[], help="channel or playlist URL (repeatable)")
    ap.add_argument("--per-query", type=int, default=20)
    ap.add_argument("--max-minutes", type=int, default=90)
    ap.add_argument("--whisper", action="store_true", help="transcribe with Whisper when there are no captions")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    have = {re.match(r"youtube-(.{11})", p.name).group(1) for p in a.out.glob("youtube-*.txt")
            if re.match(r"youtube-(.{11})", p.name)}
    meta_path = a.out / "metadata.csv"
    new = not meta_path.exists()
    added = 0
    with open(meta_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for vid in video_ids(a):
            if vid in have:
                continue
            try:
                row = fetch(vid, a.out, a.max_minutes, a.whisper)
            except Exception as e:                       # one bad video must not stop the run
                print(f"skip {vid}: {e}")
                continue
            if row:
                w.writerow(row); f.flush(); added += 1
                print(f"+ {vid} {row['upload_date']} {row['channel']} ({row['transcript_source']})")
    print(f"{added} new transcripts in {a.out}; metadata in {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
