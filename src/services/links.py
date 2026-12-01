"""Batch link import for the Innovation Pipeline (1.9.2).

A user uploads ONE file (CSV, XLSX, TXT, Markdown or HTML) that contains many links:
web articles, YouTube videos, YouTube playlists or channels. This module

* finds every http(s) link in every cell or line (a "url"/"link" column is not required),
* normalises YouTube links (youtu.be, shorts, embed, watch?v=...&list=...) to one video URL,
* separates web articles from YouTube videos, and lists playlists/channels apart,
* optionally expands playlists/channels into their videos with yt-dlp (no download),
* removes duplicates and reports what was skipped and why.

The result fills the pipeline's "Web links" and "YouTube" boxes, so the user sees
every source before the run starts.
"""
from __future__ import annotations

import io
import re
from urllib.parse import parse_qs, urlparse

MAX_LINK_FILE_BYTES = 10 * 1024 * 1024
MAX_LINKS_IN_FILE = 5_000

_URL_RX = re.compile(r"""(?:https?://|www\.|youtu\.be/|(?:m\.)?youtube\.com/)[^\s<>"'`|\\]+""", re.I)
_TRAILING = ".,;:!?)]}>»”’'\""
_YT_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be",
             "www.youtube-nocookie.com", "youtube-nocookie.com"}
_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")

EXAMPLE_LINKS = [
    ("https://news.mongabay.com/2023/07/vietnamese-rice-farmers-go-high-tech-to-anticipate-a-low-water-future/",
     "web", "Rice farmers in Tra Vinh use alternate wetting and drying with smart pumps"),
    ("https://www.weforum.org/stories/2023/07/vietnam-water-scarcity-rice-farming-technology/",
     "web", "Smartphone water-level monitoring in Mekong Delta rice fields"),
    ("https://www.news4jax.com/business/2024/04/23/in-vietnam-farmers-reduce-methane-emissions-by-changing-how-they-grow-rice/",
     "web", "Long An farmers try alternate wetting and drying and drone fertilising"),
    ("https://www.irri.org/news-and-events/news/irri-showcases-drone-assisted-rice-farming-laguna-farmers",
     "web", "Drone-assisted rice farming demonstrated to farmers in Laguna, Philippines"),
    ("https://www.cgiar.org/news-events/news/seeing-beyond-the-visible-how-drones-are-revolutionizing-rice-farming-in-india-and-the-philippines",
     "web", "Drones for seeding, monitoring and spraying in India and the Philippines"),
    ("https://www.robotics247.com/article/vietnam_farmers_find_greater_roi_with_xag_agricultural_drone",
     "web", "A Vietnamese rice farmer uses a drone for spraying, fertilising and direct seeding"),
    ("https://www.youtube.com/watch?v=msHdoDc5M5s", "youtube",
     "Vietnamese farm programme: transcribed, then translated into English by the pipeline"),
    ("https://youtu.be/vVma1ftZIdg", "youtube", "Short youtu.be form is recognised too"),
    ("https://www.youtube.com/watch?v=yekM9ENQb7E&t=95s", "youtube", "Time stamps are removed"),
]


def example_csv() -> bytes:
    import csv
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["url", "type", "note"])
    w.writerows(EXAMPLE_LINKS)
    return ("﻿" + buf.getvalue()).encode("utf-8")


# --------------------------------------------------------------------------- reading
def _cells_text(raw: bytes, filename: str) -> list[str]:
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xlsm")):
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=False)
        out = []
        for ws in wb.worksheets:
            for row in ws.iter_rows():
                for c in row:
                    v = getattr(c, "hyperlink", None)
                    if v is not None and getattr(v, "target", None):
                        out.append(str(v.target))
                    if c.value is not None:
                        s = str(c.value)
                        m = re.match(r'^=HYPERLINK\("([^"]+)"', s, re.I)   # =HYPERLINK("url","label")
                        out.append(m.group(1) if m else s)
        return out
    if name.endswith((".xls", ".docx", ".pdf", ".zip")):
        raise ValueError("Use a CSV, XLSX, TXT, Markdown or HTML file.")
    text = raw.decode("utf-8-sig", errors="replace")
    if name.endswith((".csv", ".tsv")):
        import csv
        delim = "\t" if name.endswith(".tsv") else ","
        return [cell for row in csv.reader(io.StringIO(text), delimiter=delim) for cell in row]
    return text.splitlines()


def find_links(raw: bytes, filename: str) -> list[str]:
    """Every link in the file, in reading order (duplicates kept; see :func:`sort_links`)."""
    if len(raw) > MAX_LINK_FILE_BYTES:
        raise ValueError("The link file is too large (max 10 MB).")
    found: list[str] = []
    for cell in _cells_text(raw, filename):
        for m in _URL_RX.finditer(cell):
            u = m.group(0).rstrip(_TRAILING)
            if u.lower().startswith(("www.", "youtu.be/", "youtube.com/", "m.youtube.com/")):
                u = "https://" + u
            found.append(u)
            if len(found) > MAX_LINKS_IN_FILE:
                raise ValueError(f"More than {MAX_LINKS_IN_FILE:,} links in one file: split it.")
    return found


# --------------------------------------------------------------------------- classifying
def classify(url: str) -> tuple[str, str]:
    """-> (kind, normalised url); kind in web | youtube | youtube_list | invalid."""
    try:
        p = urlparse(url.strip())
    except ValueError:
        return "invalid", url
    if p.scheme not in ("http", "https") or not p.netloc or "." not in p.netloc:
        return "invalid", url
    host = p.netloc.lower().split("@")[-1].split(":")[0]
    if host not in _YT_HOSTS:
        return "web", url.strip()
    q = parse_qs(p.query)
    path = p.path.rstrip("/")
    vid = ""
    if host == "youtu.be":
        vid = path.lstrip("/").split("/")[0]
    elif path == "/watch":
        vid = (q.get("v") or [""])[0]
    else:
        m = re.match(r"^/(shorts|embed|live|v)/([A-Za-z0-9_-]{11})", path)
        if m:
            vid = m.group(2)
    if vid and _VIDEO_ID.match(vid):
        return "youtube", f"https://www.youtube.com/watch?v={vid}"
    if path == "/playlist" and q.get("list"):
        return "youtube_list", f"https://www.youtube.com/playlist?list={q['list'][0]}"
    if re.match(r"^/(@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+)(/(videos|shorts|streams|featured))?$", path):
        base = re.match(r"^/(@[^/]+|channel/[^/]+|c/[^/]+|user/[^/]+)", path).group(0)
        return "youtube_list", f"https://www.youtube.com{base}/videos"
    return "invalid", url


def expand_youtube_list(url: str, limit: int) -> list[str]:
    """Video URLs of a playlist or channel (flat listing: metadata only, nothing downloaded)."""
    try:
        import yt_dlp
    except ImportError as e:
        raise RuntimeError("yt-dlp is not installed (uv sync --inexact --extra audio)") from e
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True,
            "playlistend": max(1, int(limit)), "socket_timeout": 20}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False) or {}
    out = []
    for e in info.get("entries") or []:
        if not e:
            continue
        vid = e.get("id") or ""
        if _VIDEO_ID.match(str(vid)):
            out.append(f"https://www.youtube.com/watch?v={vid}")
        if len(out) >= limit:
            break
    return out


def sort_links(links: list[str], expand_lists: bool = True, max_per_list: int = 25,
               expander=None) -> dict:
    """Split, normalise, de-duplicate and (optionally) expand playlists/channels."""
    expander = expander or globals()["expand_youtube_list"]
    web, yt, lists, invalid = [], [], [], []
    seen: set[str] = set()
    duplicates = 0

    def add(target: list, u: str):
        nonlocal duplicates
        key = u.lower().rstrip("/")
        if key in seen:
            duplicates += 1
            return
        seen.add(key)
        target.append(u)

    for raw in links:
        kind, u = classify(raw)
        if kind == "web":
            add(web, u)
        elif kind == "youtube":
            add(yt, u)
        elif kind == "youtube_list":
            if u.lower() in {x["url"].lower() for x in lists}:
                duplicates += 1
                continue
            entry = {"url": u, "videos": 0, "error": ""}
            if expand_lists:
                try:
                    vids = expander(u, max_per_list)
                    before = len(yt)
                    for v in vids:
                        add(yt, v)
                    entry["videos"] = len(yt) - before
                except Exception as e:  # noqa: BLE001 - reported to the user
                    entry["error"] = str(e)[:200]
            else:
                entry["error"] = "not expanded (option turned off)"
            lists.append(entry)
        else:
            invalid.append(raw[:200])
    return {"web": web, "youtube": yt, "lists": lists, "invalid": invalid[:50], "n_invalid": len(invalid),
            "duplicates": duplicates, "found": len(links)}
