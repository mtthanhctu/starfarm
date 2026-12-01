"""Build passage units from the Vietnamese YouTube transcripts (one file per video)."""
import re, sys, json
from pathlib import Path
import pandas as pd
sys.path.insert(0, sys.argv[1])
from agrisignal.agri_signal_engine import sentences
SRC = Path(sys.argv[2]); OUT = Path(sys.argv[3])
files = sorted(p for p in SRC.glob("*.txt"))
by_id = {}
for p in files:
    m = re.match(r"youtube-(.+?)( 2)?(_en)?\.txt$", p.name)
    vid, dup, en = m.group(1), bool(m.group(2)), bool(m.group(3))
    d = by_id.setdefault(vid, {})
    if en: d["en"] = p
    elif dup or "vi" not in d: d["vi"] = p          # prefer the ' 2' re-transcription (better punctuation)
    d.setdefault("all", []).append(p.name)

def clean(t):
    t = re.sub(r"\[(?:Music|Clapping|Âm nhạc|Vỗ tay)[^\]]*\]", " ", t, flags=re.I)
    t = re.sub(r"^\s*(?:I\s*)+$", " ", t, flags=re.M)               # 'I I' caption artefacts
    return t

def units_from(text, target=300, maxs=5):
    t = clean(text)
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    punct = sum(l.rstrip()[-1:] in ".!?" for l in lines) / max(len(lines), 1)
    flat = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if punct < 0.2 and flat.count(".") < len(flat) / 400:          # auto-captions without punctuation
        w = flat.split(); sents = [" ".join(w[i:i + 25]) for i in range(0, len(w), 25)]
    else:
        sents = sentences(flat)
    out, cur = [], []
    for s in sents:
        cur.append(s)
        if len(" ".join(cur)) >= target or len(cur) >= maxs:
            out.append(" ".join(cur)); cur = []
    if cur: out.append(" ".join(cur))
    return out

rows = []
for vid, d in by_id.items():
    txt = d["vi"].read_text(encoding="utf-8", errors="replace")
    us = units_from(txt)
    for k, u in enumerate(us):
        rows.append(dict(video_id=vid, url=f"https://www.youtube.com/watch?v={vid}", file=d["vi"].name,
                         unit_id=f"YT-{vid}-U{k + 1:03d}", unit_index=k + 1, Content=u,
                         preceding_context=us[k - 1] if k else "", following_context=us[k + 1] if k + 1 < len(us) else "",
                         has_en_transcript=int("en" in d)))
df = pd.DataFrame(rows)
df.to_csv(OUT / "ytb_units_vi.csv", index=False, encoding="utf-8-sig")
print(len(by_id), "videos;", len(df), "units; chars", df.Content.str.len().sum())
print(df.groupby("video_id").size().describe())
print(df.groupby("video_id").size().sort_values().tail(3))
json.dump({k: v["all"] for k, v in by_id.items()}, open(OUT / "video_files.json", "w"), indent=1)
