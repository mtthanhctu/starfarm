"""Extract 'weak signals' from a new corpus (e.g. YouTube transcripts) for human review.

Definition used here (agreed 13 Nov 2026): a WEAK SIGNAL is a passage that a learned
screen scores as positive with a HIGH probability (default p >= 0.8) while the strict
AgriSignal rules did NOT mark it as an adopted practice (no VERIFY). These are
candidates the rules may miss; they are not decisions.

    uv run python research/extract_weak_signals.py transcripts.csv --out weak_signals.xlsx
    uv run python research/extract_weak_signals.py transcripts_folder/ --threshold 0.8

Input
  * CSV / XLSX with one transcript per row. The text column is found automatically
    (text, content, transcript, ...) or given with --text-col. Optional columns, kept in
    the output: url / video_url, title, channel, upload_date / published / date.
  * or a folder of .txt files (one transcript per file; the file name becomes the title).

Models (both trained on the 996 English Battambang interview units, gold_verify labels)
  * tfidf  - TF-IDF + logistic regression (S0), ships with the repo, always available.
  * hybrid - BGE + rule features (H1), used when the BGE model has been downloaded
             (uv run python research/download_models.py) and the embeddings extra installed.
  Both are English-only. Non-English passages are flagged; translate them first.

Output: an Excel workbook with the weak signals (highest score first), every scored
passage, and a README sheet stating the settings.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agrisignal.agri_signal_engine import sentences  # noqa: E402
from src.core.utils import detect_text_language  # noqa: E402
from src.services import signals as S  # noqa: E402

TEXT_COLS = ["text", "content", "transcript", "transcription", "Content", "Text", "body"]
OPTIONAL = {"url": ["url", "video_url", "link", "source_url"], "title": ["title", "video_title"],
            "channel": ["channel", "uploader", "source", "publisher"],
            "date": ["upload_date", "published", "published_at", "date"]}


def _pick(df: pd.DataFrame, names: list[str]) -> str | None:
    low = {c.lower(): c for c in df.columns}
    return next((low[n.lower()] for n in names if n.lower() in low), None)


def load_corpus(path: Path, text_col: str | None) -> pd.DataFrame:
    if path.is_dir():
        rows = [{"title": p.stem, "text": p.read_text(encoding="utf-8", errors="replace")}
                for p in sorted(path.glob("*.txt"))]
        if not rows:
            raise SystemExit(f"No .txt files in {path}")
        return pd.DataFrame(rows).assign(url="", channel="", date="")
    df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path, encoding="utf-8-sig")
    tcol = text_col or _pick(df, TEXT_COLS)
    if not tcol or tcol not in df:
        raise SystemExit(f"No text column found; columns are {list(df.columns)}. Use --text-col.")
    out = pd.DataFrame({"text": df[tcol].fillna("").astype(str)})
    for key, names in OPTIONAL.items():
        c = _pick(df, names)
        out[key] = df[c].fillna("").astype(str) if c else ""
    if (out["title"] == "").all():
        out["title"] = [f"transcript {i + 1}" for i in range(len(out))]
    return out


def split_units(corpus: pd.DataFrame, size: int) -> pd.DataFrame:
    """Consecutive passages of `size` sentences, like the 1-5 sentence Battambang units."""
    rows = []
    for ti, r in corpus.iterrows():
        sents = sentences(re.sub(r"\s+", " ", r["text"]).strip()) if "\n" not in r["text"] else sentences(r["text"])
        if not sents and r["text"].strip():
            sents = [r["text"].strip()]
        for k in range(0, len(sents), size):
            rows.append({"transcript": ti + 1, "title": r["title"], "url": r["url"], "channel": r["channel"],
                         "date": r["date"], "unit_in_transcript": k // size + 1,
                         "context_before": sents[k - 1] if k else "",
                         "Content": " ".join(sents[k:k + size]),
                         "context_after": sents[k + size] if k + size < len(sents) else ""})
    return pd.DataFrame(rows)


def tfidf_scores(texts: list[str]) -> np.ndarray:
    import joblib
    bundle = joblib.load(ROOT / "research" / "models" / "tfidf_verify.joblib")
    return bundle["pipeline"].predict_proba(texts)[:, 1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path, default=Path("weak_signals.xlsx"))
    ap.add_argument("--text-col")
    ap.add_argument("--threshold", type=float, default=0.8, help="minimum learned probability (default 0.8)")
    ap.add_argument("--unit-sentences", type=int, default=3)
    ap.add_argument("--lexicon", default="battambang", help="extra rule lexicon ('' for none)")
    ap.add_argument("--min-adoption", type=int, default=2)
    a = ap.parse_args(argv)

    corpus = load_corpus(a.input, a.text_col)
    units = split_units(corpus, a.unit_sentences)
    if units.empty:
        raise SystemExit("The corpus is empty.")
    units["language"] = [detect_text_language(t) for t in units["Content"]]

    # strict rules: is the passage a VERIFY (adopted practice) under AgriSignal?
    lex = S.load_named_lexicon(a.lexicon or None)
    df = units.rename(columns={"title": "title"}).assign(space_id=units.index.astype(str))
    result = S.run_corpus(df[["space_id", "title", "Content"]].assign(date=None, source=""), lex,
                          a.min_adoption, semantic=False)
    feats = result[4].get("_feats")
    rule = np.zeros(len(units), dtype=int)
    best = {}
    if feats is not None and not feats.empty:
        ok = feats["verify_eligible"].astype(int) == 1
        rule[feats.loc[ok, "doc"].astype(int).unique()] = 1
        for _, r in feats.sort_values(["adoption", "evidence"], ascending=False).iterrows():
            best.setdefault(int(r["doc"]), r)
    units["rule_verify"] = rule
    units["rule_practice"] = [str(best[i]["practice"]) if i in best else "" for i in range(len(units))]
    units["rule_stage"] = [S.STAGES.get(int(best[i]["adoption"]), "") if i in best else "" for i in range(len(units))]

    # learned screen: H1 when available, else TF-IDF (S0)
    learned = S.run_learned_screen(df[["space_id", "title", "Content"]], feats)
    if learned.get("available"):
        units["learned_prob"] = learned["prob"]
        model = f"H1 hybrid ({learned['model']} + rule features)"
    else:
        units["learned_prob"] = tfidf_scores(units["Content"].tolist())
        model = f"S0 TF-IDF + logistic regression (H1 unavailable: {learned.get('reason')})"
    units["learned_prob"] = units["learned_prob"].astype(float).round(3)
    units["english"] = (units["language"] == "en").astype(int)

    weak = units[(units.learned_prob >= a.threshold) & (units.rule_verify == 0)].sort_values(
        "learned_prob", ascending=False)
    cols = ["learned_prob", "title", "channel", "date", "url", "unit_in_transcript", "context_before", "Content",
            "context_after", "language", "rule_stage", "rule_practice"]
    readme = pd.DataFrame({"item": [
        "Definition", "Learned model", "Threshold", "Rules", "Units", "Transcripts", "Passages scored",
        "Weak signals", "Rule VERIFY passages", "Non-English passages", "Caution"], "value": [
        "learned probability >= threshold AND the strict rules did not mark the passage VERIFY",
        model, a.threshold, f"AgriSignal 3.5, lexicon '{a.lexicon}', VERIFY gate {a.min_adoption}",
        f"{a.unit_sentences} consecutive sentences", len(corpus), len(units), len(weak), int(rule.sum()),
        int((units.language != "en").sum()),
        "Both learned models were trained on English Battambang interviews (gold_verify). Scores on other "
        "genres or languages are not validated: these are candidates for human review, not decisions."]})
    with pd.ExcelWriter(a.out, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        weak[cols].to_excel(xw, sheet_name="Weak_signals", index=False)
        units[cols[:7] + ["Content", "context_after", "language", "rule_verify", "rule_stage", "rule_practice"]] \
            .sort_values("learned_prob", ascending=False).to_excel(xw, sheet_name="All_passages", index=False)
    print(f"{len(corpus)} transcripts, {len(units)} passages, {len(weak)} weak signals "
          f"(p >= {a.threshold}, not rule VERIFY) -> {a.out}\nmodel: {model}")
    if (units.language != "en").any():
        print(f"WARNING: {(units.language != 'en').sum()} passages are not English; translate them first.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
