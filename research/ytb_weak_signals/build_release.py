"""YouTube corpus files in the same layout as 1_Cambodia_Battambang (English only).

    uv run python research/ytb_weak_signals/build_release.py OUT_DIR/

Writes
  AgriSignal_YouTube_semantic_evaluation_pool.csv  - 1,238 passages, same columns as the Battambang pool
  AgriSignal_YouTube_sentence_annotations.csv      - 3,829 sentences with their automatic labels
  STARFARM_silver_verify_YouTube_1238.csv          - same columns as STARFARM_gold_verify_semantic_996.csv, but the
                                                      label is AUTOMATIC (silver): replace it by the adjudicated human
                                                      labels when the agreement sample has been annotated
  Codebook_gold_verify_YouTube.md                  - the definition used in the YouTube agreement sample
"""
import hashlib
import sys
import unicodedata
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "research" / "agreement_sample"))
from english_only import has_vietnamese, to_english  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
t = pd.read_csv(HERE / "data/ytb_scored.csv").sort_values(["video_id", "unit_index"]).reset_index(drop=True)
sen = pd.read_csv(HERE / "data/ytb_sentences_labelled.csv")
_h = lambda x: hashlib.sha256(unicodedata.normalize("NFC", str(x)).strip().encode("utf-8")).hexdigest()  # noqa: E731

content = t.en.map(to_english)
silver = ((t.rule_verify == 1) | (t.learned_prob >= 0.5)).astype(int)
group = [("weak_signal" if w else "rule_verify" if v else "screen_positive" if p >= .5 else "screen_negative")
         for w, v, p in zip(t.weak_signal, t.rule_verify, t.learned_prob)]
sid = sen.groupby("unit_id").sentence_id.apply(lambda x: ";".join(x))
pool = pd.DataFrame({
    "Content": content, "Source": "youtube/" + t.video_id, "unit_id": t.unit_id, "sentence_ids": t.unit_id.map(sid).fillna(""),
    "paragraph_ids": t.unit_index, "sentence_count": t.unit_id.map(sen.groupby("unit_id").size()).fillna(1).astype(int),
    "source_archive": "ytb_videos.zip", "annotation_colors": "", "color_spans": "[]", "annotated_evidence": "",
    "review_group": group, "source_signal_silver": silver,
    "preceding_context": t.context_before_en.map(to_english), "following_context": t.context_after_en.map(to_english),
    "gold_signal": "", "gold_verify": "", "review_notes": "", "video_url": t.url})
pool.to_csv(OUT / "AgriSignal_YouTube_semantic_evaluation_pool.csv", index=False, encoding="utf-8-sig")

notes = [f"Automatic label (not human-verified); learned screen p={p:.3f}; rules: {(s if isinstance(s, str) and s else 'no candidate')}"
         f"{'; WEAK SIGNAL' if w else ''}; source=youtube/{v}"
         for p, s, w, v in zip(t.learned_prob, t.rule_stage_en, t.weak_signal, t.video_id)]
pd.DataFrame({"doc": range(len(t)), "text_sha256": content.map(_h), "gold_verify": silver,
              "text_for_annotation": content, "annotator_notes": notes}).to_csv(
    OUT / f"STARFARM_silver_verify_YouTube_{len(t)}.csv", index=False, encoding="utf-8-sig")

s2 = sen.sort_values("sentence_id")
pd.DataFrame({
    "sentence_id": s2.sentence_id, "document_id": "youtube/" + s2.video_id, "unit_id": s2.unit_id,
    "sentence_index": s2.sentence_id.str[-2:].astype(int), "text": s2.sentence.map(to_english),
    "previous_sentence": s2.prev_sentence.map(to_english), "next_sentence": s2.next_sentence.map(to_english),
    "automatic_label": s2.auto_label, "screen_prob": s2.prob, "rule_stage": s2.rule_stage.fillna(""),
    "gold_label": "", "review_status": "needs_human_adjudication", "video_url": s2.url}).to_csv(
    OUT / "AgriSignal_YouTube_sentence_annotations.csv", index=False, encoding="utf-8-sig")

src = (ROOT / "research/agreement_sample/build_youtube_workbooks.py").read_text(encoding="utf-8")
ns = {}; exec(src[src.index("CODEBOOK = ["):src.index("]\n\n\ndef write_codebook")] + "]", ns)
md = [f"# {x}" if k == "title" else f"\n## {x}\n" if k == "h" else f"- {x}" if k == "b" else x for k, x in ns["CODEBOOK"]]
(OUT / "Codebook_gold_verify_YouTube.md").write_text("\n".join(md) + "\n", encoding="utf-8")

for f in OUT.glob("*.csv"):
    d = pd.read_csv(f, dtype=str).fillna("")
    left = int(d.drop(columns=[c for c in d.columns if c in ("annotator_notes",)], errors="ignore")
               .apply(lambda col: col.map(has_vietnamese)).to_numpy().sum())
    print(f.name, d.shape, "cells with Vietnamese:", left)
print("silver positives", int(silver.sum()), "of", len(t))
