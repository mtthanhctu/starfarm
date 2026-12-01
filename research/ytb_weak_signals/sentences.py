"""Sentence-level automatic labels for the YouTube corpus (Mathieu: 'sentences ... automatically labelled')."""
import re, sys
import numpy as np, pandas as pd, joblib
from scipy.sparse import hstack
sys.path.insert(0, sys.argv[1]); W = sys.argv[2]
from src.services import signals as S
t = pd.read_csv(f"{W}/ytb_scored.csv")
rows = []
for _, r in t.iterrows():
    en = re.sub(r"\s+", " ", str(r.en)).strip()
    prot = re.sub(r"\b(Mr|Mrs|Ms|Dr|No|St|Prof|Ltd|Co|vs|e\.g|i\.e)\.", lambda mm: mm.group(1).replace(".", "§") + "§", en)
    parts = [p.replace("§", ".").strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", prot) if p.strip()]
    for k, s in enumerate(parts):
        rows.append(dict(sentence_id=f"{r.unit_id}-S{k + 1:02d}", unit_id=r.unit_id, video_id=r.video_id, url=r.url,
                         sentence=s, prev_sentence=parts[k - 1] if k else "", next_sentence=parts[k + 1] if k + 1 < len(parts) else "",
                         passage_en=en, passage_vi=r.vi, passage_prob=r.learned_prob, passage_rule_verify_vi=r.rule_verify_vi))
d = pd.DataFrame(rows)
d = d[d.sentence.str.split().str.len() >= 6].reset_index(drop=True)      # drop fragments like "Thank you."
b = joblib.load(f"{W}/screen_s2.joblib"); w, c, m = b["model"]
d["prob"] = m.predict_proba(hstack([w.transform(d.sentence), c.transform(d.sentence)]).tocsr())[:, 1].round(3)
df = pd.DataFrame({"space_id": d.sentence_id, "title": d.video_id, "Content": d.sentence, "date": None, "source": ""})
f = S.run_corpus(df, S.load_named_lexicon("battambang"), 2, semantic=False)[4]["_feats"]
d["rule_verify"] = 0; d["rule_stage"] = ""; d["rule_practice"] = ""
if f is not None and not f.empty:
    for _, x in f.sort_values(["adoption", "evidence"], ascending=False).iterrows():
        i = int(x["doc"])
        if not d.at[i, "rule_stage"]:
            d.at[i, "rule_stage"] = S.STAGES.get(int(x["adoption"]), ""); d.at[i, "rule_practice"] = str(x["practice"])
        if int(x["verify_eligible"]) == 1:
            d.at[i, "rule_verify"] = 1
d["auto_label"] = np.select([d.rule_verify == 1, d.prob >= 0.8, d.prob >= 0.5],
                            ["positive (rule VERIFY)", "positive - WEAK SIGNAL (high score, not rule VERIFY)",
                             "positive (screen p >= 0.5)"], "negative")
d.to_csv(f"{W}/ytb_sentences_labelled.csv", index=False, encoding="utf-8-sig")
print(len(d), "sentences from", d.unit_id.nunique(), "passages,", d.video_id.nunique(), "videos")
print(d.auto_label.value_counts())
print(d.prob.describe(percentiles=[.9, .95, .99]).round(3).to_dict())
ws = d[d.auto_label.str.contains("WEAK")].sort_values("prob", ascending=False)
print(ws.video_id.value_counts().to_dict())
