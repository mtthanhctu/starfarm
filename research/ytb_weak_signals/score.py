import sys
import numpy as np, pandas as pd, joblib
from scipy.sparse import hstack
sys.path.insert(0, sys.argv[1]); W = sys.argv[2]
from src.services import signals as S
t = pd.read_csv(f"{W}/ytb_units_translated.csv")
u = pd.read_csv(f"{W}/ytb_units_vi.csv").set_index("unit_id")
t = t.join(u[["video_id", "url", "unit_index", "preceding_context", "following_context"]], on="unit_id")
b = joblib.load(f"{W}/screen_s2.joblib"); w, c, m = b["model"]
t["learned_prob"] = m.predict_proba(hstack([w.transform(t.en), c.transform(t.en)]).tocsr())[:, 1].round(3)
def rules(texts, lexname):
    df = pd.DataFrame({"space_id": t.unit_id, "title": t.video_id, "Content": texts, "date": None, "source": ""})
    lex = S.load_named_lexicon(lexname) if lexname else {}
    f = S.run_corpus(df, lex, 2, semantic=False)[4]["_feats"]
    ver = np.zeros(len(t), int); stage = [""] * len(t); prac = [""] * len(t); cue = [""] * len(t)
    if f is not None and not f.empty:
        ver[f.loc[f.verify_eligible == 1, "doc"].astype(int).unique()] = 1
        for _, r in f.sort_values(["adoption", "evidence"], ascending=False).iterrows():
            i = int(r["doc"])
            if not stage[i]:
                stage[i], prac[i], cue[i] = S.STAGES.get(int(r["adoption"]), ""), str(r["practice"]), str(r["implemented_cue"] or "")
    return ver, stage, prac, cue
t["rule_verify_en"], t["rule_stage_en"], t["rule_practice_en"], t["rule_cue_en"] = rules(t.en.tolist(), "battambang")
t["rule_verify_vi"], t["rule_stage_vi"], t["rule_practice_vi"], _ = rules(t.vi.tolist(), None)
t["rule_verify"] = (t.rule_verify_en | t.rule_verify_vi).astype(int)
# English context from neighbouring translated units
en = dict(zip(t.unit_id, t.en))
t["context_before_en"] = [en.get(f"YT-{v}-U{i - 1:03d}", "") for v, i in zip(t.video_id, t.unit_index)]
t["context_after_en"] = [en.get(f"YT-{v}-U{i + 1:03d}", "") for v, i in zip(t.video_id, t.unit_index)]
t["weak_signal"] = ((t.learned_prob >= 0.8) & (t.rule_verify == 0)).astype(int)
t.to_csv(f"{W}/ytb_scored.csv", index=False, encoding="utf-8-sig")
print(len(t), "units; prob>=0.8:", int((t.learned_prob >= .8).sum()), "; >=0.9:", int((t.learned_prob >= .9).sum()),
      "; rule VERIFY en/vi/any:", int(t.rule_verify_en.sum()), int(t.rule_verify_vi.sum()), int(t.rule_verify.sum()),
      "; weak signals:", int(t.weak_signal.sum()))
print(t.learned_prob.describe(percentiles=[.5, .9, .95, .99]))
print(t[t.weak_signal == 1].groupby("video_id").size())
