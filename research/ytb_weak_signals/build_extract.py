"""Workbook for Mathieu: weak signals in the YouTube corpus."""
import sys, json
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

REPO, W, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, REPO); sys.path.insert(0, W)
from review_checks import CHECK, SCHECK

t = pd.read_csv(f"{W}/ytb_scored.csv")
val = pd.read_csv(f"{W}/learned_screen_validation.csv")
units_all = pd.read_csv(f"{W}/ytb_units_vi.csv")
files = json.load(open(f"{W}/video_files.json"))

# near-duplicate stories across videos (same testimony re-broadcast)
# (character TF-IDF cosine >= 0.6 on the Vietnamese transcript, between DIFFERENT videos;
#  MinHash on the English text misses them because each video was translated separately)
from sklearn.feature_extraction.text import TfidfVectorizer
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(t.vi)
Sim = (X @ X.T).toarray(); np.fill_diagonal(Sim, 0)
vid = t.video_id.to_numpy()
Sim[vid[:, None] == vid[None, :]] = 0
t["duplicate_of"] = [", ".join(t.unit_id[np.flatnonzero(Sim[i] >= 0.6)]) for i in range(len(t))]
size = pd.Series([1])
t["rank_all"] = t.learned_prob.rank(ascending=False, method="first").astype(int)

sen = pd.read_csv(f"{W}/ytb_sentences_labelled.csv")
ws_ = sen[sen.auto_label.str.contains("WEAK")].sort_values("prob", ascending=False)
pos_ = sen[sen.auto_label.str.startswith("positive") & ~sen.auto_label.str.contains("WEAK")].sort_values("prob", ascending=False)
assert all(x in SCHECK for x in ws_.sentence_id), [x for x in ws_.sentence_id if x not in SCHECK]
pool = t[t.rule_verify == 0].sort_values("learned_prob", ascending=False)
weak = pool[pool.learned_prob >= 0.8]
near = pool[(pool.learned_prob >= 0.68) & (pool.learned_prob < 0.8)]
missing = [u for u in pd.concat([weak, near]).unit_id if u not in CHECK]
assert not missing, missing

F = "Arial"; HF = Font(name=F, bold=True, color="FFFFFF"); HFILL = PatternFill("solid", fgColor="1F4E46")
BODY = Font(name=F, size=10); WRAP = Alignment(wrap_text=True, vertical="top"); THIN = Border(bottom=Side(style="thin", color="D0D0D0"))
GOOD = PatternFill("solid", fgColor="E6F4EA"); BAD = PatternFill("solid", fgColor="FDECEA")


def sheet(wb, name, df, widths):
    ws = wb.create_sheet(name)
    for j, (c, w) in enumerate(zip(df.columns, widths), 1):
        x = ws.cell(row=1, column=j, value=c); x.font, x.fill, x.alignment = HF, HFILL, Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = w
    for i, row in enumerate(df.itertuples(index=False), 2):
        for j, v in enumerate(row, 1):
            if isinstance(v, float) and np.isnan(v):
                v = ""
            x = ws.cell(row=i, column=j, value=v); x.font, x.alignment, x.border = BODY, WRAP, THIN
    ws.freeze_panes = "A2"; ws.row_dimensions[1].height = 32
    ws.auto_filter.ref = f"A1:{get_column_letter(len(df.columns))}{len(df) + 1}"
    return ws


def extract(df):
    out = pd.DataFrame({
        "rank": range(1, len(df) + 1), "learned_prob": df.learned_prob.values,
        "codebook_check (1 = adopted practice)": [CHECK[u][0] for u in df.unit_id],
        "new_or_changed": [CHECK[u][1] for u in df.unit_id], "codebook_note": [CHECK[u][2] for u in df.unit_id],
        "passage (English)": df.en.values, "context before (EN)": df.context_before_en.values,
        "context after (EN)": df.context_after_en.values, "passage (Vietnamese transcript)": df.vi.values,
        "video_url": df.url.values, "unit_id": df.unit_id.values, "duplicate_of": df.duplicate_of.values,
        "rule stage (EN rules)": df.rule_stage_en.fillna("no candidate").values,
        "rule stage (VI rules)": df.rule_stage_vi.fillna("no candidate").values})
    return out


def colour(ws, n):
    for i in range(2, n + 2):
        v = ws.cell(row=i, column=3).value
        ws.cell(row=i, column=3).fill = GOOD if v == 1 else BAD


wb = Workbook(); rd = wb.active; rd.title = "README"
rd.column_dimensions["A"].width = 3; rd.column_dimensions["B"].width = 125
pct = lambda k: int(round(100 * k))
v_pool = val[val.set == "CV pooled -> all"].iloc[0]; v_tr = val[val.set == "train VAAS -> test Battambang"].iloc[0]
n_weak_ok = sum(CHECK[u][0] for u in weak.unit_id)
n_near_ok = sum(CHECK[u][0] for u in near.unit_id)
lines = [
    ("t", "Weak signals in the YouTube corpus (STARFARM / AgriSignal) - extract for review"),
    ("", ""),
    ("h", "Definition (agreed)"),
    ("p", "A WEAK SIGNAL is a passage that the learned screen scores as positive with a HIGH probability (p >= 0.80) "
          "while the strict AgriSignal rules did NOT mark it as an adopted practice (no VERIFY). These are candidates "
          "that the rules miss, for human review; they are not decisions."),
    ("p", "Mathieu asked for SENTENCES: every translated passage was split into sentences (3,829 sentences of 6+ words) "
          "and each sentence received an automatic label (sheet All_sentences): 'positive - WEAK SIGNAL' (p >= 0.80, "
          "rules silent), 'positive (rule VERIFY)', 'positive (screen p >= 0.5)' or 'negative'. Passage-level results are "
          "kept because a sentence alone often loses who did what."),
    ("", ""),
    ("h", "Corpus"),
    ("p", f"ytb_videos.zip: {len(files)} distinct videos (29 files; 3 videos had two transcriptions, the cleaner one "
          f"was kept; 1 video also had an English file). Vietnamese automatic transcripts of agricultural TV programmes "
          f"(mostly 'Cùng nông dân ra đồng', Lộc Trời / Đồng Nai TV), durian, rice, mango, dragon fruit, vegetables."),
    ("p", f"Analysed: all {len(files)} videos, {len(t)} passages. 23 videos have punctuated transcripts and were cut into "
          f"passages of about 3 sentences (300-450 characters, like the Battambang and VAAS units). Video Ag0sYT6Yrqk "
          f"(a farmers' forum with the Minister, 4,969 caption lines without punctuation) was cut every 25 words "
          f"({int((t.video_id == 'Ag0sYT6Yrqk').sum())} passages), so its passages often start or end mid-sentence, "
          f"which lowers their scores."),
    ("p", "No upload date or channel is in the files, so emergence (growth, recency, independent sources) cannot be "
          "computed for this corpus."),
    ("", ""),
    ("h", "Method"),
    ("b", "1. Segmentation of each transcript into passages (Starfarm sentence splitter)."),
    ("b", "2. Translation Vietnamese -> English automatically with a large language model, literal, keeping tense and modality (plans/advice vs "
          "done); speech-recognition errors corrected only when obvious; unintelligible fragments marked [unclear] "
          f"({int(t.en.str.contains('unclear').sum())} passages contain one). Not a human translation."),
    ("b", "3. Learned screen = S2 of code/best_run.py (TF-IDF word 1-2 gram + char 3-5 gram, logistic regression, "
          "C = 1, balanced), trained on the English gold units of VAAS (11,493) + Battambang (996)."),
    ("b", f"   Validation (grouped 5-fold CV by article / interview): AUC {v_pool.auc}, precision at p >= 0.8 = "
          f"{v_pool['precision@0.8']} (recall {v_pool['recall@0.8']}). Transfer to an unseen corpus (train VAAS -> "
          f"test Battambang): AUC {v_tr.auc}, precision at p >= 0.8 = {v_tr['precision@0.8']} but recall only "
          f"{v_tr['recall@0.8']}: on a new genre the screen is precise but conservative. See sheet Validation."),
    ("b", "4. Strict rules = AgriSignal 3.5 (Starfarm 1.9.1) on the English translation with the Battambang lexicon, "
          "AND on the Vietnamese original with the bundled Vietnamese lexicon; a passage counts as rule VERIFY if "
          f"either fires (pilot or stronger). {int(t.rule_verify.sum())} passages are rule VERIFY (sheet Rule_VERIFY)."),
    ("b", f"5. Weak signals: {len(ws_)} SENTENCES (sheet Weak_signal_sentences) and {len(weak)} passages (sheet Weak_signal_passages). Next tier, 0.68 <= p < 0.80 "
          f"(about the top 3% of passages): {len(near)} passages (sheet Near_threshold)."),
    ("b", "6. Every passage of both sheets was read with the Battambang codebook v1 (column codebook_check: 1 = a "
          "focal practice actually used or tried by an identified actor; 0 = advice, plan, routine or problem). "
          "This is an automatic codebook check, not a gold label."),
    ("", ""),
    ("h", "What the extract shows"),
    ("b", f"Weak-signal sentences: {sum(SCHECK[x][0] for x in ws_.sentence_id)} of {len(ws_)} are an adopted practice "
          f"when read alone (the others need the next or previous sentence, or are routine/advice). Other positive "
          f"sentences (p >= 0.5): {len(pos_)} (sheet Positive_sentences, automatic labels, not checked)."),
    ("b", f"Weak signals (p >= 0.80): {n_weak_ok} of {len(weak)} read as real adoption (several borderline). Near "
          f"threshold: {n_near_ok} of {len(near)}. Below 0.80 the screen picks up much more advice and how-to talk "
          "('farmers should spray...'), which is typical of extension programmes."),
    ("b", "Content: mostly farmer testimonials about commercial inputs (Lộc Trời Vian fertiliser, VitaZim, Root Well) "
          "inside programmes co-produced by the supplier, plus crop conversion (coffee -> dragon fruit, many "
          "households), off-season mango (two harvests a year), reduced chemical fertiliser (-30%), organic "
          "fertiliser, trellised watermelon pilot. They are adoption claims, partly promotional: verify before "
          "treating them as innovation."),
    ("b", "Why the rules miss them: the practices (product names, dragon fruit, off-season treatment) are not in the "
          "lexicon, and the testimonies use verbs the cue list does not have. This is the intended role of the "
          "learned screen."),
    ("b", "The same testimony can be re-broadcast in several videos (column duplicate_of)."),
    ("", ""),
    ("h", "Limits"),
    ("b", "Small corpus (24 videos), no dates or channels, machine translation of noisy ASR, learned screen trained on "
          "other genres (news articles, interviews), threshold not tuned on YouTube. The code best_run.py also refers "
          "to a labelled YouTube pool (AgriSignal_YTB_semantic_evaluation_pool.csv, 1,690 units); with it, precision "
          "of this extract could be measured instead of read."),
]
for i, (k, s) in enumerate(lines, 1):
    c = rd.cell(row=i, column=2, value=("•  " + s) if k == "b" else s)
    c.alignment = Alignment(wrap_text=True, vertical="top", indent=2 if k == "b" else 0)
    c.font = Font(name=F, size=14, bold=True) if k == "t" else Font(name=F, size=11, bold=True, color="1F4E46") if k == "h" else BODY

def sent_extract(df, check):
    d = {"rank": range(1, len(df) + 1), "prob": df.prob.values}
    if check:
        d.update({"codebook_check (1 = adopted practice)": [SCHECK[x][0] for x in df.sentence_id],
                  "new_or_changed": [SCHECK[x][1] for x in df.sentence_id],
                  "codebook_note": [SCHECK[x][2] for x in df.sentence_id]})
    d.update({"sentence (English)": df.sentence.values, "previous sentence": df.prev_sentence.fillna("").values,
              "next sentence": df.next_sentence.fillna("").values, "automatic label": df.auto_label.values,
              "passage (Vietnamese transcript)": df.passage_vi.values, "video_url": df.url.values,
              "sentence_id": df.sentence_id.values, "rule stage (sentence)": df.rule_stage.fillna("").values})
    return pd.DataFrame(d)
ws = sheet(wb, "Weak_signal_sentences", sent_extract(ws_, True), [6, 8, 12, 10, 40, 70, 40, 40, 26, 60, 30, 26, 14]); colour(ws, len(ws_))
sheet(wb, "Positive_sentences", sent_extract(pos_, False), [6, 8, 70, 40, 40, 26, 60, 30, 26, 14])
wcols = [6, 9, 12, 10, 40, 70, 40, 40, 60, 30, 22, 22, 14, 14]
ws = sheet(wb, "Weak_signal_passages", extract(weak), wcols); colour(ws, len(weak))
ws = sheet(wb, "Near_threshold", extract(near), wcols); colour(ws, len(near))
rv = t[t.rule_verify == 1].sort_values("learned_prob", ascending=False)
sheet(wb, "Rule_VERIFY", pd.DataFrame({
    "learned_prob": rv.learned_prob, "rule stage (EN)": rv.rule_stage_en.fillna(""), "practice (EN rules)": rv.rule_practice_en.fillna(""),
    "rule stage (VI)": rv.rule_stage_vi.fillna(""), "practice (VI rules)": rv.rule_practice_vi.fillna(""),
    "passage (English)": rv.en, "video_url": rv.url, "unit_id": rv.unit_id}), [9, 14, 22, 14, 22, 80, 30, 22])
sa = sen.sort_values("sentence_id")
sheet(wb, "All_sentences", pd.DataFrame({"sentence_id": sa.sentence_id, "video_url": sa.url, "prob": sa.prob,
      "automatic label": sa.auto_label, "rule stage": sa.rule_stage.fillna(""), "sentence (English)": sa.sentence}),
      [26, 30, 8, 30, 14, 90])
al = t.sort_values(["video_id", "unit_index"])
sheet(wb, "All_passages", pd.DataFrame({
    "unit_id": al.unit_id, "video_url": al.url, "learned_prob": al.learned_prob, "rank": al.rank_all,
    "rule_verify": al.rule_verify, "weak_signal": al.weak_signal, "rule stage (EN)": al.rule_stage_en.fillna(""),
    "rule stage (VI)": al.rule_stage_vi.fillna(""), "passage (English)": al.en, "passage (Vietnamese)": al.vi,
    "duplicate_of": al.duplicate_of}), [22, 30, 9, 7, 9, 9, 14, 14, 70, 60, 22])
vt = val.copy()
sheet(wb, "Validation", vt, [30] + [11] * (len(vt.columns) - 1))
vids = []
for vid, fl in files.items():
    n = int((units_all.video_id == vid).sum())
    vids.append({"video_id": vid, "url": f"https://www.youtube.com/watch?v={vid}", "files": ", ".join(fl),
                 "passages": n, "analysed": "yes (25-word windows, no punctuation)" if vid == "Ag0sYT6Yrqk" else "yes",
                 "weak_signals": int(t.weak_signal[t.video_id == vid].sum()),
                 "rule_verify": int(t.rule_verify[t.video_id == vid].sum())})
sheet(wb, "Videos", pd.DataFrame(vids).sort_values("weak_signals", ascending=False), [16, 42, 50, 10, 22, 12, 12])
wb.save(OUT)
print("weak", len(weak), "ok", n_weak_ok, "| near", len(near), "ok", n_near_ok, "| passages with a duplicate", int((t.duplicate_of != "").sum()))
pd.concat([weak.assign(tier="weak"), near.assign(tier="near")]).to_csv(f"{W}/extract_rows.csv", index=False, encoding="utf-8-sig")
