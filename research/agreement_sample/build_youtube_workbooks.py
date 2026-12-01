"""YouTube agreement sample: same protocol as the Battambang file, for two annotators (no gold exists yet).

    uv run python research/agreement_sample/build_youtube_workbooks.py OUT_DIR/

Sample: 150 passages (first version 100, see below) from the 23 punctuated videos (the 25-word-window video is left out), stratified by the automatic
scores so that the rare positives are represented: all weak signals (p >= 0.80, rules silent), 15 rule-VERIFY passages,
25 passages with 0.50 <= p < 0.80 and 49 with p < 0.50. Re-broadcast duplicates are removed, at most 6 passages per
video, passages of 80-1,200 characters. Set A = Y001-Y050 has the same mix. The annotators do not see the strata.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(sys.argv[1])
sys.path.insert(0, str(ROOT / "research" / "ytb_weak_signals"))
from review_checks import CHECK  # noqa: E402
from english_only import to_english  # noqa: E402

t = pd.read_csv(ROOT / "research/ytb_weak_signals/data/ytb_scored.csv")
t = t[(t.video_id != "Ag0sYT6Yrqk")].reset_index(drop=True)
# re-broadcast duplicates (char TF-IDF cosine >= 0.6 on the Vietnamese text, different videos): keep the first
X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(t.vi)
Sim = (X @ X.T).toarray(); np.fill_diagonal(Sim, 0)
vid = t.video_id.to_numpy(); Sim[vid[:, None] == vid[None, :]] = 0
drop = set()
for i in range(len(t)):
    if i not in drop:
        drop |= {j for j in np.flatnonzero(Sim[i] >= 0.6) if j > i}
t = t.drop(index=sorted(drop)).reset_index(drop=True)
t = t[t.en.str.len().between(80, 1200)].reset_index(drop=True)
t["stratum"] = np.select([t.weak_signal == 1, t.rule_verify == 1, t.learned_prob >= 0.5],
                         ["weak signal (p >= 0.80, rules silent)", "rule VERIFY", "0.50 <= p < 0.80"], "p < 0.50")
rng = np.random.default_rng(20261118)
n_weak = int((t.stratum == "weak signal (p >= 0.80, rules silent)").sum())   # all of them (11 minus duplicates)
plan = {"weak signal (p >= 0.80, rules silent)": n_weak, "rule VERIFY": 15, "0.50 <= p < 0.80": 25,
        "p < 0.50": 100 - n_weak - 15 - 25}
picks, per_video = [], {}
for stratum, n in plan.items():
    pool = t[t.stratum == stratum].sample(frac=1, random_state=int(rng.integers(1e9)))
    got = []
    for _, r in pool.iterrows():
        if per_video.get(r.video_id, 0) >= 6:
            continue
        got.append(r); per_video[r.video_id] = per_video.get(r.video_id, 0) + 1
        if len(got) == n:
            break
    picks.append(pd.DataFrame(got))
s = pd.concat(picks)
# Set A / B with the same mix, then shuffle inside each set
s = s.sample(frac=1, random_state=11).sort_values("stratum", kind="stable")
s["set"] = ["A" if i % 2 == 0 else "B" for i in range(len(s))]
s = pd.concat([s[s.set == "A"].sample(frac=1, random_state=3), s[s.set == "B"].sample(frac=1, random_state=4)])
s = s.reset_index(drop=True)
s["sample_id"] = [f"Y{i + 1:03d}" for i in range(len(s))]
s["set_100"] = s["set"]
# Version of 19 Nov 2026: 50 more passages with p < 0.50 (likely negatives, closer to a realistic balance). The first
# 100 keep their ids (Y001-Y100); the added ones are Y101-Y150 (at most 8 passages per video in total). All 150 are
# shown in a new random order and Set A = one third of every stratum.
rng2 = np.random.default_rng(20261119)
per_video = s.video_id.value_counts().to_dict(); got = []
for _, r in t[(t.stratum == "p < 0.50") & ~t.unit_id.isin(s.unit_id)].sample(
        frac=1, random_state=int(rng2.integers(1e9))).iterrows():
    if per_video.get(r.video_id, 0) >= 8:
        continue
    got.append(r); per_video[r.video_id] = per_video.get(r.video_id, 0) + 1
    if len(got) == 50:
        break
add = pd.DataFrame(got).assign(sample_id=[f"Y{i}" for i in range(101, 151)], set_100="added")
s = pd.concat([s, add], ignore_index=True)
s = s.sample(frac=1, random_state=int(rng2.integers(1e9))).sort_values("stratum", kind="stable").reset_index(drop=True)
s["set"] = ["A" if i % 3 == 0 else "B" for i in range(len(s))]
s = pd.concat([s[s.set == "A"].sample(frac=1, random_state=int(rng2.integers(1e9))),
               s[s.set == "B"].sample(frac=1, random_state=int(rng2.integers(1e9)))]).reset_index(drop=True)
N = len(s); LAST = N + 1; NA = int((s.set == "A").sum())
s["auto_screen"] = (s.learned_prob >= 0.5).astype(int)          # learned screen decision threshold
s["auto_rules"] = s.rule_verify.astype(int)                     # strict AgriSignal rules (VERIFY)
s["auto_weak"] = s.weak_signal.astype(int)

F = "Arial"; H = Font(name=F, bold=True, color="FFFFFF"); HFILL = PatternFill("solid", fgColor="1F4E46")
INPUT = PatternFill("solid", fgColor="FFF2B3"); EXFILL = PatternFill("solid", fgColor="EDEDED")
WRAP = Alignment(wrap_text=True, vertical="top"); THIN = Border(bottom=Side(style="thin", color="D0D0D0"))
BODY = Font(name=F, size=10); BOLD = Font(name=F, size=10, bold=True); TITLE = Font(name=F, size=14, bold=True)

CODEBOOK = [
    ("title", "Codebook: gold_verify for YouTube passages (v1, 18 Nov 2026) - same protocol as the Battambang file"),
    ("", ""),
    ("h", "Question to answer for each passage"),
    ("p", "Does this passage report that a FOCAL agricultural practice was ACTUALLY used or tried by farmers, a "
          "household, a cooperative or another identified local actor?"),
    ("p", "A passage is about 3 consecutive sentences from a Vietnamese agricultural TV programme on YouTube (mostly "
          "'Farmers to the Field', co-produced by Loc Troi Group), translated automatically into English. The "
          "transcripts come from speech recognition: [unclear] marks inaudible parts. "
          "Read [before] and [after] only to understand who or what is meant. Judge the PASSAGE itself."),
    ("", ""),
    ("h", "Label 1 (positive): all three conditions hold"),
    ("p", "A. A focal practice is named in the passage: an identifiable technology, variety, input or product regime, "
          "land or water infrastructure, or farming system that a farmer could adopt or not. Examples:"),
    ("b", "an improved or new variety; a crop conversion (e.g., coffee to dragon fruit); off-season production"),
    ("b", "a named input or product used in a defined way (e.g., an organic or biological fertiliser, a bio-product "
          "applied 3 times per crop); integrated pest management; a change in fertiliser use (less chemical, more organic)"),
    ("b", "new equipment or infrastructure: drones, irrigation systems, greenhouses, trellises, drip irrigation"),
    ("b", "an organisational arrangement put in place: a cooperative's purchase contracts, a demonstration model "
          "run by a cooperative, company or extension centre"),
    ("p", "B. Realised: done in the past or present (used, applied, planted, converted, installed, tried, tested). "
          "Tried and then stopped or failed still counts."),
    ("p", "C. Actor: farmers or households interviewed or named, local farmers in general ('many households in "
          "the area have converted...'), a named cooperative, or a named demonstration plot."),
    ("", ""),
    ("h", "Label 0 (negative): any of these, when no focal practice from A is realised in the passage"),
    ("b", "1. Advice and instructions: what farmers 'should', 'need to', 'can' do; dosages and timing given by an "
          "engineer or presenter; how-to explanations."),
    ("b", "2. Product presentation or advertising with no farmer reporting its use."),
    ("b", "3. Future or irrealis: plans, wishes, expectations, conditionals."),
    ("b", "4. Routine operations only: usual fertilising, spraying, watering, harvesting, with no named practice "
          "from A."),
    ("b", "5. Description only: weather, pests or diseases, crop stage, prices, markets, area grown with no technique."),
    ("b", "6. Programme talk: greetings, introductions, sponsors, questions without an answer about use."),
    ("b", "7. Negated: 'did not use', 'has not applied'."),
    ("", ""),
    ("h", "Tie-breakers"),
    ("b", "A farmer's testimony about using a product or technique is 1 (condition B and C), even inside a sponsored "
          "programme; the presenter's or engineer's recommendation of the same product is 0."),
    ("b", "If the practice appears only in [before] or [after], label 0."),
    ("b", "If the passage is unclear, choose the more likely label and put 1 in 'unsure'."),
    ("b", "Do not judge whether the practice is new, successful or good: use the optional column new_or_changed."),
    ("b", "Label alone, without discussing passages with the other annotator, until both have finished."),
    ("", ""),
    ("h", "Optional column new_or_changed"),
    ("p", "1 if the passage explicitly signals novelty or change: started, switched, converted, first time, "
          "before/now, previously. Otherwise 0."),
]


def write_codebook(ws):
    ws.column_dimensions["A"].width = 3; ws.column_dimensions["B"].width = 120
    for r, (kind, text) in enumerate(CODEBOOK, start=1):
        c = ws.cell(row=r, column=2, value=("•  " + text) if kind == "b" else text)
        c.alignment = Alignment(wrap_text=True, vertical="top", indent=2 if kind == "b" else 0)
        c.font = TITLE if kind == "title" else Font(name=F, size=11, bold=True, color="1F4E46") if kind == "h" else BODY


def header(ws, cols, widths):
    for j, (name, w) in enumerate(zip(cols, widths), start=1):
        c = ws.cell(row=1, column=j, value=name)
        c.font, c.fill, c.alignment = H, HFILL, Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A2"; ws.row_dimensions[1].height = 30


def dv01(ws, rng):
    dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True, showErrorMessage=True,
                        errorTitle="0 or 1", error="Enter 0 or 1.")
    ws.add_data_validation(dv); dv.add(rng)


def clean(x):
    return "" if pd.isna(x) else str(x)


# ------------------------------------------------------------------ blind file (for each annotator)
wb = Workbook(); ws = wb.active; ws.title = "Codebook"; write_codebook(ws)
an = wb.create_sheet("Annotate")
cols = ["sample_id", "set", "context before (EN)", "PASSAGE (EN, label this)", "context after (EN)",
        "video_url", "gold_verify (0/1)", "unsure (0/1)",
        "new_or_changed (0/1, optional)", "comment"]
header(an, cols, [10, 6, 34, 75, 34, 26, 12, 10, 14, 28])
ex = t[(~t.unit_id.isin(s.unit_id)) & t.en.str.contains("VitaZim")].iloc[0]
row = ["EX", "example", to_english(ex.context_before_en)[:300], to_english(ex.en), to_english(ex.context_after_en)[:300],
       ex.url, 1, 0, 0,
       "Example only (not scored): a farmer reports using a named bio-product = 1."]
for j, v in enumerate(row, start=1):
    c = an.cell(row=2, column=j, value=v)
    c.font, c.alignment, c.fill = Font(name=F, size=10, italic=True, color="666666"), WRAP, EXFILL
for i, r in enumerate(s.itertuples(), start=3):
    vals = [r.sample_id, r.set, to_english(r.context_before_en)[:300], to_english(r.en),
            to_english(r.context_after_en)[:300], r.url, None, None, None, None]
    for j, v in enumerate(vals, start=1):
        c = an.cell(row=i, column=j, value=v); c.font, c.alignment, c.border = BODY, WRAP, THIN
        if j >= 7:
            c.fill = INPUT
    an.row_dimensions[i].height = max(60, min(300, 15 * (len(r.en) // 85 + 2)))
last = 2 + len(s)
dv01(an, f"G3:I{last}")
lg = an.cell(row=last + 2, column=4, value=f"Fill in only the yellow cells. Set A = the first {NA} rows (enough for "
                                           f"a first kappa); Set B = the other {N - NA} rows. The ids are not in order "
                                           "on purpose. Row EX is an example and is not scored.")
lg.font, lg.alignment = BOLD, WRAP
an.auto_filter.ref = f"A1:J{last}"
wb.save(OUT / "YouTube_agreement_sample_blind.xlsx")

# ------------------------------------------------------------------ coordinator file
wb = Workbook(); rd = wb.active; rd.title = "README"
rd.column_dimensions["A"].width = 3; rd.column_dimensions["B"].width = 120
readme = [
    ("title", "YouTube agreement sample: key and kappa calculator"),
    ("", ""),
    ("h", "Files"),
    ("b", "YouTube_agreement_sample_blind.xlsx: send it to EACH annotator (e.g., Thanh and Raphaëlle). Codebook + "
          f"{N} passages, no labels and no scores."),
    ("b", "This workbook (coordinator only): the sample key with the automatic scores and the kappa sheet."),
    ("", ""),
    ("h", "Corpus and sample"),
    ("p", "24 YouTube videos (Vietnamese agricultural programmes), 1,238 passages translated automatically to English. "
          "The sample uses the 23 videos with punctuated transcripts (the forum video cut every 25 words is left "
          "out), removes re-broadcast duplicates, keeps passages of 80-1,200 characters and at most 6 per video."),
    ("p", f"There is no gold label for YouTube yet, and positives are rare (about 8% in an earlier YouTube benchmark), "
          f"so the {N} passages are stratified by the automatic scores: all {n_weak} weak signals (learned screen p >= 0.80, "
          f"rules silent; one re-broadcast duplicate removed), 15 rule-VERIFY passages, 25 with 0.50 <= p < 0.80 and "
          f"{N - n_weak - 40} with p < 0.50 (mostly negatives). Set A (the first {NA} rows) "
          "has the same mix. The annotators do not see the strata. Seeds 20261118 and 20261119."),
    ("p", "Version of 19 Nov 2026: the first version had 100 passages (Y001-Y100); they keep their ids, and 50 "
          "passages with p < 0.50 were added (Y101-Y150) so that negatives are the majority. All passages are shown in "
          "a new random order (column set_100 gives the set of the first version)."),
    ("p", "Because of the stratification, the sample over-represents likely positives: use it for agreement (kappa) "
          "and for the precision of the weak signals, not to estimate the share of positives in the whole corpus."),
    ("", ""),
    ("h", "How to use"),
    ("b", "1. Each annotator labels the blind file alone with the codebook."),
    ("b", "2. Paste the 'gold_verify' column of annotator 1's file into column F of Sample_key and annotator 2's into "
          f"column G (same order, {N} rows)."),
    ("b", "3. The Kappa sheet computes Cohen's kappa between the two annotators, and between each annotator and the "
          f"automatic decisions (learned screen p >= 0.5, strict rules), for Set A and for all {N} passages. Labels "
          "typed as numbers or as text both count."),
    ("b", f"4. Precision of the weak signals = share of the {n_weak} weak-signal passages that the annotators label 1 "
          "(filter Sample_key on stratum)."),
]
for i, (kind, text) in enumerate(readme, start=1):
    c = rd.cell(row=i, column=2, value=("•  " + text) if kind == "b" else text)
    c.alignment = Alignment(wrap_text=True, vertical="top", indent=2 if kind == "b" else 0)
    c.font = TITLE if kind == "title" else Font(name=F, size=11, bold=True, color="1F4E46") if kind == "h" else BODY
cb = wb.create_sheet("Codebook"); write_codebook(cb)
sk = wb.create_sheet("Sample_key")
kc = ["sample_id", "set", "stratum", "unit_id", "video_url", "annotator_1", "annotator_2 (Raphaëlle)", "auto_screen",
      "auto_rules", "auto_weak", "screen_prob", "codebook_check (automatic)", "codebook_note (automatic)", "PASSAGE (EN)", "set_100 (first version)"]
header(sk, kc, [10, 6, 26, 24, 26, 12, 14, 10, 10, 10, 10, 14, 40, 80, 12])
for i, r in enumerate(s.itertuples(), start=2):
    chk = CHECK.get(r.unit_id)
    vals = [r.sample_id, r.set, r.stratum, r.unit_id, r.url, None, None, int(r.auto_screen), int(r.auto_rules),
            int(r.auto_weak), float(r.learned_prob), chk[0] if chk else None, to_english(chk[2]) if chk else None, to_english(r.en),
            r.set_100]
    for j, v in enumerate(vals, start=1):
        c = sk.cell(row=i, column=j, value=v); c.font, c.alignment, c.border = BODY, WRAP, THIN
        if j in (6, 7):
            c.fill = INPUT
    sk.row_dimensions[i].height = 60
dv01(sk, f"F2:G{LAST}"); sk.auto_filter.ref = f"A1:O{LAST}"
kp = wb.create_sheet("Kappa")
kh = ["Pair", "Subset", "both 1", "rater1=1, rater2=0", "rater1=0, rater2=1", "both 0", "N (both labelled)",
      "Observed agreement", "Expected agreement", "Cohen's kappa", "Interpretation"]
header(kp, kh, [36, 12, 9, 12, 12, 9, 11, 12, 12, 12, 30])
col = {"annotator_1": "F", "annotator_2": "G", "auto_screen": "H", "auto_rules": "I"}
pairs = [("annotator_1", "annotator_2"), ("annotator_1", "auto_screen"), ("annotator_2", "auto_screen"),
         ("annotator_1", "auto_rules"), ("annotator_2", "auto_rules")]
r = 2
for a, b in pairs:
    for subset in (f"Set A (first {NA} rows)", f"All {N}"):
        A = f"Sample_key!${col[a]}$2:${col[a]}${LAST}"; B = f"Sample_key!${col[b]}$2:${col[b]}${LAST}"
        cond = f'*(Sample_key!$B$2:$B${LAST}="A")' if subset.startswith("Set A") else ""
        kp.cell(row=r, column=1, value=f"{a} vs {b}"); kp.cell(row=r, column=2, value=subset)
        for j, (x, z) in enumerate((("1", "1"), ("1", "0"), ("0", "1"), ("0", "0")), start=3):
            kp.cell(row=r, column=j, value=f'=SUMPRODUCT((({A}&"")="{x}")*(({B}&"")="{z}"){cond})')
        kp.cell(row=r, column=7, value=f"=SUM(C{r}:F{r})")
        kp.cell(row=r, column=8, value=f'=IF(G{r}=0,"",(C{r}+F{r})/G{r})')
        kp.cell(row=r, column=9, value=f'=IF(G{r}=0,"",((C{r}+D{r})*(C{r}+E{r})+(F{r}+E{r})*(F{r}+D{r}))/G{r}^2)')
        kp.cell(row=r, column=10, value=f'=IF(G{r}=0,"",IF(I{r}=1,"",(H{r}-I{r})/(1-I{r})))')
        kp.cell(row=r, column=11, value=(f'=IF(G{r}=0,"no labels yet: paste them in Sample_key F/G",'
                                         f'IF(J{r}<=0.2,"slight",IF(J{r}<=0.4,"fair",IF(J{r}<=0.6,"moderate",'
                                         f'IF(J{r}<=0.8,"substantial","almost perfect")))))'))
        for j in range(1, 12):
            kp.cell(row=r, column=j).font = BODY; kp.cell(row=r, column=j).border = THIN
        kp.cell(row=r, column=8).number_format = "0.0%"; kp.cell(row=r, column=9).number_format = "0.0%"
        kp.cell(row=r, column=10).number_format = "0.00"
        r += 1
wb.save(OUT / "YouTube_agreement_sample_coordinator.xlsx")
print(len(s), s.stratum.value_counts().to_dict(), "| set A", s[s.set == "A"].stratum.value_counts().to_dict(),
      "| videos", s.video_id.nunique(), "| max/video", s.video_id.value_counts().max())
