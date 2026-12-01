"""VAAS agreement sample: same protocol as the Battambang files.

    uv run python research/agreement_sample/draw_vaas_sample.py
    uv run python research/agreement_sample/extend_samples.py
    uv run python research/agreement_sample/build_vaas_workbooks.py OUT_DIR/

Writes VAAS_agreement_sample_blind.xlsx (codebook + 150 units, no labels, for the second annotator),
VAAS_gold11493_and_kappa_coordinator.xlsx (all units, sample key, kappa sheet) and Codebook_gold_verify_VAAS.md.
"""
import sys
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
from vaas_auto_labels import codebook_labels  # noqa: E402

L = codebook_labels()
s = pd.read_csv(HERE / "data/vaas_sample150.csv", keep_default_na=False)
N = len(s); LAST = N + 1; NA = int((s.set == "A").sum()); PA = int(((s.set == "A") & (s.gold == 1)).sum())
D = ROOT / "research/data/VAAS"
u = pd.read_csv(D / "AgriSignal_VAAS_unit_annotations.csv")
g = pd.read_csv(D / "STARFARM_gold_verify_VAAS_11493.csv")
p = pd.read_csv(D / "AgriSignal_VAAS_semantic_evaluation_pool.csv")

F = "Arial"; H = Font(name=F, bold=True, color="FFFFFF"); HFILL = PatternFill("solid", fgColor="1F4E46")
INPUT = PatternFill("solid", fgColor="FFF2B3"); EXFILL = PatternFill("solid", fgColor="EDEDED")
WRAP = Alignment(wrap_text=True, vertical="top"); THIN = Border(bottom=Side(style="thin", color="D0D0D0"))
BODY = Font(name=F, size=10); BOLD = Font(name=F, size=10, bold=True); TITLE = Font(name=F, size=14, bold=True)
CATS = {"P": "practice, technology or model reported as applied", "PL": "plan, target, recommendation or intention",
        "GN": "general, policy or promotional statement", "NP": "no agricultural practice",
        "ST": "statistics or market information only", "RT": "routine farming activity without a named innovation",
        "NG": "practice negated, failed or not applied"}

CODEBOOK = [
    ("title", "Codebook: gold_verify for the VAAS news units (v1, 18 Nov 2026) - same protocol as the Battambang file"),
    ("", ""),
    ("h", "Question to answer for each unit"),
    ("p", "Does this passage report that an agricultural PRACTICE, TECHNOLOGY or MODEL was ACTUALLY applied, adopted, "
          "piloted or scaled by an identified actor?"),
    ("p", "A unit is 1-5 consecutive sentences from an article of the Vietnam Academy of Agricultural Sciences website "
          "(English version), shown with the article title and the text before and after it. Judge the UNIT itself."),
    ("", ""),
    ("h", "Label 1 (positive): all three conditions hold"),
    ("p", "A. A practice, technology or model is named: e.g., a variety, a technique (IPM, grafting, tissue culture, "
          "hydroponics), a standard (VietGAP, GlobalGAP, organic), growing-area codes and traceability (QR codes), "
          "equipment (drones, transplanting machines, greenhouses, sprinklers, solar pumps), biogas or composting, a "
          "production, linkage or value-chain model."),
    ("p", "B. Realised: it was applied, implemented, piloted, tested, expanded or is in use (past or present), "
          "including the results of a model that was applied. Research institutes selecting, creating or testing "
          "varieties count."),
    ("p", "C. Actor: farmers, households, cooperatives, farms, businesses, research or extension centres, communes, "
          "provinces or countries applying it."),
    ("", ""),
    ("h", "Label 0 (negative): any of these, when no practice is realised in the unit (category codes of the gold file)"),
    ("b", "PL - plans, targets, recommendations or intentions: 'will', 'aims to', 'strives', 'should', 'is expected to'."),
    ("b", "GN - general, policy or promotional statements: importance, calls, opinions, quotes on the role of something."),
    ("b", "NP - no agricultural practice: administration, events, meetings, biographies, references, other economy."),
    ("b", "ST - statistics or market information only: areas, outputs, prices, exports, numbers of certificates, even "
          "when they count areas under a standard."),
    ("b", "RT - routine farming or narration without a named practice: planting, caring, harvesting, selling."),
    ("b", "NG - practice negated, failed or abandoned."),
    ("", ""),
    ("h", "Tie-breakers"),
    ("b", "Use the context to resolve 'it', 'this model', 'the method': if the unit says that the actor uses or applies "
          "it, label 1."),
    ("b", "A photo caption that states a practice in place ('Using drones in tissue-culture banana gardens in ...') is "
          "1; a caption that only shows people, places or products is 0."),
    ("b", "If the practice is applied only in the context and the unit says nothing about its use, label 0."),
    ("b", "If you hesitate, choose the more likely label and put 1 in 'unsure'. Do not leave the label empty."),
    ("b", "Do not judge whether the practice is new, successful or good: use the optional column new_or_changed."),
    ("b", "Label alone, without discussing units with the other annotator, until both have finished."),
    ("", ""),
    ("h", "Optional column new_or_changed"),
    ("p", "1 if the unit explicitly signals novelty or change: started, switched, converted, first, before/now, "
          "since. Otherwise 0."),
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


def clean(x, n=None):
    v = "" if pd.isna(x) else str(x)
    return v[:n] if n else v


def text_block(ws, rows, start=1):
    for i, (kind, text) in enumerate(rows, start=start):
        c = ws.cell(row=i, column=2, value=("•  " + text) if kind == "b" else text)
        c.alignment = Alignment(wrap_text=True, vertical="top", indent=2 if kind == "b" else 0)
        c.font = TITLE if kind == "title" else Font(name=F, size=11, bold=True, color="1F4E46") if kind == "h" else BODY


# ------------------------------------------------------------------ blind file
wb = Workbook(); ws = wb.active; ws.title = "Codebook"; write_codebook(ws)
an = wb.create_sheet("Annotate")
cols = ["sample_id", "set", "article title", "context before", "UNIT (label this)", "context after",
        "gold_verify (0/1)", "unsure (0/1)", "new_or_changed (0/1, optional)", "comment"]
header(an, cols, [10, 6, 30, 34, 75, 34, 12, 10, 14, 28])
used = set(s.article_id)
ex = p.assign(gold=g.gold_verify)[lambda d: (d.gold == 1) & ~d.article_id.isin(used) &
                                  d.Content.str.contains("VietGAP") & (d.Content.str.len() < 300)].iloc[0]
row = ["EX", "example", ex.title_en, clean(ex.preceding_context, 300), ex.Content, clean(ex.following_context, 300),
       1, 0, 0, "Example only (not scored): a standard applied by an identified actor = 1."]
for j, v in enumerate(row, start=1):
    c = an.cell(row=2, column=j, value=v)
    c.font, c.alignment, c.fill = Font(name=F, size=10, italic=True, color="666666"), WRAP, EXFILL
for i, r in enumerate(s.itertuples(), start=3):
    vals = [r.sample_id, r.set, r.title_en, clean(r.preceding_context, 300), r.Content, clean(r.following_context, 300),
            None, None, None, None]
    for j, v in enumerate(vals, start=1):
        c = an.cell(row=i, column=j, value=v); c.font, c.alignment, c.border = BODY, WRAP, THIN
        if j >= 7:
            c.fill = INPUT
    an.row_dimensions[i].height = max(45, min(260, 15 * (len(r.Content) // 85 + 2)))
last = 2 + len(s)
dv01(an, f"G3:I{last}")
lg = an.cell(row=last + 2, column=5, value=f"Fill in only the yellow cells. Set A = the first {NA} rows (do these "
                                           f"first; enough for a first kappa). Set B = the other {N - NA} rows. The ids "
                                           "are not in order on purpose. Row EX is an example.")
lg.font, lg.alignment = BOLD, WRAP
an.auto_filter.ref = f"A1:J{last}"
wb.save(OUT / "VAAS_agreement_sample_blind.xlsx")

# ------------------------------------------------------------------ coordinator
wb = Workbook(); rd = wb.active; rd.title = "README"
rd.column_dimensions["A"].width = 3; rd.column_dimensions["B"].width = 120
from sklearn.metrics import cohen_kappa_score  # noqa: E402
o = s[s.sample_id.isin(L)].copy()                     # the first 100 units have automatic labels
o["auto_blind"] = o.sample_id.map(lambda x: L[x]["label"])
o["auto_codebook"] = o.sample_id.map(lambda x: L[x]["label_codebook"])
kb, kc = cohen_kappa_score(o.gold, o.auto_blind), cohen_kappa_score(o.gold, o.auto_codebook)
ab, ac = (o.gold == o.auto_blind).mean(), (o.gold == o.auto_codebook).mean()
cat_counts = u.label_category.value_counts()
text_block(rd, [
    ("title", "VAAS gold_verify: full labelled set, agreement sample and kappa calculator"),
    ("", ""),
    ("h", "Files"),
    ("b", "This workbook (coordinator, NOT for the second annotator): all 11,493 labelled units, the sample key and "
          "the kappa calculator."),
    ("b", f"VAAS_agreement_sample_blind.xlsx: send this one to the second annotator. Same codebook, {N} units, no labels."),
    ("", ""),
    ("h", "The labelled set (sheet All_11493)"),
    ("p", f"11,493 units (1-5 sentences) from {p.article_id.nunique()} VAAS articles: gold_verify = 1 for "
          f"{int(g.gold_verify.sum())} units and 0 for {int((g.gold_verify == 0).sum())} "
          f"(files AgriSignal_VAAS_semantic_evaluation_pool.csv and STARFARM_gold_verify_VAAS_11493.csv; text hashes "
          f"match row by row). Each unit has a label category: "
          + ", ".join(f"{k} = {CATS[k]} ({int(cat_counts.get(k, 0))})" for k in CATS) + "."),
    ("p", "Practice, adoption-cue and result spans are in AgriSignal_VAAS_unit_annotations.csv. Confidence: high "
          f"{int((u.label_confidence == 'h').sum())}, medium {int((u.label_confidence == 'm').sum())}, low "
          f"{int((u.label_confidence == 'l').sum())}."),
    ("", ""),
    ("h", "The agreement sample (sheet Sample_key)"),
    ("b", f"{N} units = 50 labelled 1 + 100 labelled 0 in the file, from units of at least 80 characters: more "
          "negatives than positives, closer to a realistic class balance (version of 19 Nov 2026)."),
    ("b", "The first version had 100 units (50 + 50, V001-V100); they keep their ids and 50 negatives were added "
          "(V101-V150) with the same rules. All units are shown in a new random order (column set_100 gives the set "
          "of the first version)."),
    ("b", "Negatives stratified by label category (proportional, at least one per category with 5+ units); at most "
          f"one unit per article within each label ({s.article_id.nunique()} articles). Seeds 20261118 and 20261120."),
    ("b", f"Nested: Set A = the first {NA} rows ({PA} labelled 1 + {NA - PA} labelled 0, one third of every stratum) "
          f"for a first check; Set B = the other {N - NA}."),
    ("", ""),
    ("h", "Automatic annotator labels (columns auto_blind and auto_codebook)"),
    ("p", f"auto_blind: an automatic annotator (large language model) labelled the 100 units from their text, title and "
          f"context, without seeing the file's labels (first 100 units): {ab:.0%} agreement with the file, kappa {kb:.2f}."),
    ("p", f"auto_codebook: after the tie-breakers of the codebook were written to follow the file's conventions "
          f"(pronouns resolved from the context, captions stating a practice, variety research, statistics-only = 0), "
          f"they were re-applied: {ac:.0%} agreement, kappa {kc:.2f}. Not independent of the file."),
    ("p", "The 50 added units have no automatic labels: the automatic annotator knew that they were drawn from the "
          "file's negatives, so its labels would not be blind. Automatic-annotator kappas use the first 100 units."),
    ("p", "The test that matters is the second annotator labelling blind with the codebook."),
    ("", ""),
    ("h", "How to compute kappa"),
    ("b", "1. Send VAAS_agreement_sample_blind.xlsx to the second annotator."),
    ("b", f"2. Paste the 'gold_verify' column of the returned file ({N} rows, same order) into the yellow column H of "
          "Sample_key."),
    ("b", "3. The Kappa sheet updates by itself (labels typed as numbers or as text both count)."),
])
cb = wb.create_sheet("Codebook"); write_codebook(cb)
sk = wb.create_sheet("Sample_key")
kcols = ["sample_id", "set", "unit_id", "article_id", "file_label", "auto_blind", "auto_codebook",
         "annotator_2 (Raphaëlle)", "file_category", "file_confidence", "auto_unsure", "auto_reason",
         "practice_span (file)", "UNIT text", "set_100 (first version)"]
header(sk, kcols, [10, 6, 22, 10, 10, 11, 12, 14, 12, 11, 10, 40, 30, 80, 12])
for i, r in enumerate(s.itertuples(), start=2):
    lab = L.get(r.sample_id, {"label": None, "label_codebook": None, "unsure": None,
                                "reason": "added negative (no automatic label)"})
    vals = [r.sample_id, r.set, r.unit_id, int(r.article_id), int(r.gold), lab["label"], lab["label_codebook"], None,
            r.category, r.confidence, lab["unsure"], lab["reason"], clean(r.practice_span), r.Content,
            r.set_100 or "added"]
    for j, v in enumerate(vals, start=1):
        c = sk.cell(row=i, column=j, value=v); c.font, c.alignment, c.border = BODY, WRAP, THIN
        if j == 8:
            c.fill = INPUT
    sk.row_dimensions[i].height = 60
dv01(sk, f"H2:H{LAST}"); sk.auto_filter.ref = f"A1:O{LAST}"
kp = wb.create_sheet("Kappa")
kh = ["Pair", "Subset", "both 1", "rater1=1, rater2=0", "rater1=0, rater2=1", "both 0", "N (both labelled)",
      "Observed agreement", "Expected agreement", "Cohen's kappa", "Interpretation"]
header(kp, kh, [34, 12, 9, 12, 12, 9, 11, 12, 12, 12, 30])
col = {"file_label": "E", "auto_blind": "F", "auto_codebook": "G", "annotator_2": "H"}
pairs = [("annotator_2", "file_label"), ("annotator_2", "auto_codebook"), ("annotator_2", "auto_blind"),
         ("file_label", "auto_codebook"), ("file_label", "auto_blind")]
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
        kp.cell(row=r, column=11, value=(f'=IF(G{r}=0,"no labels yet: paste them in Sample_key column H",'
                                         f'IF(J{r}<=0.2,"slight",IF(J{r}<=0.4,"fair",IF(J{r}<=0.6,"moderate",'
                                         f'IF(J{r}<=0.8,"substantial","almost perfect")))))'))
        for j in range(1, 12):
            kp.cell(row=r, column=j).font = BODY; kp.cell(row=r, column=j).border = THIN
        kp.cell(row=r, column=8).number_format = "0.0%"; kp.cell(row=r, column=9).number_format = "0.0%"
        kp.cell(row=r, column=10).number_format = "0.00"
        r += 1
al = wb.create_sheet("All_11493")
acols = ["unit_id", "article_id", "article title", "gold_verify (file)", "label_category", "confidence",
         "practice_span", "adoption_cue_span", "in_sample", "sample_id", "UNIT text"]
header(al, acols, [22, 10, 30, 10, 10, 10, 30, 22, 9, 9, 80])
sid = dict(zip(s.unit_id, s.sample_id))
for i, x in enumerate(u.itertuples(), start=2):
    vals = [x.unit_id, int(x.article_id), x.title_en, int(x.gold_verify), x.label_category, x.label_confidence,
            clean(x.practice_span), clean(x.adoption_cue_span), int(x.unit_id in sid), sid.get(x.unit_id, ""), x.text]
    for j, v in enumerate(vals, start=1):
        al.cell(row=i, column=j, value=v).font = BODY
al.auto_filter.ref = f"A1:K{len(u) + 1}"
wb.save(OUT / "VAAS_gold11493_and_kappa_coordinator.xlsx")

md = [f"# {x}" if k == "title" else f"\n## {x}\n" if k == "h" else f"- {x}" if k == "b" else x for k, x in CODEBOOK]
(OUT / "Codebook_gold_verify_VAAS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("ok", len(s), f"blind {ab:.2f}/{kb:.2f} codebook {ac:.2f}/{kc:.2f}")
