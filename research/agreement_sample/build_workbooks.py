"""Usage: uv run python research/agreement_sample/build_workbooks.py OUT_DIR/

Build the blind annotation workbook (for the second annotator) and the coordinator workbook."""
import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HERE = str(__import__("pathlib").Path(__file__).resolve().parent) + "/"
OUT = sys.argv[1]
sys.path.insert(0, HERE)
from auto_labels import codebook_labels  # noqa: E402

L = codebook_labels()
s = pd.read_csv(HERE + "data/sample150.csv", keep_default_na=False)
N = len(s); LAST = N + 1
from sklearn.metrics import cohen_kappa_score  # noqa: E402
_o = s[s.sample_id.map(lambda x: x in L)].copy()           # the first 100 units have automatic labels
_o["ab"] = _o.sample_id.map(lambda x: L[x]["label"]); _o["ac"] = _o.sample_id.map(lambda x: L[x]["label_codebook"])
_a = _o[_o.set == "A"]
STATS = dict(ab=(_o.gold == _o.ab).mean(), kb=cohen_kappa_score(_o.gold, _o.ab),
             abA=(_a.gold == _a.ab).mean(), kbA=cohen_kappa_score(_a.gold, _a.ab), nA=len(_a),
             ac=(_o.gold == _o.ac).mean(), kc=cohen_kappa_score(_o.gold, _o.ac))
NA = int((s.set == "A").sum()); PA = int(((s.set == "A") & (s.gold == 1)).sum())
allu = pd.read_csv(HERE + "data/all_units.csv")

F = "Arial"
H = Font(name=F, bold=True, color="FFFFFF")
HFILL = PatternFill("solid", fgColor="1F4E46")
INPUT = PatternFill("solid", fgColor="FFF2B3")
EXFILL = PatternFill("solid", fgColor="EDEDED")
WRAP = Alignment(wrap_text=True, vertical="top")
THIN = Border(bottom=Side(style="thin", color="D0D0D0"))
BODY = Font(name=F, size=10)
BOLD = Font(name=F, size=10, bold=True)
TITLE = Font(name=F, size=14, bold=True)


def clean(x):
    return "" if pd.isna(x) else str(x)


CODEBOOK = [
    ("title", "Codebook: gold_verify for the Battambang interview units (v1, 13 Nov 2026)"),
    ("", ""),
    ("h", "Question to answer for each unit"),
    ("p", "Does this passage report that a FOCAL agricultural practice was ACTUALLY used or tried by the farmer, "
          "their household, or identified local farmers?"),
    ("p", "A unit is 1-5 consecutive sentences from one interview (English translation, Battambang, Cambodia, 2024). "
          "Read [before] and [after] only to understand who or what is meant. Judge the UNIT itself."),
    ("", ""),
    ("h", "Label 1 (positive): all three conditions hold"),
    ("p", "A. A focal practice is named in the unit: an identifiable technology, variety, input regime, land or water "
          "infrastructure, or farming system that a farmer could adopt or not. Examples:"),
    ("b", "improved or introduced rice varieties (Sra Ngae, OM / OM 54, Sen Kro' Ob, ...)"),
    ("b", "multiple rice cropping: a 2nd or 3rd rice cycle, 'grew paddy rice 2 / 3 times'"),
    ("b", "cover crops / green manure (sunn hemp, mung bean after rice), Golden Soil (Die Meas) programme practices"),
    ("b", "drone spraying, owned or hired; other machinery introduced for a task"),
    ("b", "land levelling, topsoil removal to level a plot"),
    ("b", "NEW water infrastructure: concrete or PVC pipes laid, pond dug, well drilled, drip irrigation"),
    ("b", "a new crop, livestock enterprise or breed; switching from one crop to another"),
    ("b", "a stated change in input use (more or less fertiliser than before, organic fertiliser, manure)"),
    ("p", "B. Realised: done in the past or present (planted, grew, used, hired, bought, installed, switched, tested, "
          "tried). Tried and then stopped or failed still counts: 'grew a cover crop in 2020, then stopped' = 1."),
    ("p", "C. Actor: the interviewee, their household, or identified local farmers ('villagers started using OM')."),
    ("", ""),
    ("h", "Label 0 (negative): any of these, when no focal practice from A is realised in the unit"),
    ("b", "1. Future or irrealis: wishes, hopes, plans, expectations, advice, conditionals ('wants to', 'will', "
          "'in 20 years', 'if she has money')."),
    ("b", "2. Routine operations only: pumping, transferring or releasing water with the usual equipment, opening "
          "existing pipes or gates, broadcasting, harvesting, re-planting, hiring labour."),
    ("b", "3. Status only: land size, ownership, rental, soil, topography, or a crop named with no variety or "
          "technique ('he grows 10 ha of paddy rice')."),
    ("b", "4. Organisational activity with no field practice: FWUC roles, meetings, fee collection, announced schedules."),
    ("b", "5. Feelings, family, security, prices, markets, debts; problems with no practice in response; photo "
          "captions with no action."),
    ("b", "6. Negated: 'has not yet pumped', 'did not use'."),
    ("", ""),
    ("h", "Tie-breakers"),
    ("b", "If the focal practice appears only in [before] or [after], label 0."),
    ("b", "Do not judge whether the practice is new, successful or good. That is the optional column new_or_changed."),
    ("b", "If you hesitate, choose the more likely label and put 1 in 'unsure'. Do not leave the label empty."),
    ("b", "Label alone, without discussing units with the other annotator, until both have finished."),
    ("", ""),
    ("h", "Optional column new_or_changed"),
    ("p", "1 if the unit explicitly signals novelty or change: started, switched, changed, first time, before/now, "
          "since the canal was rehabilitated, joined a programme. Otherwise 0. This is NOT part of gold_verify; it "
          "helps separate 'adoption of a practice' from 'innovation'."),
    ("", ""),
    ("h", "What this label measures"),
    ("p", "Adoption of a focal practice, not novelty. Sra Ngae is the mainstream variety in 2024, yet growing it "
          "counts as 1. To study innovation, combine gold_verify = 1 with new_or_changed = 1."),
]


def write_codebook(ws):
    ws.column_dimensions["A"].width = 3
    ws.column_dimensions["B"].width = 120
    r = 1
    for kind, text in CODEBOOK:
        c = ws.cell(row=r, column=2 if kind != "b" else 2, value=("•  " + text) if kind == "b" else text)
        c.alignment = Alignment(wrap_text=True, vertical="top", indent=2 if kind == "b" else 0)
        c.font = TITLE if kind == "title" else BOLD if kind == "h" else BODY
        if kind == "h":
            c.font = Font(name=F, size=11, bold=True, color="1F4E46")
        r += 1


def header(ws, cols, widths):
    for j, (name, w) in enumerate(zip(cols, widths), start=1):
        c = ws.cell(row=1, column=j, value=name)
        c.font, c.fill, c.alignment = H, HFILL, Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 30


def add_01_validation(ws, rng):
    dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True, showErrorMessage=True,
                        errorTitle="0 or 1", error="Enter 0 or 1.")
    ws.add_data_validation(dv)
    dv.add(rng)


# ------------------------------------------------------------------ 1. blind annotation workbook
wb = Workbook()
ws = wb.active
ws.title = "Codebook"
write_codebook(ws)

an = wb.create_sheet("Annotate")
cols = ["sample_id", "set", "context before", "UNIT (label this)", "context after",
        "gold_verify (0/1)", "unsure (0/1)", "new_or_changed (0/1, optional)", "comment"]
header(an, cols, [10, 6, 34, 70, 34, 12, 10, 14, 30])
# example row (outside the sample, marked EX)
ex_pool = allu[(~allu.doc.isin(s.doc)) & allu.Content.str.contains("cover crop", case=False)]
ex = ex_pool.iloc[0]
row = ["EX", "example", clean(ex.preceding_context)[:300], ex.Content, clean(ex.following_context)[:300], 1, 0, 0,
       "Example only (not in the sample): cover crop grown = focal practice, realised."]
for j, v in enumerate(row, start=1):
    c = an.cell(row=2, column=j, value=v)
    c.font, c.alignment, c.fill = Font(name=F, size=10, italic=True, color="666666"), WRAP, EXFILL
for i, r in enumerate(s.itertuples(), start=3):
    vals = [r.sample_id, r.set, clean(r.preceding_context)[:300], r.Content, clean(r.following_context)[:300],
            None, None, None, None]
    for j, v in enumerate(vals, start=1):
        c = an.cell(row=i, column=j, value=v)
        c.font, c.alignment, c.border = BODY, WRAP, THIN
        if j in (6, 7, 8, 9):
            c.fill = INPUT
    an.row_dimensions[i].height = max(45, min(260, 15 * (len(r.Content) // 90 + 2)))
last = 2 + len(s)
add_01_validation(an, f"F3:H{last}")
legend = an.cell(row=last + 2, column=4,
                 value=f"Fill in only the yellow cells. Set A = the first {NA} rows (do these first; enough for a first "
                       f"kappa). Set B = the other {N - NA} rows. The ids are not in order on purpose. Row EX is an "
                       "example and is not scored.")
legend.font, legend.alignment = BOLD, WRAP
an.auto_filter.ref = f"A1:I{last}"
wb.save(OUT + "Battambang_agreement_sample_blind.xlsx")

# ------------------------------------------------------------------ 2. coordinator workbook
wb = Workbook()
rd = wb.active
rd.title = "README"
rd.column_dimensions["A"].width = 3
rd.column_dimensions["B"].width = 120
readme = [
    ("title", "Battambang gold_verify: full labelled set, agreement sample and kappa calculator"),
    ("", ""),
    ("h", "Files"),
    ("b", "This workbook (coordinator, NOT for the second annotator): all 996 labelled units, the sample key with "
          "existing and automatic-annotator labels, and the kappa calculator."),
    ("b", f"Battambang_agreement_sample_blind.xlsx: send this one to the second annotator. Same codebook, {N} units, "
          "no labels."),
    ("", ""),
    ("h", "The labelled set (sheet All_996)"),
    ("p", "996 multi-sentence units from 62 interviews: 504 labelled 1, 492 labelled 0 (files "
          "AgriSignal_Battambang_semantic_evaluation_pool.csv and STARFARM_gold_verify_semantic_996.csv in the "
          "Starfarm repo; text hashes match row by row)."),
    ("p", "Provenance: the files do not say who produced the labels. Every label carries one of 8 templated notes "
          "with a confidence (low 308, medium 677, high 11), which suggests a semi-automatic, rule-like procedure "
          "rather than independent human reading. Signs of this: units mentioning 'Sra Ngae' are 95% positive "
          "versus 32% for the rest, and S061 (spelled 'Sra Nge', otherwise like positive units) is labelled 0."),
    ("", ""),
    ("h", "The agreement sample (sheet Sample_key)"),
    ("b", f"{N} units = 50 labelled 1 + 100 labelled 0 in the file: more negatives than positives, closer to a "
          "realistic class balance while keeping enough positives to test (version of 19 Nov 2026)."),
    ("b", "The first version had 100 units (50 + 50, S001-S100). These units and their ids are kept, so labels "
          "already given stay valid; 50 negatives were added (S101-S150) with the same rules. All 150 units are shown "
          "in a new random order, so that the added units are not grouped at the end (column set_100 gives the set of "
          "the first version)."),
    ("b", "Drawn from the 952 units of at least 80 characters (very short lines such as 'Status: FWUC committee "
          "member' are trivially 0 and would inflate agreement)."),
    ("b", f"Stratified by note family within each label (proportional, at least one unit per family with 5+ units); "
          f"at most 3 units per interview ({s.interview.nunique()} interviews represented). Random seeds 20261113 "
          "(first 100) and 20261119 (added negatives and order)."),
    ("b", f"Nested: Set A = the first {NA} rows ({PA} labelled 1 + {NA - PA} labelled 0, one third of every stratum) "
          f"for a first check; Set B = the other {N - NA}. With 50 units a kappa has a 95% interval of about ±0.2, "
          f"so all {N} units are recommended for reporting."),
    ("", ""),
    ("h", "Automatic annotator labels (columns auto_blind and auto_codebook)"),
    ("p", f"auto_blind: an automatic annotator (large language model) labelled the first 100 units from their text and context only, without seeing the file's "
          f"labels. Agreement with the file: {STATS['ab']:.0%} (kappa {STATS['kb']:.2f}); on the {STATS['nA']} of them in the new "
          f"Set A: {STATS['abA']:.0%} (kappa {STATS['kbA']:.2f}). All 17 disagreements go "
          "the same way (file 0, automatic 1). 13 of them are passages about routine water pumping that the automatic annotator read "
          "as a practice and the file did not."),
    ("p", "auto_codebook: after rule 2 of the codebook was written (routine irrigation alone = 0), the automatic annotator re-applied "
          "it. Agreement rises to 96% (kappa 0.92). This number is NOT independent: the rule was made explicit "
          "after seeing where the blind labels disagreed. The 4 remaining disagreements (S003, S061, S080, S095) "
          "are cases where the automatic annotator considers the file wrong under its own definition: an explicit change to double "
          "cropping, the 'Sra Nge' spelling, newly installed concrete pipes, and land levelling."),
    ("p", "The 50 added units have no automatic labels: the automatic annotator knew that they were drawn from the "
          "file's negatives, so its labels would not be blind. Automatic-annotator kappas are therefore computed on "
          "the first 100 units only (rows with both labels)."),
    ("p", "The test that matters is the second annotator labelling blind with the codebook."),
    ("", ""),
    ("h", "How to compute kappa"),
    ("b", "1. Send Battambang_agreement_sample_blind.xlsx to the second annotator with the Codebook sheet."),
    ("b", f"2. Paste their 'gold_verify (0/1)' column (column F, {N} rows) into the yellow column 'annotator_2' "
          "of Sample_key. Rows are in the same order in both files."),
    ("b", "3. The sheet Kappa updates by itself: Cohen's kappa for annotator_2 vs the file, vs the automatic annotator (codebook) "
          f"and vs the automatic annotator (blind), for Set A only and for all {N} units."),
    ("b", "Reading kappa (Landis & Koch): < 0.20 slight, 0.21-0.40 fair, 0.41-0.60 moderate, 0.61-0.80 "
          "substantial, > 0.80 almost perfect."),
]
for i, (kind, text) in enumerate(readme, start=1):
    c = rd.cell(row=i, column=2, value=("•  " + text) if kind == "b" else text)
    c.alignment = Alignment(wrap_text=True, vertical="top", indent=2 if kind == "b" else 0)
    c.font = TITLE if kind == "title" else Font(name=F, size=11, bold=True, color="1F4E46") if kind == "h" else BODY

cb = wb.create_sheet("Codebook")
write_codebook(cb)

# Sample_key
sk = wb.create_sheet("Sample_key")
kcols = ["sample_id", "set", "unit_doc_id", "interview", "file_label", "auto_blind", "auto_codebook",
         "annotator_2 (Raphaëlle)", "file_note_family", "file_confidence", "auto_unsure", "auto_new_or_changed",
         "auto_reason", "UNIT text", "set_100 (first version)"]
header(sk, kcols, [10, 6, 10, 16, 10, 11, 12, 12, 40, 11, 10, 12, 42, 80, 12])
for i, r in enumerate(s.itertuples(), start=2):
    lab = L.get(r.sample_id, {"label": None, "label_codebook": None, "unsure": None, "explicit_change": None,
                                "reason": "added negative (no automatic label)"})
    vals = [r.sample_id, r.set, int(r.doc), r.interview, int(r.gold), lab["label"], lab["label_codebook"], None,
            r.family, r.confidence, lab["unsure"], lab["explicit_change"], lab["reason"], r.Content,
            r.set_100 or "added"]
    for j, v in enumerate(vals, start=1):
        c = sk.cell(row=i, column=j, value=v)
        c.font, c.alignment, c.border = BODY, WRAP, THIN
        if j == 8:
            c.fill = INPUT
    sk.row_dimensions[i].height = 60
add_01_validation(sk, f"H2:H{LAST}")
sk.auto_filter.ref = f"A1:O{LAST}"
note = sk.cell(row=LAST + 2, column=1, value="Paste the second annotator's labels (0/1) into the yellow column "
                                         "annotator_2. Everything else is fixed.")
note.font = BOLD

# Kappa calculator
kp = wb.create_sheet("Kappa")
kh = ["Pair", "Subset", "both 1", "rater1=1, rater2=0", "rater1=0, rater2=1", "both 0", "N (both labelled)",
      "Observed agreement", "Expected agreement", "Cohen's kappa", "Interpretation"]
header(kp, kh, [34, 12, 9, 12, 12, 9, 11, 12, 12, 12, 18])
cols = {"file_label": "E", "auto_blind": "F", "auto_codebook": "G", "annotator_2": "H"}
pairs = [("annotator_2", "file_label"), ("annotator_2", "auto_codebook"), ("annotator_2", "auto_blind"),
         ("file_label", "auto_codebook"), ("file_label", "auto_blind")]
r = 2
for a, b in pairs:
    for subset in (f"Set A (first {NA} rows)", f"All {N}"):
        A = f"Sample_key!${cols[a]}$2:${cols[a]}${LAST}"
        B = f"Sample_key!${cols[b]}$2:${cols[b]}${LAST}"
        kp.cell(row=r, column=1, value=f"{a} vs {b}")
        kp.cell(row=r, column=2, value=subset)
        cond = f'*(Sample_key!$B$2:$B${LAST}="A")' if subset.startswith("Set A") else ""
        # SUMPRODUCT on (value&"") counts labels stored as numbers OR as text, so pasted columns work
        kp.cell(row=r, column=3, value=f'=SUMPRODUCT((({A}&"")="1")*(({B}&"")="1"){cond})')
        kp.cell(row=r, column=4, value=f'=SUMPRODUCT((({A}&"")="1")*(({B}&"")="0"){cond})')
        kp.cell(row=r, column=5, value=f'=SUMPRODUCT((({A}&"")="0")*(({B}&"")="1"){cond})')
        kp.cell(row=r, column=6, value=f'=SUMPRODUCT((({A}&"")="0")*(({B}&"")="0"){cond})')
        kp.cell(row=r, column=7, value=f"=SUM(C{r}:F{r})")
        kp.cell(row=r, column=8, value=f'=IF(G{r}=0,"",(C{r}+F{r})/G{r})')
        kp.cell(row=r, column=9, value=f'=IF(G{r}=0,"",((C{r}+D{r})*(C{r}+E{r})+(F{r}+E{r})*(F{r}+D{r}))/G{r}^2)')
        kp.cell(row=r, column=10, value=f'=IF(G{r}=0,"",IF(I{r}=1,"",(H{r}-I{r})/(1-I{r})))')
        kp.cell(row=r, column=11, value=(f'=IF(G{r}=0,"no labels yet: paste them in Sample_key column H",'
                                         f'IF(J{r}<=0.2,"slight",IF(J{r}<=0.4,"fair",'
                                         f'IF(J{r}<=0.6,"moderate",IF(J{r}<=0.8,"substantial","almost perfect")))))'))
        for j in range(1, 12):
            c = kp.cell(row=r, column=j)
            c.font, c.border = BODY, THIN
        for j in (8, 9):
            kp.cell(row=r, column=j).number_format = "0.0%"
        kp.cell(row=r, column=10).number_format = "0.00"
        r += 1
n = kp.cell(row=r + 1, column=1, value=("Kappa = (observed - expected) / (1 - expected). The annotator_2 rows stay "
                                       "empty (N = 0) until Raphaëlle's labels are pasted into the yellow column H of "
                                       "Sample_key; 0/1 typed as numbers or as text both count. N counts only the "
                                       "rows labelled by both (the 50 added units have no automatic labels). "
                                       "Interpretation: Landis & Koch (1977)."))
n.font, n.alignment = Font(name=F, size=9, italic=True), WRAP
kp.merge_cells(start_row=r + 1, start_column=1, end_row=r + 1, end_column=11)
kp.row_dimensions[r + 1].height = 30

# All 996
al = wb.create_sheet("All_996")
acols = ["unit_doc_id", "interview", "gold_verify (file)", "note_family", "confidence", "review_group",
         "in_sample", "sample_id", "context before", "UNIT text", "context after", "file note (full)"]
header(al, acols, [10, 16, 10, 40, 10, 22, 9, 9, 30, 80, 30, 50])
sid = dict(zip(s.doc, s.sample_id))
for i, r_ in enumerate(allu.itertuples(), start=2):
    vals = [int(r_.doc), r_.interview, int(r_.gold), r_.family, r_.confidence, r_.review_group,
            int(r_.doc in sid), sid.get(r_.doc, ""), clean(r_.preceding_context), r_.Content,
            clean(r_.following_context), clean(r_.note)]
    for j, v in enumerate(vals, start=1):
        c = al.cell(row=i, column=j, value=v)
        c.font = BODY
        if j in (4, 9, 10, 11, 12):
            c.alignment = WRAP
al.auto_filter.ref = f"A1:L{len(allu) + 1}"
wb.save(OUT + "Battambang_gold996_and_kappa_coordinator.xlsx")
print("ok", len(s), len(allu))
