"""STAR-FARM AgriSignal: English-language evidence review dashboard."""
from __future__ import annotations

import html
import io
import json
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repo root -> `agrisignal` importable
from agrisignal.agri_signal_engine import (DATE_COLS, DEFAULT_ST_MODEL, EMBEDDING_MODELS, LEXICON,
                                SIGNAL_LEVEL_RULE, SIGNAL_LEVELS, SRC_COLS, TEXT_COLS, Embedder,
                                Settings, mine)
from agrisignal.evaluation import _hash, evaluate_document_gold, gold_template
from agrisignal.international_export import EMERGENCE, SOURCES, STAGES, english_table, workbook


st.set_page_config(page_title="STAR-FARM | AgriSignal", page_icon="🌾", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1500px;padding-top:1.1rem}
.hero{background:linear-gradient(108deg,#102d26,#275a42 72%,#37734e);color:white;
padding:23px 28px;border-radius:20px;margin-bottom:14px;box-shadow:0 10px 26px #173e2a29}
.hero h1{font-size:2.05rem;margin:0}.hero p{margin:.5rem 0 0;color:#dcece2}
.eyebrow{font-size:.8rem;letter-spacing:.13em;text-transform:uppercase;color:#b5ddc2}
[data-testid="stMetric"]{background:#fff;border:1px solid #e2ebe5;border-radius:15px;padding:14px}
.evidence{padding:18px;background:#f7faf8;border:1px solid #dfebe2;border-radius:15px;
line-height:1.85;color:#183529}.badge{border-radius:999px;padding:4px 9px;background:#e8f3eb;
color:#1c563a;margin-right:7px;display:inline-block;font-size:.8rem;font-weight:600}
.actor{background:#dbf2df}.place{background:#d6f0ed}.problem{background:#ffe0dc}
.practice{background:#dce9ff}.adoption{background:#ffe9bb}.result{background:#e9dcfa}
.tag{padding:1px 4px;border-radius:4px;border-bottom:2px solid #85958a}
.key{font-size:.78rem;margin:.35rem 0 1rem;color:#53695a}.key span{margin-right:6px;padding:2px 6px;border-radius:4px}
.decision{padding:12px 15px;border-left:4px solid #2b7d4b;background:#f0f8f1;border-radius:8px;color:#163d29}
.caution{padding:12px 15px;border-left:4px solid #c47c2d;background:#fff7ea;border-radius:8px;color:#4e371c}
</style>
<div class="hero"><div class="eyebrow">STAR-FARM · research prototype</div>
<h1>AgriSignal Intelligence Dashboard</h1>
<p>Evidence-grounded agricultural innovation monitoring · Verify adoption · Discover emerging practices</p></div>
""", unsafe_allow_html=True)

HERE = Path(__file__).resolve().parent
NONE = "None"


def read_data(file) -> pd.DataFrame:
    raw = file.getvalue()
    if file.name.lower().endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(raw))
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Unable to read the CSV; save it as UTF-8 or XLSX.")


@st.cache_resource(show_spinner="Loading the embedding model (the first use downloads it; this can take minutes)...")
def cached_embedder(model_id: str):
    """Load a sentence-transformers model once per session and model id.

    A failed load raises instead of returning a TF-IDF stand-in: Streamlit does
    not cache exceptions, so fixing the cause (network, missing package) and
    pressing Analyze again works without restarting the app. (v3.1 cached the
    fallback object, so a single failure stuck until restart.)
    """
    emb = Embedder(use_st=True, log=lambda _: None, model_name=model_id)
    if not emb.is_dense:
        raise RuntimeError(emb.error or "sentence-transformers is not installed")
    return emb


def guess(columns, candidates):
    mapping = {str(c).strip().casefold(): c for c in columns}
    return next((mapping[str(c).strip().casefold()] for c in candidates
                 if str(c).strip().casefold() in mapping), None)


def marked(row: pd.Series) -> str:
    sentence = str(row.get("sentence") or "")
    items = [(row.get("practice"), "practice", 6),
             (row.get("implemented_cue"), "adoption", 6),
             (row.get("result_span"), "result", 5),
             (row.get("problem_span"), "problem", 4),
             (row.get("actor_span"), "actor", 3),
             (row.get("place_span"), "place", 3)]
    spans = []
    for value, cls, priority in items:
        for token in str(value or "").split(" | "):
            if token and (m := re.search(re.escape(token), sentence, re.IGNORECASE)):
                spans.append((m.start(), m.end(), cls, priority))
    spans.sort(key=lambda a: (a[0], -a[3], -(a[1] - a[0])))
    selected = []
    for start, end, cls, _ in spans:
        if not any(start < b and end > a for a, b, _ in selected):
            selected.append((start, end, cls))
    output, cursor = [], 0
    for a, b, cls in sorted(selected):
        output += [html.escape(sentence[cursor:a]),
                   f'<span class="tag {cls}">{html.escape(sentence[a:b])}</span>']
        cursor = b
    return "".join(output) + html.escape(sentence[cursor:])


def stage(row):
    return STAGES.get(int(row["adoption"]), "Unknown")


with st.sidebar:
    st.markdown("### 🌾 Run configuration")
    source_file = st.file_uploader("Corpus · CSV or XLSX", type=["csv", "xlsx"])
    sample = st.selectbox(
        "Or load an example corpus", ["None", "Battambang semantic evaluation pool",
                                      "English example (5 docs)", "Vietnamese example (5 docs)"],
        disabled=source_file is not None,
        help="English example uses Cambodia-style reporting text. The Vietnamese example is the "
             "original corpus this engine was first built and regression-tested against.")
    corpus = None
    if source_file is not None:
        try:
            corpus = read_data(source_file)
        except Exception as exc:
            st.error(str(exc))
    elif sample == "Battambang semantic evaluation pool":
        corpus = pd.read_csv(HERE / "data" / "AgriSignal_Battambang_semantic_evaluation_pool.csv")
        st.caption("Source-grounded multi-sentence units (996). Yellow/red colors are silver signals. "
                   "A label file for these units is bundled in data/ (see the Benchmark tab).")
    elif sample == "English example (5 docs)":
        corpus = pd.read_csv(HERE / "sample_data_en.csv")
    elif sample == "Vietnamese example (5 docs)":
        corpus = pd.read_csv(HERE / "sample_data.csv")
    if corpus is not None:
        st.success(f"{len(corpus):,} documents loaded")
        cols = list(corpus.columns)
        text_col = st.selectbox("Text column *", cols,
                                index=cols.index(guess(cols, TEXT_COLS) or cols[0]))
        optional = [NONE] + cols
        d = guess(cols, DATE_COLS)
        s = guess(cols, SRC_COLS)
        date_col = st.selectbox("Publication date", optional, index=optional.index(d) if d else 0)
        source_col = st.selectbox("Independent source", optional, index=optional.index(s) if s else 0)
    else:
        text_col = date_col = source_col = None
    st.divider()
    minimum = st.selectbox("Minimum verified adoption", ["Pilot", "Implemented"], index=0)
    months = st.select_slider("Recent window (months)", [3, 6, 9, 12], value=6)
    semantic = st.toggle("Semantic candidate discovery", value=sample != "Battambang semantic evaluation pool")
    TFIDF = "TF-IDF · fast, no download"
    from agrisignal.transformer_backend import is_local_model
    local_models = sorted(p for p in (HERE / "models").glob("*") if is_local_model(str(p))) \
        if (HERE / "models").exists() else []
    labels_to_ids = {f"Local · {p.name} (torch-free, downloaded)": str(p) for p in local_models}
    labels_to_ids.update({f"{m['label']} ({m['size']})": mid for mid, m in EMBEDDING_MODELS.items()})
    backend = st.selectbox(
        "Text representation", [TFIDF] + list(labels_to_ids),
        help="BERT-family encoders find unfamiliar practice phrases, measure novelty and power the "
             "Learned screen. 'Local' models (python download_models.py) need no PyTorch; the others need "
             "`pip install -r requirements-semantic.txt`. Rule-based VERIFY never depends on them.")
    custom_model = ""
    if backend != TFIDF and labels_to_ids[backend] in EMBEDDING_MODELS:
        info_m = EMBEDDING_MODELS[labels_to_ids[backend]]
        st.caption(info_m["note"] + (" Vietnamese/Khmer text will be represented poorly."
                                     if not info_m["multilingual"] else ""))
    elif backend != TFIDF:
        st.caption("Runs with ONNX Runtime or NumPy; no PyTorch needed. Needed by the learned screen.")
    with st.expander("Advanced and reproducibility"):
        custom_model = st.text_input(
            "Custom model (Hugging Face id or local folder)", "",
            help="Overrides the choice above. For offline use, download a model once and give its "
                 "folder path. No input prefix is added, so E5-style models will run slightly worse.")
        budget = st.select_slider("Semantic candidate budget", [0.01, 0.02, 0.05], value=0.02)
        top_n = st.number_input("Maximum rows displayed/exported per ranking", 20, 5000,
                                1000 if sample == "Battambang semantic evaluation pool" else 300, 20)
        allow_next = st.checkbox("Resolve adoption in the next sentence", value=True)
        lexfile = st.file_uploader("Optional lexicon additions (JSON)", type="json")
    start = st.button("Analyze corpus", type="primary", width="stretch", disabled=corpus is None)
    st.download_button("Download lexicon example",
                       json.dumps(LEXICON, ensure_ascii=False, indent=2).encode("utf-8"),
                       file_name="lexicon_example.json", mime="application/json", width="stretch")


if start:
    if corpus[text_col].fillna("").astype(str).str.strip().eq("").all():
        st.error("The selected text column is empty.")
        st.stop()
    if lexfile is not None:
        try:
            terms = json.loads(lexfile.getvalue().decode("utf-8-sig"))
            if not isinstance(terms, dict) or not all(
                k in LEXICON and isinstance(v, list) and all(isinstance(t, str) for t in v)
                for k, v in terms.items()
            ):
                raise ValueError("Expected an object mapping existing lexicon keys to lists of strings.")
        except Exception as exc:
            st.error(f"Invalid lexicon: {exc}")
            st.stop()
    else:
        is_battambang = (sample == "Battambang semantic evaluation pool" or source_file is not None and source_file.name ==
                         "AgriSignal_Battambang_semantic_evaluation_pool.csv")
        terms = (json.loads((HERE.parent / "agrisignal" / "lexicons" / "battambang.json").read_text(encoding="utf-8"))
                 if is_battambang else None)
    if terms is not None and lexfile is None:
        st.info("Battambang practice terms loaded. Predictions are demonstration candidates, not Gold results.")
    model_id = custom_model.strip() or (labels_to_ids[backend] if backend != TFIDF else "")
    wants_st = bool(model_id)
    embedder = None
    if wants_st:
        try:
            embedder = cached_embedder(model_id)
        except Exception as exc:
            wants_st = False
            st.warning(f"Could not load '{model_id}'. This run uses TF-IDF instead. Reason: {exc}. "
                       "If the package is missing, run `pip install -r requirements-semantic.txt`; "
                       "otherwise check the internet connection or the model name.")
    settings = Settings(top_n=int(top_n), recent_months=int(months), min_adoption=2 if minimum == "Pilot" else 3,
                        semantic_budget=float(budget if semantic else 0), use_st=wants_st,
                        embed_model=model_id or DEFAULT_ST_MODEL,
                        allow_next_sentence=allow_next, seed=42)
    selected_date = None if date_col == NONE else date_col
    selected_source = None if source_col == NONE else source_col
    try:
        with st.spinner("Extracting candidates, adoption evidence and emergence signals..."):
            # No temporary user file: lexicon additions live in this run only.
            result = mine(corpus, text_col, settings, None, selected_date, selected_source,
                          log=lambda _: None, embedder=embedder, lexicon_extra=terms)
            metadata = {"corpus_source": source_file.name if source_file is not None else sample,
                        "text_column": text_col, "date_column": selected_date or "none",
                        "source_column": selected_source or "none",
                        "minimum_adoption": settings.min_adoption,
                        "recent_months": settings.recent_months,
                        "semantic_budget": settings.semantic_budget,
                        "backend": result[4].get("embedder", ""), "embedding_model": model_id or "none (TF-IDF)",
                        "signal_level_rule": SIGNAL_LEVEL_RULE,
                        "score_cap": "below the adoption gate, signal_score <= 100 x (adoption + 1) / 5",
                        "version": "3.5"}
            learned = None
            clf_path = HERE / "models" / "verify_classifier.joblib"
            if clf_path.exists():
                from agrisignal.semantic_classifier import load as load_clf, score as score_clf
                clf = load_clf(clf_path)
                if embedder is not None and embedder.is_dense:
                    try:
                        texts = corpus[text_col].fillna("").astype(str).tolist()
                        prob = score_clf(clf, texts, embedder, result[4].get("_feats"))
                        hashes = [_hash(t) for t in texts]
                        seen = set(clf.training_hashes)
                        learned = dict(prob=prob, in_training=np.array([h in seen for h in hashes]),
                                       clf=clf, error="")
                    except Exception as exc:
                        learned = dict(error=str(exc), clf=clf)
                else:
                    learned = dict(error=f"Select the classifier's transformer ({Path(clf.embedding_model).name}) "
                                         "under Text representation and analyze again.", clf=clf)
            st.session_state["learned"] = learned
            st.session_state["run"] = (result, corpus.copy(), text_col, metadata)
            st.session_state["report"] = workbook(result, metadata)
        st.success("Analysis complete. Review the evidence before interpreting any signal as confirmed.")
    except Exception as exc:
        st.exception(exc)


if "run" not in st.session_state:
    st.info("Upload a corpus or select the example, map the columns and click Analyze corpus.")
    st.markdown("**Extraction template:** Actor/Place · Problem · Practice · Adoption · Result/Evidence")
    st.caption("A verified signal requires practice + observed adoption. Scores are descriptive, not probabilities.")
    st.stop()

result, analyzed, analyzed_text, meta = st.session_state["run"]
verify, discover, emergence, annotation_sample, info = result
feats = info.get("_feats", pd.DataFrame())
st.caption(f"Frozen run · {len(analyzed):,} documents · {meta['backend']} · adoption gate ≥ {STAGES[meta['minimum_adoption']]}")


def browser(table: pd.DataFrame, key: str):
    if table.empty:
        st.warning("No signals meet this view's criteria.")
        return
    left_filter, middle_filter, right_filter = st.columns([1.2, .8, 1.6])
    query = left_filter.text_input("Search practice or evidence", key=key + "search")
    tier = middle_filter.selectbox("Minimum evidence tier", [0, 1, 2, 3], key=key + "tier")
    present = sorted(int(v) for v in table.signal_level.unique())
    chosen = right_filter.multiselect(
        "Signal levels", present, default=present, key=key + "levels",
        format_func=lambda v: f"L{v} · {SIGNAL_LEVELS[v]}",
        help="Levels come from adoption stage and evidence tier only. " + SIGNAL_LEVEL_RULE)
    filtered = table[(table.evidence >= tier) & table.signal_level.isin(chosen)].copy()
    if query:
        filtered = filtered[filtered.practice.astype(str).str.contains(query, case=False, regex=False, na=False) |
                            filtered.sentence.astype(str).str.contains(query, case=False, regex=False, na=False)]
    if filtered.empty:
        st.info("No signals match these filters.")
        return
    a, b = st.columns([1.08, .92], gap="large")
    with a:
        labels = [f"#{int(r['hang'])} · {r['practice']} · L{int(r['signal_level'])}"
                  for _, r in filtered.iterrows()]
        index = labels.index(st.selectbox("Inspect a signal", labels, key=key + "pick"))
        r = filtered.iloc[index]
        show = english_table(filtered)
        cols = ["rank", "practice", "signal_level_name", "adoption_stage", "evidence_tier",
                "template_score", "signal_score", "emergence_percentile", "practice_source"]
        st.dataframe(show[[c for c in cols if c in show]], width="stretch", hide_index=True, height=480)
        st.caption(f"{len(filtered):,} displayed from {len(table):,}; table rank is unaffected by the level filter.")
    with b:
        st.subheader(str(r.practice))
        st.markdown("".join(f'<span class="badge">{html.escape(x)}</span>' for x in
                            (f"L{int(r.signal_level)} · {SIGNAL_LEVELS[int(r.signal_level)]}", stage(r),
                             SOURCES.get(r.practice_src, str(r.practice_src)),
                             f"Evidence {int(r.evidence)}/3")), unsafe_allow_html=True)
        st.markdown(f'<div class="evidence">{marked(r)}</div>', unsafe_allow_html=True)
        if "review_group" in analyzed.columns:
            original = analyzed.iloc[int(r.doc)]
            st.caption(f"Source annotation: {original.get('review_group', '')} · "
                       f"colors: {original.get('annotation_colors', '')} · "
                       f"unit: {original.get('unit_id', '')}")
        st.markdown('<div class="key"><span class="actor">Actor</span><span class="place">Place</span>'
                    '<span class="problem">Problem</span><span class="practice">Practice</span>'
                    '<span class="adoption">Adoption</span><span class="result">Result</span></div>',
                    unsafe_allow_html=True)
        score1, score2 = st.columns(2)
        score1.metric("Template coverage", f"{r.template_score:.0f}/100")
        score2.metric("Balanced signal score", f"{r.signal_score:.0f}/100")
        if int(r.get("score_capped", 0)):
            st.caption(f"Capped from {r.signal_score_raw:.0f} because this stage is below the adoption gate: "
                       "the median could otherwise let a plan or a rejected practice outscore a pilot.")
        st.caption("Scores are not calibrated probabilities and do not establish causal effectiveness.")
        if r.practice_src == "sem":
            explanation = "Semantic phrase is a candidate only. Confirm its practice identity before promotion to VERIFY."
            css = "caution"
        elif int(r.adoption) >= meta["minimum_adoption"]:
            explanation = f"Observed {stage(r).lower()} adoption is linked to this practice."
            css = "decision"
        else:
            explanation = f"Not verified: {stage(r).lower()} is below the adoption gate."
            css = "caution"
        explanation += f" Evidence tier {int(r.evidence)}/3; practice source: {SOURCES.get(r.practice_src, r.practice_src)}."
        st.markdown(f'<div class="{css}">{html.escape(explanation)}</div>', unsafe_allow_html=True)
        st.markdown("#### Template audit")
        labels_slots = [("Actor / Place", "tpl_actor_or_place"), ("Problem", "tpl_problem"),
                        ("Practice", "tpl_practice"), ("Adoption cue", "tpl_adoption"),
                        ("Reported result", "tpl_result")]
        cols = st.columns(5)
        for col, (label, field) in zip(cols, labels_slots):
            col.markdown(f"{'✓' if int(r[field]) else '○'} {label}")
        st.caption("Template coverage counts slots equally; an adoption cue in a plan still counts as text, not verified adoption.")
        axes = pd.DataFrame({"axis": ["Template", "Adoption", "Evidence", "Emergence", "Novelty", "Growth", "Corroboration", "Recency"],
                             "value": [r.template_score/100, (r.adoption+1)/5, r.evidence/3,
                                       r.emergence_pct, r.pct_novelty, r.pct_growth, r.pct_corrob, r.pct_recency]})
        st.altair_chart(alt.Chart(axes).mark_bar(cornerRadiusEnd=4, color="#347254").encode(
            x=alt.X("value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
            y=alt.Y("axis:N", sort=None, title=None), tooltip=["axis", alt.Tooltip("value:Q", format=".2f")]
        ).properties(height=250), width="stretch")
        with st.expander("Audit fields"):
            st.json({"doc_id": int(r.doc), "practice": str(r.practice),
                     "adoption_cue": str(r.implemented_cue), "cue_distance": int(r.cue_distance),
                     "evidence_span": str(r.evidence_span), "independent_stories": int(r.get("so_cau_chuyen", 0)),
                     "source": str(r.source)})


overview, verified, discovery, learned_tab, landscape, evaluation_tab, bench_tab, method, downloads = st.tabs(
    ["Overview", "VERIFY", "DISCOVER", "Learned screen", "Landscape", "Gold evaluation", "Benchmark",
     "Methods", "Export"])

with overview:
    st.subheader("Corpus overview")
    metrics = st.columns(5)
    values = [("Documents", len(analyzed)), ("Independent stories", info.get("so_cau_chuyen_doc_lap", 0)),
              ("Practice candidates", len(feats)), ("Verified signals", len(verify)),
              ("Evidence tier ≥2", int((feats.evidence >= 2).sum()) if not feats.empty else 0)]
    for col, (label, value) in zip(metrics, values): col.metric(label, f"{value:,}")
    if meta["date_column"] == "none":
        st.warning("No date column: growth and recency are uninformative. Do not interpret emergence as temporal change.")
    if meta["source_column"] == "none":
        st.warning("No source column: source corroboration is estimated from stories, not verified independent publishers.")
    if not feats.empty:
        left, right = st.columns(2)
        stages = feats.adoption.map(STAGES).value_counts().rename_axis("stage").reset_index(name="count")
        left.altair_chart(alt.Chart(stages).mark_bar(color="#327150").encode(
            x="count:Q", y=alt.Y("stage:N", sort="-x"), tooltip=["stage", "count"]
        ).properties(title="Adoption ladder", height=300), width="stretch")
        tiers = feats.evidence.value_counts().rename_axis("tier").reset_index(name="count")
        right.altair_chart(alt.Chart(tiers).mark_bar(color="#507a9f").encode(
            x="tier:O", y="count:Q", tooltip=["tier", "count"]
        ).properties(title="Evidence strength", height=300), width="stretch")
        lv = (feats.signal_level.map(lambda v: f"L{int(v)} · {SIGNAL_LEVELS[int(v)]}")
              .value_counts().rename_axis("level").reset_index(name="count"))
        st.altair_chart(alt.Chart(lv).mark_bar(color="#6b8f3a").encode(
            x="count:Q", y=alt.Y("level:N", sort="descending"), tooltip=["level", "count"]
        ).properties(title="Signal levels (adoption stage × evidence tier)", height=220), width="stretch")
        st.info("These are automated candidates, not a prevalence estimate. Review novel semantic phrases manually.")

with verified:
    st.subheader("Verified adoption signals")
    st.caption("Practice and real adoption must be linked. Rankings follow adoption → evidence → impact → completeness → emergence, not the display score.")
    browser(verify, "verify_")

with discovery:
    st.subheader("Emerging-practice watchlist")
    st.caption("This independent ranking includes both verified and pre-adoption candidates; VERIFY and DISCOVER may overlap. "
               "A new or growing mention, plan or recommendation is not evidence of adoption.")
    browser(discover, "discover_")

with learned_tab:
    st.subheader("Learned screen (embedding + rule features)")
    L = st.session_state.get("learned")
    if L is None:
        st.info("No trained classifier found (models/verify_classifier.joblib). Train one with "
                "`python train_verify_classifier.py` after `python download_models.py`.")
    elif L.get("error"):
        st.warning(L["error"])
    else:
        clf, prob = L["clf"], L["prob"]
        cv = clf.training_summary.get("grouped_cv", {})
        st.caption(f"Model: {clf.embedding_backend} · rule features: {clf.use_rule_features} · "
                   f"trained on {clf.training_summary.get('units', '?')} units of "
                   f"{clf.training_summary.get('label_file', '?')}")
        if cv:
            st.markdown(f"**Expected performance (grouped cross-validation, benchmark {cv.get('id')}):** "
                        f"F1 {cv.get('f1'):.3f} {cv.get('f1_ci', '')} · precision {cv.get('precision'):.3f} · "
                        f"recall {cv.get('recall'):.3f}")
        n_in = int(L["in_training"].sum())
        if n_in:
            st.warning(f"{n_in:,} of {len(prob):,} documents were in the classifier's training data. Their "
                       "probabilities are in-sample and look better than they are.")
        st.markdown("This screen is not the explainable VERIFY decision. It ranks documents by the probability "
                    "that a practice was actually tried or implemented, learned from a label file. Read the "
                    "text before counting anything as an innovation.")
        tbl = analyzed[[analyzed_text]].copy()
        tbl.insert(0, "doc", range(len(tbl)))
        tbl["p_implemented"] = np.round(prob, 3)
        tbl["learned_positive"] = (prob >= clf.threshold).astype(int)
        # document-level rule decision over ALL candidates (as in the Gold evaluator), not the
        # de-duplicated, Top-N VERIFY table
        vdocs = set(feats.loc[feats.verify_eligible.eq(1), "doc"].astype(int)) if not feats.empty else set()
        tbl["rule_verify"] = tbl.doc.isin(vdocs).astype(int)
        tbl["in_training"] = L["in_training"].astype(int)
        c1, c2, c3 = st.columns(3)
        c1.metric("Learned positive", f"{int(tbl.learned_positive.sum()):,}")
        c2.metric("Rule VERIFY documents", f"{int(tbl.rule_verify.sum()):,}")
        c3.metric("Both agree positive", f"{int((tbl.learned_positive & tbl.rule_verify).sum()):,}")
        view = st.radio("Show", ["All", "Learned positive, not rule VERIFY", "Rule VERIFY, learned negative"],
                        horizontal=True, key="learned_view")
        if view.startswith("Learned positive"):
            tbl = tbl[(tbl.learned_positive == 1) & (tbl.rule_verify == 0)]
        elif view.startswith("Rule VERIFY"):
            tbl = tbl[(tbl.rule_verify == 1) & (tbl.learned_positive == 0)]
        st.dataframe(tbl.sort_values("p_implemented", ascending=False), width="stretch",
                     hide_index=True, height=520)

with landscape:
    st.subheader("Adoption × emergence landscape")
    if feats.empty:
        st.info("No candidates to plot.")
    else:
        plot = english_table(feats)
        chart = alt.Chart(plot).mark_circle(opacity=.7, stroke="white", strokeWidth=1).encode(
            x=alt.X("adoption_level:Q", scale=alt.Scale(domain=[-1.2, 4.2]), title="Adoption (−1: negated · 4: scaled)"),
            y=alt.Y("emergence_percentile:Q", scale=alt.Scale(domain=[0, 1]), title="Emergence percentile"),
            color="adoption_stage:N", size=alt.Size("signal_score:Q", scale=alt.Scale(range=[50, 350])),
            tooltip=["practice", "adoption_stage", "evidence_tier", "template_score", "signal_score"]
        ).interactive().properties(height=520)
        st.altair_chart(chart, width="stretch")
        st.dataframe(pd.crosstab(plot.adoption_stage, plot.emergence_class), width="stretch")

with evaluation_tab:
    st.subheader("Held-out document-level evaluation")
    if "review_group" in analyzed.columns:
        st.warning("This is a selected, candidate-enriched sample. Any metric here describes only the "
                   "reviewed multi-sentence units; it is not recall/F1 for the full 62 interviews. "
                   "Yellow/red colors are provisional evidence, not completed Gold labels.")
    st.markdown("Annotate **every original document**, including those without a detected candidate. "
                "Gold label `1` means at least one practice was actually piloted, implemented or scaled "
                "(or only implemented/scaled if that gate was frozen before evaluation). "
                "Label `0` covers plans, recommendations, hypothetical and negated cases.")
    template = gold_template(analyzed, analyzed_text)
    st.download_button("Download full-corpus Gold template", template.to_csv(index=False).encode("utf-8-sig"),
                       file_name="STARFARM_gold_template.csv", mime="text/csv", width="stretch")
    gold_mode = st.radio("Predictions to evaluate", ["Rules VERIFY", "Learned screen", "Rules OR learned"],
                         horizontal=True, key="gold_mode")
    goldfile = st.file_uploader("Upload the completed Gold CSV/XLSX", type=["csv", "xlsx"], key="gold_file")
    if goldfile:
        try:
            gold = read_data(goldfile)
            L = st.session_state.get("learned")
            pred_vec = None
            if gold_mode != "Rules VERIFY":
                if not L or L.get("error"):
                    raise ValueError("The learned screen is not available for this run.")
                if L["in_training"].any():
                    raise ValueError(f"{int(L['in_training'].sum())} documents were used to train the classifier, "
                                     "so its score on them is in-sample. Use the Benchmark tab's grouped "
                                     "cross-validation, or a corpus the classifier has not seen.")
                learned_pos = (L["prob"] >= L["clf"].threshold).astype(int)
                rule_pos = np.zeros(len(analyzed), dtype=int)
                if not feats.empty:
                    rule_pos[feats.loc[feats.verify_eligible.eq(1), "doc"].astype(int).unique()] = 1
                pred_vec = learned_pos if gold_mode == "Learned screen" else np.maximum(learned_pos, rule_pos)
            report = evaluate_document_gold(gold, analyzed, analyzed_text, feats, meta["minimum_adoption"],
                                            pred=pred_vec)
        except Exception as exc:
            st.error(f"Gold validation failed: {exc}")
        else:
            m = st.columns(5)
            for col, (label, v) in zip(m, [("Precision", report.precision), ("Recall", report.recall),
                                           ("F1", report.f1), ("False positives", report.fp),
                                           ("False negatives", report.fn)]):
                col.metric(label, f"{v:.3f}" if isinstance(v, float) else str(v))
            st.caption(f"TP={report.tp} · FP={report.fp} · FN={report.fn} · TN={report.tn} · "
                       f"Wilson 95% CI for precision [{report.precision_ci[0]:.2f}, {report.precision_ci[1]:.2f}], "
                       f"recall [{report.recall_ci[0]:.2f}, {report.recall_ci[1]:.2f}].")
            st.dataframe(report.details[["doc", "gold_verify", "pred_verify", "outcome", "text_for_annotation"]],
                         width="stretch", hide_index=True)
            st.download_button("Download TP / FP / FN / TN audit CSV",
                               report.details.to_csv(index=False).encode("utf-8-sig"),
                               file_name="STARFARM_gold_evaluation.csv", mime="text/csv")
            st.info("F1 is a document-level VERIFY result. It does not measure span extraction, practice identity, "
                    "or causal impact; a separate exact-span Gold set is required for those claims.")
    else:
        st.info("A sample drawn only from detected candidates cannot estimate missed documents or true recall/F1.")

with bench_tab:
    st.subheader("Benchmark of v3.5 solutions (Battambang 996 units)")
    bdir = HERE / "benchmark_output"
    if not (bdir / "benchmark_results.csv").exists():
        st.info("Run `python benchmark_v35.py --models models/bge-small-en-v1.5 models/all-MiniLM-L6-v2`.")
    else:
        b = pd.read_csv(bdir / "benchmark_results.csv")
        st.markdown("Agreement with `STARFARM_gold_verify_semantic_996.csv`. Supervised rows use 5-fold "
                    "cross-validation grouped by interview; no hyperparameter search; threshold 0.5. Time is "
                    "wall clock on the machine that ran the benchmark (see environment below).")
        show = b[["id", "solution", "f1", "f1_ci", "precision", "recall", "accuracy", "auc",
                  "predicted_positive", "total_seconds", "ms_per_unit"]]
        st.dataframe(show, hide_index=True, width="stretch")
        ci = b.f1_ci.str.strip("[]").str.split(",", expand=True).astype(float)
        plot = b.assign(lo=ci[0], hi=ci[1])
        bars = alt.Chart(plot).mark_bar(color="#347254").encode(
            x=alt.X("f1:Q", scale=alt.Scale(domain=[0, 1]), title="F1 (95% CI by interview bootstrap)"),
            y=alt.Y("id:N", sort=None, title=None), tooltip=["solution", "f1", "f1_ci", "total_seconds"])
        err = alt.Chart(plot).mark_rule(color="#222").encode(x="lo:Q", x2="hi:Q", y=alt.Y("id:N", sort=None))
        st.altair_chart((bars + err).properties(height=320), width="stretch")
        notes = bdir / "per_label_note_metrics.csv"
        if notes.exists():
            st.markdown("#### F1 by the kind of note attached to each label")
            st.caption("The label file uses a few fixed note templates. Rules agree strongly with the bulk templates "
                       "and weakly with the 'Reviewed passage' labels; see BENCHMARK_REPORT.md.")
            nm = pd.read_csv(notes)
            piv = nm.pivot_table(index="id", columns="label_note", values="f1").reindex(b.id)
            st.dataframe(piv, width="stretch")
        env = bdir / "benchmark_environment.json"
        if env.exists():
            with st.expander("Environment and models"):
                st.json(json.loads(env.read_text(encoding="utf-8")))

with method:
    st.subheader("Methodology and interpretation")
    st.markdown("**Candidate generation:** lexicon → open phrase pattern → optional semantic discovery. "
                "**Verification:** bind an adoption cue to a practice, inspect modality, then assign an adoption stage. "
                "**Discovery:** rank practices by corpus-relative novelty, growth, corroboration and recency.")
    st.latex(r"\mathrm{Template}=100\times\frac{\#\text{observed slots}}{5}")
    st.latex(r"\mathrm{RawScore}=100\times\mathrm{median}(T,A,E,M)")
    st.latex(r"\mathrm{DisplayScore}=\begin{cases}\min(\mathrm{RawScore},\,100\cdot\frac{A_{\mathrm{stage}}+1}{5}) & \text{below the adoption gate}\\ \mathrm{RawScore} & \text{otherwise}\end{cases}")
    st.markdown("**Signal levels** are a lookup from adoption stage and evidence tier. They contain no weights "
                "and ignore emergence, which stays a separate axis. Semantic-only candidates get a level too, "
                "but are never VERIFY.")
    st.dataframe(pd.DataFrame({"Level": [f"L{k}" for k in SIGNAL_LEVELS], "Name": list(SIGNAL_LEVELS.values()),
                               "Rule": ["implemented/scaled and evidence tier ≥ 2",
                                        "implemented/scaled with tier 0–1, or pilot with tier ≥ 2",
                                        "pilot with tier < 2", "planned, recommended or mention only",
                                        "negated or discontinued"]}),
                 hide_index=True, width="stretch")
    st.warning("Neither score is a probability, nor does a reported outcome prove the practice caused it. "
               "The default ranking has no manually tuned feature weights.")
    st.markdown("**Scope:** this is a research prototype. English/Cambodian agricultural language, "
                "semantic phrases, numerical outcomes and entity spans require external annotation-based validation. "
                "The bundled synthetic self-test is not evidence of real-world precision or F1.")
    st.json(meta)

with downloads:
    st.subheader("Reproducible results")
    st.download_button("Download English research workbook", st.session_state["report"],
                       file_name="STARFARM_AgriSignal_results.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       type="primary", width="stretch")
    st.caption("Sheets: VERIFY, DISCOVER, Practice Emergence, All Candidates, "
               "Annotation Sample, Adoption x Emergence and Run Metadata. "
               "Top-N limits only the visible rankings; Gold F1 uses all candidates and all original documents.")
