"""Run the VERIFY detector on Battambang sentences and audit every row.

Usage: python evaluate_battambang.py --csv data/AgriSignal_Battambang_sentence_annotations.csv

Optional transformer (BERT-family) features, all OFF by default so the default
outputs are unchanged. They never alter VERIFY:
  --embed-model ID   semantic discovery with a sentence-transformers model
                     (writes semantic_candidates.csv / semantic_phrase_counts.csv)
  --priority         annotation-priority score from the same model
                     (adds priority_score to sentence_audit.csv, writes
                     annotation_queue.csv and priority_report.csv)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repo root -> `agrisignal` importable
from agrisignal.agri_signal_engine import (DEFAULT_ST_MODEL, LEXICON, Embedder, Settings, discover,
                                norm)
from agrisignal.evaluation import evaluate_document_gold, gold_template


REQUIRED = {'sentence_id', 'source_file', 'text', 'gold_label',
            'innovation_binary_silver', 'review_priority'}


def _features(texts, embedder):
    """Dense transformer embeddings, or sparse word TF-IDF when no model is loaded."""
    if embedder is not None and embedder.kind == 'sentence-transformers':
        return embedder.encode(list(texts))
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           max_features=30000).fit_transform(texts)


def priority_scores(data: pd.DataFrame, embedder, seed: int = 42):
    """Annotation-priority score for every sentence, plus an honest report.

    A logistic regression on sentence representations, trained on the provisional
    color-derived silver labels. Scores of silver-labelled rows are OUT-OF-FOLD
    (interviews are kept together in each fold); every other row is scored by a
    model fitted on all silver rows. The score orders sentences for human review.
    It is NOT a VERIFY decision and NOT a Gold label.

    Read the AUC with care: in this corpus the silver negatives are location/feeling
    sentences that carry no agricultural cue by construction, and silver positives
    include planned or project practices. The score therefore measures 'describes a
    farming practice' far better than 'was actually adopted'. The report includes a
    cue-only baseline so you can see how much the model adds beyond that.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    y = pd.to_numeric(data.innovation_binary_silver, errors='coerce')
    lab = np.flatnonzero(y.notna().to_numpy())
    yl = y.to_numpy()[lab].astype(int)
    groups = data.source_file.to_numpy()[lab]
    if len(lab) < 40 or min(yl.sum(), (1 - yl).sum()) < 10 or len(set(groups)) < 3:
        raise ValueError('Too few silver labels (or interviews) to fit a priority model.')
    X = _features(data.text.tolist(), embedder)
    scores = np.zeros(len(data))
    oof = np.zeros(len(lab))
    make = lambda: LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0)
    for tr, te in GroupKFold(n_splits=min(5, len(set(groups)))).split(lab, yl, groups):
        m = make().fit(X[lab[tr]], yl[tr])
        oof[te] = m.predict_proba(X[lab[te]])[:, 1]
    final = make().fit(X[lab], yl)
    scores[:] = final.predict_proba(X)[:, 1]
    scores[lab] = oof
    cue = pd.to_numeric(data.agricultural_domain_cue, errors='coerce').fillna(0).to_numpy()[lab]
    report = {'backend': embedder.description if embedder is not None and
              embedder.kind == 'sentence-transformers' else 'TF-IDF words (no transformer)',
              'silver_labelled': len(lab), 'silver_positive': int(yl.sum()),
              'interviews_with_silver': len(set(groups)),
              'grouped_cv_auc_vs_silver': round(float(roc_auc_score(yl, oof)), 4),
              'cue_only_baseline_auc': round(float(roc_auc_score(yl, cue)), 4),
              'note': 'Silver is provisional; AUC vs silver is not innovation-detection accuracy.'}
    return scores, report


def run(input_path: Path, output_dir: Path, min_adoption: int = 2,
        allow_next_sentence: bool = True, embed_model: str = '',
        semantic_budget: float = 0.02, priority: bool = False,
        queue_size: int = 300) -> dict:
    data = pd.read_csv(input_path, encoding='utf-8-sig', dtype=str, keep_default_na=False)
    if missing := REQUIRED - set(data):
        raise ValueError(f'Missing CSV columns: {sorted(missing)}')
    if not data.sentence_id.is_unique or data.text.str.strip().eq('').any():
        raise ValueError('sentence_id must be unique and text cannot be empty.')
    if min_adoption not in (2, 3):
        raise ValueError('Minimum adoption must be 2 (pilot) or 3 (implemented).')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Native v3.1 dashboard route: one complete interview per row. A reviewer
    # only needs to adjudicate 62 interview labels for its document metric.
    interviews = (data.groupby('source_file', sort=False)['text']
                  .agg(lambda lines: '\n'.join(lines)).reset_index())
    interviews.rename(columns={'text': 'Content', 'source_file': 'Source'}, inplace=True)
    interviews.to_csv(output_dir / 'interview_corpus_for_dashboard.csv', index=False,
                      encoding='utf-8-sig')
    interview_gold = gold_template(interviews, 'Content')
    interview_gold.insert(0, 'source_file', interviews.Source.to_list())
    interview_gold.to_csv(output_dir / 'interview_gold_template.csv', index=False,
                          encoding='utf-8-sig')

    # v3.1 excludes semantic-only candidates from VERIFY. Disabling semantic
    # discovery here preserves its lexicon/open VERIFY decisions, without
    # fitting a large dense TF-IDF matrix for thousands of sentence rows.
    # Optional transformer. No silent TF-IDF fallback here: a benchmark run that
    # quietly used a different model than requested would be misleading.
    emb = None
    if embed_model:
        emb = Embedder(True, log=print, model_name=embed_model)
        if emb.kind != 'sentence-transformers':
            raise SystemExit(f"Could not load '{embed_model}': {emb.error}\n"
                             'Install with: pip install -r requirements-semantic.txt '
                             '(and check the internet connection or the model name).')
        print(f'Using {emb.description}')
    use_sem = emb is not None
    settings = Settings(use_st=use_sem, embed_model=embed_model or DEFAULT_ST_MODEL,
                        semantic_budget=semantic_budget if use_sem else 0,
                        allow_next_sentence=allow_next_sentence,
                        min_adoption=min_adoption)
    hits = discover([norm(t) for t in data.text], LEXICON, settings, emb,
                    log=print if use_sem else (lambda _: None))
    interview_hits = discover([norm(t) for t in interviews.Content],
                              LEXICON, settings, emb, log=lambda _: None)
    interview_positives = {h.doc for h in interview_hits if h.adoption >= min_adoption
                           and h.practice_src != 'sem'}
    interview_audit = interview_gold[['source_file', 'doc', 'text_sha256', 'gold_verify']].copy()
    interview_audit.insert(3, 'pred_verify',
                           [int(i in interview_positives) for i in range(len(interviews))])
    interview_audit['candidate_count'] = [sum(h.doc == i for h in interview_hits)
                                          for i in range(len(interviews))]
    interview_audit.to_csv(output_dir / 'interview_audit.csv', index=False,
                           encoding='utf-8-sig')
    hit_rows = [dict(doc=h.doc, sentence_id=data.iloc[h.doc].sentence_id,
                     practice=h.practice, practice_src=h.practice_src,
                     adoption=h.adoption, cue=h.cue, modality=h.modality,
                     engine_sentence=h.sentence,
                     pred_verify=int(h.adoption >= min_adoption and h.practice_src != 'sem'),
                     sem_sim=h.sem_sim)
                for h in hits]
    candidates = pd.DataFrame(hit_rows, columns=['doc', 'sentence_id', 'practice',
        'practice_src', 'adoption', 'cue', 'modality', 'engine_sentence', 'pred_verify',
        'sem_sim'])
    if use_sem:
        sem = candidates[candidates.practice_src == 'sem'].copy()
        sem.insert(2, 'source_file', [data.iloc[d].source_file for d in sem.doc])
        sem = sem.sort_values('sem_sim', ascending=False)
        sem.to_csv(output_dir / 'semantic_candidates.csv', index=False, encoding='utf-8-sig')
        if len(sem):
            sem['phrase'] = sem.practice.str.lower()
            (sem.groupby('phrase').agg(sentences=('doc', 'nunique'),
                                       interviews=('source_file', 'nunique'),
                                       max_similarity=('sem_sim', 'max'),
                                       example=('engine_sentence', 'first'))
             .sort_values(['interviews', 'max_similarity'], ascending=False)
             .to_csv(output_dir / 'semantic_phrase_counts.csv', encoding='utf-8-sig'))
    candidates.to_csv(output_dir / 'candidate_evidence.csv', index=False, encoding='utf-8-sig')

    by_doc = candidates.groupby('doc').pred_verify.max().to_dict() if len(candidates) else {}
    audit = data.copy()
    audit.insert(0, 'doc', range(len(data)))
    audit.insert(1, 'pred_verify', [int(by_doc.get(i, 0)) for i in range(len(data))])
    audit.insert(2, 'candidate_count', [int((candidates.doc == i).sum()) for i in range(len(data))]
                 if len(candidates) else [0] * len(data))
    # Never silently promote color-derived silver labels into gold labels.
    audit['silver_comparison'] = [
        ('agreement' if str(p) == s else 'disagreement') if s in ('0', '1') else ''
        for p, s in zip(audit.pred_verify, audit.innovation_binary_silver)]
    priority_report = None
    if priority:
        scores, priority_report = priority_scores(data, emb)
        audit['priority_score'] = np.round(scores, 4)
        audit['priority_score_kind'] = np.where(
            data.innovation_binary_silver.isin(['0', '1']), 'out_of_fold_vs_silver',
            'model_on_unlabelled')
        # These transcripts repeat templated sentences across interviews ("In 2023,
        # he grew paddy rice 2 times using the ... variety"). Collapse near-identical
        # text (digits ignored) so annotators do not read one sentence 50 times;
        # `similar_sentences` says how many rows the kept row stands for.
        pool = audit[~data.innovation_binary_silver.isin(['0', '1'])].copy()
        pool['_key'] = pool.text.str.lower().str.replace(r'\d+', '#', regex=True) \
                           .str.replace(r'\s+', ' ', regex=True).str.strip()
        pool['similar_sentences'] = pool.groupby('_key')['_key'].transform('size')
        queue = (pool.sort_values('priority_score', ascending=False)
                 .drop_duplicates('_key').head(queue_size))
        queue[['sentence_id', 'source_file', 'priority_score', 'similar_sentences',
               'pred_verify', 'text', 'previous_sentence', 'next_sentence']].to_csv(
            output_dir / 'annotation_queue.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame([priority_report]).to_csv(output_dir / 'priority_report.csv',
                                               index=False, encoding='utf-8-sig')
    audit.to_csv(output_dir / 'sentence_audit.csv', index=False, encoding='utf-8-sig')

    gold = gold_template(data, 'text')
    gold.insert(0, 'sentence_id', data.sentence_id.to_list())
    gold.insert(1, 'source_file', data.source_file.to_list())
    gold['gold_verify'] = data.gold_label
    gold.to_csv(output_dir / 'gold_template_sentence.csv', index=False, encoding='utf-8-sig')

    labels = pd.to_numeric(data.gold_label, errors='coerce')
    bad = data.gold_label.ne('') & ~data.gold_label.isin(['0', '1'])
    if bad.any():
        raise ValueError(f'{int(bad.sum())} nonempty gold_label values are not 0 or 1.')
    result = {'sentences': len(data), 'interviews': data.source_file.nunique(),
              'candidates': len(candidates), 'predicted_positive': int(audit.pred_verify.sum()),
              'interview_candidates': len(interview_hits),
              'interviews_predicted_positive': len(interview_positives),
              'silver_labeled': int(data.innovation_binary_silver.isin(['0', '1']).sum()),
              'gold_labeled': int(labels.notna().sum()),
              'minimum_adoption': min_adoption}
    if priority_report is not None:
        result.update({f'priority_{k}': v for k, v in priority_report.items()
                       if k != 'note'})
    if use_sem:
        result['semantic_candidates'] = int((candidates.practice_src == 'sem').sum())
    if labels.notna().all():
        # The existing strict evaluator includes every sentence, checks hashes,
        # and counts predictions before any dashboard Top-N truncation.
        report = evaluate_document_gold(gold, data, 'text', candidates,
                                        min_adoption)
        report.details.to_csv(output_dir / 'gold_errors_sentence.csv', index=False,
                              encoding='utf-8-sig')
        result.update(tp=report.tp, fp=report.fp, fn=report.fn, tn=report.tn,
                      precision=report.precision, recall=report.recall, f1=report.f1)
    else:
        result['evaluation_status'] = 'No full-corpus F1: gold_label is incomplete.'
    pd.DataFrame([result]).to_csv(output_dir / 'run_summary.csv', index=False,
                                  encoding='utf-8-sig')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('battambang_eval'))
    ap.add_argument('--min-adoption', type=int, choices=(2, 3), default=2)
    ap.add_argument('--no-next-sentence', action='store_true')
    ap.add_argument('--embed-model', default='',
                    help='Hugging Face id or local folder; enables semantic discovery '
                         '(see: python agri_signal_engine.py --list-models)')
    ap.add_argument('--semantic-budget', type=float, default=0.02,
                    help='fraction of candidate phrases kept by semantic discovery')
    ap.add_argument('--priority', action='store_true',
                    help='add a transformer annotation-priority score and queue')
    ap.add_argument('--queue-size', type=int, default=300)
    args = ap.parse_args()
    for k, v in run(args.csv, args.out, args.min_adoption, not args.no_next_sentence,
                    args.embed_model, args.semantic_budget, args.priority,
                    args.queue_size).items():
        print(f'{k}: {v}')
    print(f'Outputs: {args.out.resolve()}')


if __name__ == '__main__':
    main()
