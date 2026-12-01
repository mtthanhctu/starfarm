"""Audit candidate and VERIFY decisions on the multi-sentence Battambang pool.

Only an independently completed --gold file enables precision/recall/F1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # repo root -> `agrisignal` importable
from agrisignal.agri_signal_engine import A_MENTION, Settings, mine


HERE=Path(__file__).resolve().parent
DEFAULT_DATA=HERE/'data'/'AgriSignal_Battambang_semantic_evaluation_pool.csv'
LEXICON=HERE.parent/'agrisignal'/'lexicons'/'battambang.json'


def digest(text):
    return hashlib.sha256(unicodedata.normalize('NFC',str(text)).strip().encode('utf-8')).hexdigest()


def make_template(data):
    return pd.DataFrame({'unit_id':data.unit_id,
                         'Source':data.Source,
                         'text_sha256':data.Content.map(digest),
                         'Content':data.Content,
                         'annotation_colors':data.annotation_colors,
                         'annotated_evidence':data.annotated_evidence,
                         'review_group':data.review_group,
                         'preceding_context':data.preceding_context,
                         'following_context':data.following_context,
                         'gold_signal':['']*len(data),
                         'gold_verify':['']*len(data),
                         'gold_category':['']*len(data),
                         'annotator_notes':['']*len(data)})


def checked_gold(gold, expected):
    necessary={'unit_id','Source','text_sha256','gold_signal','gold_verify'}
    if missing:=necessary-set(gold):raise ValueError(f'Missing Gold columns: {sorted(missing)}')
    if len(gold)!=len(expected) or gold.unit_id.duplicated().any() or set(gold.unit_id)!=set(expected.unit_id):
        raise ValueError('Gold must contain each unit_id exactly once, including undetected units.')
    actual=gold.set_index('unit_id').loc[expected.unit_id].reset_index()
    if not actual[['Source','text_sha256']].eq(expected[['Source','text_sha256']]).all().all():
        raise ValueError('Gold text/source hash does not match the frozen corpus.')
    for col in ('gold_signal','gold_verify'):
        if not actual[col].isin(['0','1']).all():
            raise ValueError(f'Every {col} must be 0 or 1; no partial Gold F1.')
    return actual


def score(y,p):
    y=y.astype(int);p=p.astype(int)
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel().tolist()
    precision,recall,f1,_=precision_recall_fscore_support(y,p,average='binary',zero_division=0)
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=float(precision),
                recall=float(recall),f1=float(f1))


def run(input_path=DEFAULT_DATA,output_dir=Path('semantic_eval_output'),gold_path=None):
    data=pd.read_csv(input_path,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    required={'unit_id','Content','Source','gold_signal','gold_verify','source_signal_silver'}
    if missing:=required-set(data):raise ValueError(f'Missing data columns: {sorted(missing)}')
    if data.unit_id.duplicated().any() or data.Content.str.strip().eq('').any():
        raise ValueError('Unit IDs must be unique and Content nonempty.')
    output_dir.mkdir(parents=True,exist_ok=True)
    expected=make_template(data)
    expected.to_csv(output_dir/'gold_review_template.csv',index=False,encoding='utf-8-sig')
    terms=json.loads(LEXICON.read_text(encoding='utf-8'))
    # Exactly the same default gate and Battambang additions as the UI.
    _,_,_,_,meta=mine(data,'Content',Settings(top_n=max(2000,len(data)*3),
        use_st=False,semantic_budget=0,min_adoption=2),src_col='Source',
        lexicon_extra=terms,log=lambda _:None)
    feats=meta.get('_feats',pd.DataFrame())
    candidates=feats.loc[:,['doc','practice','practice_src','adoption',
        'implemented_cue','modality','sentence','verify_eligible']].copy() if not feats.empty else pd.DataFrame()
    if not candidates.empty:
        candidates.insert(1,'unit_id',data.iloc[candidates.doc.astype(int)].unit_id.to_numpy())
    candidates.to_csv(output_dir/'detected_practices.csv',index=False,encoding='utf-8-sig')
    # DISCOVER can also contain mentions or plans. This broad candidate gate
    # is an explicitly defined screening task, not a verified-innovation label.
    c_docs=set(feats.loc[(feats.adoption>=A_MENTION)&feats.practice_src.ne('sem'),'doc'].astype(int)) if not feats.empty else set()
    v_docs=set(feats.loc[feats.verify_eligible.eq(1),'doc'].astype(int)) if not feats.empty else set()
    audit=data[['unit_id','Source','Content','sentence_ids','review_group',
                'annotation_colors','annotated_evidence','source_signal_silver',
                'preceding_context','following_context']].copy()
    audit.insert(0,'doc',range(len(data)))
    audit['pred_candidate']=[int(i in c_docs) for i in range(len(data))]
    audit['pred_verify']=[int(i in v_docs) for i in range(len(data))]
    audit.to_csv(output_dir/'unit_prediction_audit.csv',index=False,encoding='utf-8-sig')
    summary={'units':len(data),'interviews':data.Source.nunique(),
             'color_target_units':int(data.source_signal_silver.eq('1').sum()),
             'pred_candidate_units':len(c_docs),'pred_verify_units':len(v_docs),
             'gold_status':'missing; complete every unit in gold_review_template.csv'}
    if gold_path:
        gold=pd.read_csv(gold_path,encoding='utf-8-sig',dtype=str,keep_default_na=False)
        gold=checked_gold(gold,expected)
        summary['gold_status']='complete; metrics conditional on selected semantic pool'
        summary.update({f'signal_{k}':v for k,v in score(gold.gold_signal,audit.pred_candidate).items()})
        summary.update({f'verify_{k}':v for k,v in score(gold.gold_verify,audit.pred_verify).items()})
        audit['gold_signal']=gold.gold_signal.to_list()
        audit['gold_verify']=gold.gold_verify.to_list()
        audit['candidate_outcome']=['TP' if p and y=='1' else 'FP' if p else 'FN' if y=='1' else 'TN'
                                    for p,y in zip(audit.pred_candidate,gold.gold_signal)]
        audit['verify_outcome']=['TP' if p and y=='1' else 'FP' if p else 'FN' if y=='1' else 'TN'
                                 for p,y in zip(audit.pred_verify,gold.gold_verify)]
        audit.to_csv(output_dir/'gold_error_audit.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([summary]).to_csv(output_dir/'run_summary.csv',index=False,encoding='utf-8-sig')
    return summary


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=DEFAULT_DATA)
    ap.add_argument('--out',type=Path,default=Path('semantic_eval_output'))
    ap.add_argument('--gold',type=Path,help='Completed gold_review_template.csv')
    args=ap.parse_args()
    print(json.dumps(run(args.input,args.out,args.gold),indent=2))
