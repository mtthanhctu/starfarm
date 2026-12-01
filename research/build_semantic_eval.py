"""Build source-grounded, multi-sentence Battambang review units.

Uses the sentence/span extraction from the previously available ZIP. No gold
labels are inferred from document colors or from the candidate screen.
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


ROOT = Path(__file__).resolve().parent
INPUT = ROOT/'data'/'AgriSignal_Battambang_sentence_annotations.csv'
OUTPUT = ROOT/'data'/'AgriSignal_Battambang_semantic_evaluation_pool.csv'
SOURCE_ARCHIVE = 'battambang_data(1).zip'
CHANGE = re.compile(r'\b(before|after|now|since|started?|stopped?|no longer|never|changed?|switched?|replaced?|removed?|tried|tested|experiment(?:ed)?|new|first time|instead|adopt(?:ed)?|introduced?|from .{1,65} to)\b', re.I)
TARGET = re.compile(r'\b(variet(?:y|ies)|sra ngae|sen kro|\bOM\s*\d+|cover crop|sunn hemp|mung bean|top\s?soil|level(?:ling|ing)|rice cycles?|fertiliz|pesticid|biopesticid|soil fertility|irrigat|water management|pest management|diversif|transplant|drone|pond|FWUC|cooperative|rice plot)\b', re.I)
FARM = re.compile(r'\b(farm|field|farmer|grow|grew|grown|plant|planted|cultivat|rice|paddy|crop|water|soil|pest|seed|harvest|variet|fertiliz|irrigat|canal|livestock|fish|FWUC|cooperative)\w*', re.I)
TRIVIAL = re.compile(r'^(?:interview|photography|village:|date:|figure\s*\d+|photo\s*\d+|picture\s*\d+|plot\s*\d+\s*:?)\s*$',re.I)
PRONOUN = re.compile(r'^(?:he|she|they|it|this|that|then|afterwards|moreover|however|onward)\b',re.I)


def latent_vectors(sentences):
    """Unsupervised LSA sentence vectors, fitted only to source transcript text."""
    tfidf=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=25000,
                          stop_words='english',sublinear_tf=True)
    x=tfidf.fit_transform([s['text'] for s in sentences])
    svd=TruncatedSVD(n_components=min(64,x.shape[1]-1),random_state=42)
    dense=normalize(svd.fit_transform(x))
    return {s['sentence_id']:dense[i] for i,s in enumerate(sentences)}


def split_long(block, vectors):
    """Cut long paragraphs at the weakest adjacent semantic continuity."""
    if len(block)<=5:return [block]
    result=[]; cursor=0
    while cursor<len(block):
        remaining=len(block)-cursor
        if remaining<=5:take=remaining
        else:
            choices=[n for n in range(3,6) if remaining-n>=2]
            take=min(choices,key=lambda n:float(vectors[block[cursor+n-1]['sentence_id']] @
                                              vectors[block[cursor+n]['sentence_id']]))
        result.append(block[cursor:cursor+take]);cursor+=take
    return result


def build_units(sentences,vectors):
    by_doc=defaultdict(lambda:defaultdict(list))
    for x in sentences:by_doc[x['source_file']][int(x['paragraph_index'])].append(x)
    units=[]
    for doc,pars in by_doc.items():
        parts=[(pid,chunk) for pid, ss in sorted(pars.items()) for chunk in split_long(ss,vectors)]
        i=0
        while i<len(parts):
            pid, group=parts[i]
            # Merge a short follow-up paragraph only if locally coherent.
            # No color crosses interview boundaries; no fabricated bridging text.
            if len(group)==1 and i+1<len(parts) and len(parts[i+1][1])<=2:
                n_pid, following=parts[i+1]
                a,b=group[-1],following[0]
                sim=float(vectors[a['sentence_id']]@vectors[b['sentence_id']])
                if n_pid==pid+1 and (sim>=.36 or
                   (PRONOUN.search(b['text']) and TARGET.search(a['text']+b['text']) and sim>=.22)):
                    group=group+following;i+=1
            units.append(group)
            i+=1
    return units


def prepare(block):
    content=' '.join(s['text'] for s in block)
    colors=sorted({c for s in block for c in s['colors'].split('|') if c})
    annotated=[];evidence=[];offset=0
    for s in block:
        for span in json.loads(s['annotated_spans']):
            item={k:span[k] for k in ('color','text')}
            item['start']=offset+span['start'];item['end']=offset+span['end']
            assert content[item['start']:item['end']]==item['text']
            annotated.append(item)
            if span['color'] in ('YELLOW','RED') and span['text'].strip():
                evidence.append(span['text'].strip())
        offset+=len(s['text'])+1
    c=set(colors)
    if c&{'YELLOW','RED'}: group='color_target'
    elif 'GREY' in c or 'PURPLE' in c: group='context_or_change'
    elif CHANGE.search(content) and TARGET.search(content):group='implicit_practice_change'
    else:group='agricultural_hard_negative_review'
    return dict(Content=content,Source=block[0]['source_file'],
        unit_id=block[0]['sentence_id']+'--'+block[-1]['sentence_id'],
        sentence_ids='|'.join(s['sentence_id'] for s in block),
        paragraph_ids='|'.join(dict.fromkeys(s['paragraph_index'] for s in block)),
        sentence_count=len(block),source_archive=SOURCE_ARCHIVE,
        annotation_colors='|'.join(colors),
        color_spans=json.dumps(annotated,ensure_ascii=False),
        annotated_evidence=' | '.join(dict.fromkeys(evidence)),
        review_group=group,
        source_signal_silver='1' if group=='color_target' else '',
        preceding_context='',following_context='',
        gold_signal='',gold_verify='',review_notes='')


def selection_score(u):
    t=u['Content'];cs=set(u['annotation_colors'].split('|'))
    return (4*bool(TARGET.search(t))+3*bool(CHANGE.search(t))+
            2*bool(cs&{'GREY','PURPLE'})+int(len(t)>70)+
            3*bool(re.search(r'\b(cover crop|top\s?soil|Sra Ngae|FWUC|rice cycle)\b',t,re.I))
            -2*bool(re.search(r'\b(photo|picture|interview|cost|price|riels)\b',t,re.I)))


def main():
    sentences=list(csv.DictReader(INPUT.open(encoding='utf-8-sig',newline='')))
    by_doc=defaultdict(list)
    for s in sentences:by_doc[s['source_file']].append(s)
    location={s['sentence_id']:(doc,i) for doc,ss in by_doc.items()
              for i,s in enumerate(ss)}
    vectors=latent_vectors(sentences)
    units=[prepare(x) for x in build_units(sentences,vectors)]
    selected=[];pool=[]
    for u in units:
        t=u['Content']
        if u['review_group']!='color_target' and (
           len(t.strip())<25 or TRIVIAL.match(t.strip()) or not FARM.search(t)):
            continue
        pool.append(u)
        if u['review_group']=='color_target':selected.append(u)
        elif u['review_group']=='context_or_change' and (TARGET.search(t) or CHANGE.search(t)):
            selected.append(u)
        elif u['review_group']=='implicit_practice_change':selected.append(u)
    # Keep source-diverse, topical routine examples. Evaluators need hard
    # negatives to test precision, but their labels remain for expert review.
    chosen={x['unit_id'] for x in selected}
    negative=[u for u in pool if u['unit_id'] not in chosen and
              u['review_group']=='agricultural_hard_negative_review' and TARGET.search(u['Content'])]
    negative.sort(key=lambda u:(-selection_score(u),u['unit_id']))
    per_source=Counter()
    for u in negative:
        if per_source[u['Source']]>=8 or len(selected)>=1500:continue
        selected.append(u);per_source[u['Source']]+=1
    selected.sort(key=lambda u:(u['Source'],u['unit_id']))
    for u in selected:
        first,last=u['sentence_ids'].split('|')[0],u['sentence_ids'].split('|')[-1]
        doc,i=location[first];_,j=location[last]
        u['preceding_context']=by_doc[doc][i-1]['text'] if i else ''
        u['following_context']=by_doc[doc][j+1]['text'] if j+1<len(by_doc[doc]) else ''
    assert len({u['unit_id'] for u in selected})==len(selected)
    with OUTPUT.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
    print('source_sentences',len(sentences),'all_units',len(units),
          'agricultural_pool',len(pool),'selected',len(selected),
          'interviews',len({u['Source'] for u in selected}))
    print('groups',dict(Counter(u['review_group'] for u in selected)))
    print('sentence_count',dict(Counter(u['sentence_count'] for u in selected)))
    print('size',OUTPUT.stat().st_size)


if __name__=='__main__':main()
