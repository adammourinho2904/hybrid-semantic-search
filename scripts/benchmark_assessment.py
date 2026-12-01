"""Strict assembly of a shared judgment set; no inferred/default relevance labels."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/full_benchmark_v1'

def load(path):return json.loads(path.read_text())

def assessment(topic_id):
    pool=load(OUT/'pools'/f'{topic_id}.json')
    papers={p['doc_id']:p for p in pool['papers']}
    judgments=load(OUT/'judgments'/f'{topic_id}.json')
    assert set(papers)==set(judgments),(topic_id,'incomplete final pool judgments')
    tail=load(OUT/'tail_samples'/f'{topic_id}.json')
    tj=load(OUT/'tail_judgments'/f'{topic_id}.json')
    assert set(tj)=={p['doc_id'] for p in tail['papers']},(topic_id,'incomplete tail sample')
    assert not set(papers)&set(tj)
    papers.update({p['doc_id']:p for p in tail['papers']});judgments.update(tj)
    if topic_id=='T10':
        extra=load(OUT/'D04.additional_pool.json')
        ej=load(OUT/'D04.additional_judgments.json')
        assert set(ej)=={p['doc_id'] for p in extra['papers']}
        extra_papers={p['doc_id']:p for p in extra['papers']}
        for pid in set(papers)&set(ej):
            assert papers[pid]['abstract']==extra_papers[pid]['abstract']
            assert judgments[pid]['grade']==ej[pid]['grade'],(topic_id,pid,'conflicting duplicate label')
        for pid,label in ej.items():
            if pid not in judgments:judgments[pid]=label;papers[pid]=extra_papers[pid]
    assert set(papers)==set(judgments)
    for pid,label in judgments.items():
        assert type(label['grade']) is int and 0<=label['grade']<=3 and label['reason'].strip()
        assert label['depth'].lower() in ('full abstract','full stored abstract'),(topic_id,pid,label)
        digest=hashlib.sha256(papers[pid]['abstract'].encode()).hexdigest()
        if 'abstract_sha256' in label:assert label['abstract_sha256']==digest
    return pool['topic'],papers,judgments
