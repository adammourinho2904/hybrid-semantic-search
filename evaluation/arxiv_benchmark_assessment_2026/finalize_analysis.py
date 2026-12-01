"""Audit sensitivity, interpretation and reproducible package; run after compute_metrics.py."""
from pathlib import Path
import json,csv,runpy,hashlib,zipfile
import numpy as np
P=Path(__file__).resolve().parent; S=P.parent/'arxiv_benchmark_2026'
def jl(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def dump(name,x):(P/name).write_text(json.dumps(x,indent=2)+'\n')
def csvout(name,rows):
 with (P/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 ns=runpy.run_path(str(P/'compute_metrics.py')); metric=ns['metrics']; modes=ns['MODES']
 labels=jl(P/'judgments.jsonl'); primary={(x['query_id'],x['paper_label']):x for x in labels}; initial=json.loads((P/'audit_initial.json').read_text()); assert len(initial)==24
 reasons={('G03E','P20'):'Retain grade1: the abstract uses learned query-containment rates and does not establish the requested unlabeled dependent-column joint distribution approach; this is an adjacent cardinality method.',('G03N','P14'):'Retain grade1: learning monotone variable relationships is adjacent dependency-learning background, although it does not answer database cardinality.',('G10E','P24'):'Retain grade0: architectural history shares the pyramid object but offers no evidence about non-invasive internal imaging or muon measurement.',('G11E','P45'):'Retain grade1: avalanche sensing is the demonstrated outcome; earthquake signals are mentioned but the abstract does not develop earthquake detection or monitoring.'}
 audit=[]
 for x in initial:
  j=primary[x['query_id'],x['paper_label']]
  audit.append(dict(x,primary_grade=j['grade'],exact_agreement=x['audit_grade']==j['grade'],binary_agreement=(x['audit_grade']>=2)==(j['grade']>=2),final_grade=j['grade'],adjudication=reasons.get((x['query_id'],x['paper_label']),'Initial spot assessment agrees with primary grade.')))
 dump('audit_results.json',dict(sample_n=24,selection='One random canonical ID per query; random.Random("audit42:"+query_id), IDs sorted',exact_agreement=sum(x['exact_agreement'] for x in audit)/24,binary_agreement=sum(x['binary_agreement'] for x in audit)/24,independence_limit='Same AI system, not independent human judges',decisions=audit))
 gs={(x['query_id'],x['arxiv_id']):x['grade'] for x in labels}; alternative=dict(gs)
 for x in audit:alternative[x['query_id'],primary[x['query_id'],x['paper_label']]['arxiv_id']]=x['audit_grade']
 queries=json.loads((S/'queries.json').read_text()); qmap={q['query_id']:q for q in queries};runs=jl(S/'results.jsonl'); aggregate=json.loads((P/'aggregate_metrics.json').read_text())
 sensitivity=[]
 for variant in ['natural','expert','all']:
  for mode in modes:
   ms=[]
   for run in runs:
    if run['mode']!=mode or (variant!='all' and qmap[run['query_id']]['variant']!=variant):continue
    qid=run['query_id'];pool=[v for (q,_),v in alternative.items() if q==qid]; top=[alternative[qid,x['arxiv_id']] for x in run['results']]
    ms.append(metric(top,pool,10))
   a=next(a for a in aggregate if a['mode']==mode and a['variant']==variant and a['threshold']==2)
   row=dict(variant=variant,mode=mode)
   for key in ['P@10','nDCG@10','RR@10','pooled_AP@10']:
    row[key+'_primary']=a[key];row[key+'_audit_alternative']=float(np.mean([m[key] for m in ms]));row[key+'_delta']=row[key+'_audit_alternative']-a[key]
   sensitivity.append(row)
 csvout('audit_sensitivity.csv',sensitivity)
 # Inspect matched E/N overlaps for large grade changes (a diagnostic, not automatic relabeling).
 shared=[]
 for g in sorted({q['group_id'] for q in queries}):
  e={x['arxiv_id']:x for x in labels if x['query_id']==g+'E'};n={x['arxiv_id']:x for x in labels if x['query_id']==g+'N'}
  for pid in sorted(e.keys()&n.keys()):
   if abs(e[pid]['grade']-n[pid]['grade'])>1:shared.append(dict(group=g,arxiv_id=pid,expert_grade=e[pid]['grade'],natural_grade=n[pid]['grade'],expert_rationale=e[pid]['rationale'],natural_rationale=n[pid]['rationale']))
 dump('large_wording_grade_differences.json',shared)
 report=(P/'evaluation_report.md').read_text(); marker='## Interpretation and spot audit'
 if marker in report:report=report.split(marker)[0]
 lines=['## Interpretation and spot audit','']
 for v in ['natural','expert']:
  selected=[a for a in aggregate if a['variant']==v and a['threshold']==2];best=max(selected,key=lambda a:a['nDCG@10']); bm=next(a for a in selected if a['mode']=='bm25'); q=next(a for a in selected if a['mode']=='qwen');sp=next(a for a in selected if a['mode']=='specter');h=next(a for a in selected if a['mode']=='hybrid_qwen')
  lines += [f"On {v} wording, the highest observed mean nDCG@10 belongs to **{best['mode']} ({best['nDCG@10']:.3f})**. Qwen dense P@10 is {q['P@10']:.3f}, BM25 {bm['P@10']:.3f}, SPECTER {sp['P@10']:.3f}, and BM25+Qwen {h['P@10']:.3f}. These describe this curated sample and these AI judgments; consult paired intervals before treating small differences as established.",'']
 lines += ['The 24-paper fixed spot audit initially agreed exactly on 20/24 grades (83.3%) and on binary relevance in 22/24 (91.7%). Four one-grade disagreements were re-read and the primary labels retained, with decisions saved in `audit_results.json`. This is a small same-system AI consistency check, not a human agreement estimate. `audit_sensitivity.csv` also recalculates primary scores using the initial alternative audit grades, so the consequences of retaining those labels remain visible.','', 'The main boundary decisions were whether containment-based cardinality estimation met the unsupervised dependent-column requirement, whether general dependency learning was adjacent background, whether pyramid architecture alone helped muon imaging, and whether avalanche sensing demonstrated earthquake monitoring.','', 'Assessment completion and source hashes are in `assessment_manifest.json` / `source_hashes.json`. Per-paper rationales and every full abstract are in `judged_papers_full_abstracts.md`. `large_wording_grade_differences.json` records shared E/N papers whose grades differ by more than one; wording can change relevance and this diagnostic never automatically overwrites grades.','', 'Reproduce: run `compute_metrics.py`, `verify_metrics.py`, then `finalize_analysis.py` with the project virtualenv Python. Primary grade files and the original export are the inputs.','']
 (P/'evaluation_report.md').write_text(report+'\n'.join(lines))
 files=sorted(p for p in P.rglob('*') if p.is_file() and p.suffix!='.zip' and '__pycache__' not in p.parts and p.name!='checksums.sha256')
 (P/'checksums.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(P))+'\n' for p in files))
 archive=P/'arxiv_benchmark_assessed_2026.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in files+[P/'checksums.sha256']:z.write(p,P.name+'/'+str(p.relative_to(P)))
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  for p in files:assert hashlib.sha256(z.read(P.name+'/'+str(p.relative_to(P)))).hexdigest()==hashlib.sha256(p.read_bytes()).hexdigest()
 print('Assessed package:',archive,'bytes',archive.stat().st_size)
 print('Large shared-paper wording grade differences:',len(shared))
if __name__=='__main__':main()
