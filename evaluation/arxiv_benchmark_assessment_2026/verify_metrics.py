"""Independent arithmetic, join, coverage and source-integrity checks."""
import json, math, hashlib, zipfile
from pathlib import Path
from collections import defaultdict
P=Path(__file__).resolve().parent; S=P.parent/'arxiv_benchmark_2026'
def jl(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def close(a,b):assert abs(a-b)<1e-10,(a,b)
j=jl(P/'judgments.jsonl'); assert len(j)==1276
labels={(r['query_id'],r['arxiv_id']):r['grade'] for r in j}; assert len(labels)==1276
runs={(r['query_id'],r['mode']):r for r in jl(S/'results.jsonl')};assert len(runs)==120
pools=defaultdict(list)
for r in j:pools[r['query_id']].append(r['grade'])
rows=json.loads((P/'per_query_metrics.json').read_text());assert len(rows)==360
for row in rows:
 q=row['query_id']; mode=row['mode'];t=row['threshold']; run=runs[q,mode]
 gs=[labels[q,p['arxiv_id']] for p in run['results']]; denominator=sum(g>=t for g in pools[q])
 for k in [1,5,10,20]:
  ranks=[i+1 for i,g in enumerate(gs[:k]) if g>=t];count=len(ranks)
  precision=count/k;recall=count/denominator if denominator else 0
  close(row[f'P@{k}'],precision);close(row[f'pooled_Recall@{k}'],recall)
  close(row[f'pooled_F1@{k}'],2*precision*recall/(precision+recall) if precision+recall else 0)
  close(row[f'RR@{k}'],1/min(ranks) if ranks else 0);close(row[f'Success@{k}'],bool(ranks))
  close(row[f'pooled_AP@{k}'],sum(n/rank for n,rank in enumerate(ranks,1))/denominator if denominator else 0)
  close(row[f'AP_normalized@{k}'],sum(n/rank for n,rank in enumerate(ranks,1))/min(k,denominator) if denominator else 0)
  discount=[1/math.log2(r+1) for r in range(1,k+1)]
  observed=sum((2**v-1)*d for v,d in zip(gs[:k],discount));ideal=sum((2**v-1)*d for v,d in zip(sorted(pools[q],reverse=True)[:k],discount))
  close(row[f'nDCG@{k}'],observed/ideal if ideal else 0)
for agg in json.loads((P/'aggregate_metrics.json').read_text()):
 selected=[r for r in rows if r['mode']==agg['mode'] and r['threshold']==agg['threshold'] and (agg['variant']=='all' or agg['variant']==r['variant'])]
 for key in agg:
  if '@' in key:close(agg[key],sum(r[key] for r in selected)/len(selected))
with zipfile.ZipFile(S/'arxiv_hybrid_benchmark_2026.zip') as z:
 assert z.testzip() is None
 checks=z.read('arxiv_benchmark_2026/checksums.sha256').decode().splitlines()
 for line in checks:
  digest,name=line.split('  ',1)
  assert hashlib.sha256(z.read('arxiv_benchmark_2026/'+name)).hexdigest()==digest
  assert hashlib.sha256((S/name).read_bytes()).hexdigest()==digest
manifest=json.loads((S/'manifest.json').read_text())
for name,digest in manifest['source_hashes'].items():
 assert hashlib.sha256((P.parent.parent/name).read_bytes()).hexdigest()==digest,name
(P/'independent_verification.json').write_text(json.dumps(dict(passed=True,labels=1276,ranked_lists=120,metric_rows=360,all_cutoffs_thresholds_checked=True,original_export_checksums_unchanged=True,engine_source_files_unchanged=len(manifest['source_hashes'])),indent=2)+'\n')
print('PASS: 1,276 labels; 120 ranked lists; 360 metric rows; all cutoff/threshold arithmetic and aggregate averages; original ZIP checksums unchanged.')
