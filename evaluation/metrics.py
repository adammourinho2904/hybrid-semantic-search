"""Metrics against shared graded qrels. Unjudged papers count as zero, explicitly provisional."""
import math

def evaluate(ids, candidates, judgments, k=10, relevant_threshold=2):
    top=ids[:k]
    relevant={pid for pid,grade in judgments.items() if grade>=relevant_threshold}
    gains=[(2**judgments.get(pid,0)-1)/math.log2(rank+2) for rank,pid in enumerate(top)]
    ideal=sum((2**grade-1)/math.log2(rank+2) for rank,grade in enumerate(sorted(judgments.values(),reverse=True)[:k]))
    matched=sum(pid in relevant for pid in top)
    return {
        'precision_at_k':matched/k,
        'ndcg_at_k':sum(gains)/ideal if ideal else None,
        'mrr_at_k':next((1/(rank+1) for rank,pid in enumerate(top) if pid in relevant),0) if relevant else None,
        'pooled_recall_at_k':matched/len(relevant) if relevant else None,
        'candidate_pooled_recall':len(set(candidates)&relevant)/len(relevant) if relevant else None,
        'judged_at_k':sum(pid in judgments for pid in top),
        'coverage_at_k':sum(pid in judgments for pid in top)/min(k,len(top)) if top else 0,
        'returned_at_k':len(top),'known_relevant':len(relevant),
        'provisional':any(pid not in judgments for pid in top),
    }

def fuse(bm25,dense,k=60,bm25_weight=1,dense_weight=1):
    scores={}; ranks={}
    for name,items,weight in [('bm25',bm25,bm25_weight),('dense',dense,dense_weight)]:
        seen=set();rank=0
        if weight==0:continue
        for item in items:
            pid=item['doc_id']
            if pid in seen:continue
            seen.add(pid);rank+=1
            scores[pid]=scores.get(pid,0)+weight/(k+rank)
            ranks.setdefault(pid,{})[name]=rank
    return [{'doc_id':pid,'score':score,'ranks':ranks[pid]} for pid,score in sorted(scores.items(),key=lambda x:(-x[1],x[0]))]
