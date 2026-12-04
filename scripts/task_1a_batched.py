"""Batch chunks across documents while retaining per-document maximum scores."""
from itertools import islice
from time import monotonic
import heapq
import numpy as np
from task_1a_chunking import chunk_document


def score_docs_batched(model, docs, query_vectors, window, overlap, prefix, *, batch_size=16, max_chunks=None):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if query_vectors.ndim != 2 or query_vectors.shape[1] != 768:
        raise ValueError('Expected 768-dimensional query vectors')
    started=monotonic();encoding_seconds=0.0;scoring_seconds=0.0
    result={};batch=[];owners=[]
    counts={'documents':0,'chunks_encoded':0,'documents_sampled':0,'empty_documents':0,'batches':0,'batch_size':batch_size}

    def flush():
        nonlocal encoding_seconds,scoring_seconds
        if not batch:return
        start=monotonic()
        vectors=np.asarray(model.encode_document(batch,batch_size=batch_size,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
        encoding_seconds+=monotonic()-start
        if vectors.shape!=(len(batch),768) or not np.isfinite(vectors).all():
            raise ValueError('Invalid document vectors')
        start=monotonic();similarities=query_vectors@vectors.T
        for index,doc_id in enumerate(owners):
            result[doc_id]=np.maximum(result[doc_id],similarities[:,index])
        scoring_seconds+=monotonic()-start
        counts['chunks_encoded']+=len(batch);counts['batches']+=1
        batch.clear();owners.clear()

    for doc in docs:
        doc_id=doc['id']
        if doc_id in result:raise ValueError(f'Duplicate document ID: {doc_id}')
        fragments=chunk_document(doc_id,doc['content'],model.tokenizer,prefix,window,overlap)
        if max_chunks is not None:
            selected=list(islice(fragments,max_chunks+1))
            counts['documents_sampled']+=len(selected)>max_chunks
            fragments=iter(selected[:max_chunks])
        result[doc_id]=np.full(len(query_vectors),-np.inf,dtype=np.float32)
        chunks=0
        for fragment in fragments:
            batch.append(fragment['content']);owners.append(doc_id);chunks+=1
            if len(batch)==batch_size:flush()
        counts['documents']+=1
        if chunks==0:
            counts['empty_documents']+=1;del result[doc_id]
        if counts['documents']%2500==0:
            print(f"processed {counts['documents']} docs {counts['chunks_encoded']} chunks",flush=True)
    flush()
    counts['elapsed_seconds']=round(monotonic()-started,3)
    counts['encoding_seconds']=round(encoding_seconds,3)
    counts['scoring_seconds']=round(scoring_seconds,3)
    counts['mean_batch_size']=round(counts['chunks_encoded']/counts['batches'],2) if counts['batches'] else 0
    counts['chunks_per_second']=round(counts['chunks_encoded']/counts['elapsed_seconds'],2) if counts['elapsed_seconds'] else 0
    return {doc_id:scores.tolist() for doc_id,scores in result.items()},counts


class _ReverseId(str):
    def __lt__(self, other):
        return str.__gt__(self,other)


def rank_docs_batched(model, docs, query_vectors, query_groups, window, overlap, prefix, *, batch_size=16, top_k=100):
    """Stream per-document maxima into top-k heaps; query groups combine windows.

    query_groups maps query IDs to indices into query_vectors. Input vectors and
    embeddings must be normalized; the maximum is taken over windows and chunks.
    """
    if batch_size < 1 or top_k < 1: raise ValueError('batch_size and top_k must be positive')
    if query_vectors.ndim != 2 or query_vectors.shape[1] != 768 or not np.isfinite(query_vectors).all():
        raise ValueError('Expected finite 768-dimensional query vectors')
    if not query_groups or any(not indices or min(indices)<0 or max(indices)>=len(query_vectors) for indices in query_groups.values()):
        raise ValueError('Invalid query window mapping')
    heaps={q:[] for q in query_groups}
    query_ids=list(query_groups)
    group_sizes=[len(query_groups[q]) for q in query_ids]
    flat_indices=np.asarray([index for q in query_ids for index in query_groups[q]],dtype=np.intp)
    group_starts=np.asarray([0,*np.cumsum(group_sizes[:-1])],dtype=np.intp)
    batch=[];owners=[];pending={};finished=set();seen=set();start=monotonic();encode_time=0.0
    stats={'documents':0,'chunks_encoded':0,'empty_documents':0,'batches':0,'batch_size':batch_size,'top_k':top_k}

    def flush():
        nonlocal encode_time
        if batch:
            t=monotonic()
            v=np.asarray(model.encode_document(batch,batch_size=batch_size,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
            encode_time+=monotonic()-t
            if v.shape!=(len(batch),768) or not np.isfinite(v).all():raise ValueError('Invalid document vectors')
            scores=query_vectors@v.T
            for i,owner in enumerate(owners):pending[owner]=np.maximum(pending[owner],scores[:,i])
            stats['chunks_encoded']+=len(batch);stats['batches']+=1;batch.clear();owners.clear()
        for doc_id in finished:
            vals=pending.pop(doc_id)
            if not np.isfinite(vals).all():raise ValueError(f'Invalid document scores for {doc_id}')
            group_scores=np.maximum.reduceat(vals[flat_indices],group_starts)
            for q,raw_score in zip(query_ids,group_scores):
                score=float(raw_score);entry=(score,_ReverseId(doc_id));heap=heaps[q]
                if len(heap)<top_k:heapq.heappush(heap,entry)
                elif heap[0]<entry:heapq.heapreplace(heap,entry)
        finished.clear()

    for doc in docs:
        doc_id=doc['id']
        if doc_id in seen:raise ValueError(f'Duplicate document ID: {doc_id}')
        seen.add(doc_id);pending[doc_id]=np.full(len(query_vectors),-np.inf,dtype=np.float32);n=0
        for fragment in chunk_document(doc_id,doc['content'],model.tokenizer,prefix,window,overlap):
            batch.append(fragment['content']);owners.append(doc_id);n+=1
            if len(batch)==batch_size:flush()
        stats['documents']+=1
        if n:finished.add(doc_id)
        else:stats['empty_documents']+=1;del pending[doc_id]
        if stats['documents']%2500==0:print(f"processed {stats['documents']} docs {stats['chunks_encoded']} chunks",flush=True)
    flush()
    if pending:raise RuntimeError('Unfinished document batches')
    rankings={q:{str(doc):score for score,doc in heap} for q,heap in heaps.items()}
    stats['elapsed_seconds']=round(monotonic()-start,3);stats['encoding_seconds']=round(encode_time,3)
    stats['mean_batch_size']=round(stats['chunks_encoded']/stats['batches'],2) if stats['batches'] else 0
    return rankings,stats
