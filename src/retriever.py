"""混合检索：向量召回 + BM25 关键词召回 -> RRF 融合 -> 可选 Rerank 重排。"""
from __future__ import annotations

from typing import Any

import httpx
import jieba
from rank_bm25 import BM25Okapi

import config
from . import embeddings, vectorstore


def _bm25_retrieve(query: str, top_k: int) -> list[dict[str, Any]]:
    """从向量库取出全部文档，构建 BM25 索引并检索（中小规模语料够用）。"""
    collection = vectorstore.get_collection()
    if collection.count() == 0:
        return []
    data = collection.get(include=["documents", "metadatas"])
    docs, metas = data["documents"], data["metadatas"]
    tokenized = [list(jieba.cut(doc)) for doc in docs]
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(list(jieba.cut(query)))
    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{
        "content": docs[i],
        "source": metas[i].get("source", ""),
        "page": metas[i].get("page", 1),
        "bm25_score": float(scores[i]),
    } for i in ranked]


def _rrf_fuse(vector_hits: list[dict], bm25_hits: list[dict]) -> list[dict]:
    """Reciprocal Rank Fusion：按两路排名的倒数排名分数融合。"""
    fused: dict[str, dict] = {}
    for hits, key in ((vector_hits, "vector_rank"), (bm25_hits, "bm25_rank")):
        for rank, hit in enumerate(hits, start=1):
            doc_id = f"{hit['source']}#p{hit['page']}#{hit['content'][:60]}"
            item = fused.setdefault(doc_id, {**hit, key: None, "rrf_score": 0.0})
            item[key] = rank
            item["rrf_score"] += 1.0 / (config.RRF_K + rank)
    return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)


def _rerank(query: str, hits: list[dict[str, Any]], top_n: int) -> list[dict[str, Any]]:
    """调用 Rerank 接口精排；失败时降级返回原结果，保证服务可用。"""
    if not hits:
        return hits
    url = config.RERANK_BASE_URL.rstrip("/") + "/rerank"
    payload = {
        "model": config.RERANK_MODEL,
        "query": query,
        "documents": [h["content"] for h in hits],
        "top_n": min(top_n, len(hits)),
        "return_documents": False,
    }
    try:
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {config.RERANK_API_KEY}",
                     "Content-Type": "application/json"},
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        results = resp.json()["results"]
        reranked = []
        for item in results:
            idx = int(item["index"])
            hit = dict(hits[idx])
            hit["rerank_score"] = float(item.get("relevance_score", 0))
            reranked.append(hit)
        return reranked
    except Exception as exc:
        print(f"  [WARN] Rerank 失败，降级使用 RRF 结果: {exc}")
        return hits[:top_n]


def retrieve(query: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """完整检索流程，返回按相关度排序的片段列表。"""
    top_k = top_k or config.TOP_K
    if vectorstore.count() == 0:
        return []

    vec_hits = vectorstore.search_by_vector(embeddings.embed_query(query),
                                            config.CANDIDATE_K)
    bm25_hits = _bm25_retrieve(query, config.CANDIDATE_K)
    candidates = _rrf_fuse(vec_hits, bm25_hits)[:config.CANDIDATE_K]

    if config.RERANK_ENABLED:
        candidates = _rerank(query, candidates, top_k)
    return candidates[:top_k]
