"""向量库封装：基于 Chroma 的本地持久化存储。"""
from __future__ import annotations

from typing import Any

import chromadb

import config

_client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def get_collection(reset: bool = False):
    if reset:
        try:
            _client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
    return _client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[dict[str, Any]], vectors: list[list[float]],
               reset: bool = False) -> int:
    """写入向量库。Chroma 的 metadata 只接受基础类型，这里做清洗。"""
    collection = get_collection(reset=reset)
    if not chunks:
        return collection.count()
    # 同一来源重新入库时先删旧向量，避免 id 冲突和残留
    sources = sorted({str(c["source"]) for c in chunks})
    collection.delete(where={"source": {"$in": sources}})
    metadatas = [
        {"source": str(c["source"]), "page": int(c["page"])}
        for c in chunks
    ]
    # 分批写入，避免单次请求过大
    batch = 100
    for i in range(0, len(chunks), batch):
        sl = slice(i, i + batch)
        collection.add(
            ids=[c["id"] for c in chunks[sl]],
            documents=[c["content"] for c in chunks[sl]],
            embeddings=vectors[sl],
            metadatas=metadatas[sl],
        )
    return collection.count()


def search_by_vector(query_vector: list[float], top_k: int) -> list[dict[str, Any]]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(result["documents"][0], result["metadatas"][0],
                               result["distances"][0]):
        hits.append({
            "content": doc,
            "source": meta.get("source", ""),
            "page": meta.get("page", 1),
            "vector_score": 1 - float(dist),  # cosine distance -> 相似度
        })
    return hits


def count() -> int:
    return get_collection().count()
