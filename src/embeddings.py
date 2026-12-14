"""Embedding 封装：支持本地 bge 模型 / OpenAI 兼容接口 / 演示模式哈希向量。"""
from __future__ import annotations

from openai import OpenAI

import config

_api_client: OpenAI | None = None
_local_model = None


def _get_local_model():
    """懒加载本地 Embedding 模型，首次调用时从 modelscope 下载并缓存。"""
    global _local_model
    if _local_model is None:
        from modelscope import snapshot_download
        from sentence_transformers import SentenceTransformer

        print(f"  首次运行：下载本地 Embedding 模型 {config.LOCAL_EMBEDDING_MODEL} ...")
        model_dir = snapshot_download(config.LOCAL_EMBEDDING_MODEL)
        _local_model = SentenceTransformer(model_dir)
        dim = (_local_model.get_embedding_dimension()
               if hasattr(_local_model, "get_embedding_dimension")
               else _local_model.get_sentence_embedding_dimension())
        print(f"  模型就绪，向量维度 {dim}")
    return _local_model


def _local_embed(texts: list[str]) -> list[list[float]]:
    model = _get_local_model()
    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [v.tolist() for v in vectors]


def _demo_embed(texts: list[str]) -> list[list[float]]:
    """演示模式：字符哈希向量，无需 API Key。仅用于本地效果演示。"""
    vectors = []
    for text in texts:
        vec = [0.0] * 256
        for ch in text:
            vec[ord(ch) % 256] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        vectors.append([x / norm for x in vec])
    return vectors


def _get_api_client() -> OpenAI:
    global _api_client
    if _api_client is None:
        if not config.EMBEDDING_API_KEY:
            raise RuntimeError("EMBEDDING_PROVIDER=api 时需要配置 EMBEDDING_API_KEY")
        _api_client = OpenAI(base_url=config.EMBEDDING_BASE_URL,
                             api_key=config.EMBEDDING_API_KEY)
    return _api_client


def _api_embed(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    client = _get_api_client()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = [t.replace("\n", " ") for t in texts[i:i + batch_size]]
        resp = client.embeddings.create(model=config.EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in sorted(resp.data, key=lambda x: x.index))
    return vectors


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """批量文档嵌入。"""
    if config.DEMO_MODE:
        return _demo_embed(texts)
    if config.EMBEDDING_PROVIDER == "local":
        return _local_embed(texts)
    return _api_embed(texts, batch_size)


def embed_query(query: str) -> list[float]:
    """查询嵌入。"""
    return embed_texts([query])[0]
