"""RAG 问答链：拼接上下文 -> 调用 LLM -> 提取答案与引用来源。"""
from __future__ import annotations

from typing import Any

from openai import OpenAI

import config
from . import retriever

_client: OpenAI | None = None

SYSTEM_PROMPT = """你是企业知识库助手。请严格依据提供的【参考资料】回答问题，遵守以下规则：
1. 只使用参考资料中的信息，不要编造；资料中没有的内容，明确回答"根据现有资料无法回答"。
2. 每个结论后用 [编号] 标注引用的资料序号，例如：年休假为 5 天 [1]。
3. 回答简洁、条理清晰，必要时用列表。
4. 不要提及"参考资料""片段"等内部字眼，直接给出答案。"""

USER_TEMPLATE = """【参考资料】
{context}

【用户问题】
{question}

请根据上述资料回答，并在每个结论后标注引用编号。"""


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        if not config.LLM_API_KEY:
            raise RuntimeError("缺少 LLM_API_KEY，请在 .env 中配置")
        _client = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    return _client


def _build_context(hits: list[dict[str, Any]]) -> tuple[str, list[dict]]:
    blocks, sources = [], []
    for i, hit in enumerate(hits, start=1):
        blocks.append(f"[{i}] 来源：{hit['source']}（第 {hit.get('page', 1)} 页）\n{hit['content']}")
        sources.append({
            "index": i,
            "source": hit["source"],
            "page": hit.get("page", 1),
            "content": hit["content"],
            "score": round(hit.get("rerank_score") or hit.get("rrf_score", 0), 4),
        })
    return "\n\n".join(blocks), sources


def _demo_answer(question: str, hits: list[dict[str, Any]]) -> str:
    """演示模式：从检索片段中按关键词命中抽取句子，不调用大模型。"""
    import re
    import jieba

    stop = {"的", "了", "是", "吗", "呢", "多少", "几", "什么", "怎么", "如何",
            "有", "和", "在", "请问", "一下", "？", "?", "，", "。"}
    keywords = [w for w in jieba.lcut(question) if len(w) > 1 and w not in stop]

    candidates = []
    for hit in hits:
        for sentence in re.split(r"[。！？\n]", hit["content"]):
            sentence = sentence.strip()
            if len(sentence) < 5:
                continue
            score = sum(1 for kw in keywords if kw in sentence)
            if score:
                candidates.append((score, sentence))
    candidates.sort(key=lambda x: -x[0])

    if not candidates:
        preview = hits[0]["content"][:300].strip()
        return f"（演示模式）为您找到以下相关资料：\n\n{preview}..."

    lines = [s for _, s in candidates[:3]]
    prefix = "⚠️ 演示模式（规则抽取，非大模型生成）\n\n"
    return prefix + "\n".join(f"- {line}。" for line in lines)


def answer(question: str, top_k: int | None = None) -> dict[str, Any]:
    """输入问题，返回 {'answer': str, 'sources': [...], 'hit_count': int}。"""
    hits = retriever.retrieve(question, top_k)
    if not hits:
        return {"answer": "知识库中暂无内容，请先导入文档。", "sources": [], "hit_count": 0}

    context, sources = _build_context(hits)
    if config.DEMO_MODE:
        return {"answer": _demo_answer(question, hits),
                "sources": sources, "hit_count": len(hits)}
    resp = _get_client().chat.completions.create(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question)},
        ],
    )
    return {
        "answer": resp.choices[0].message.content.strip(),
        "sources": sources,
        "hit_count": len(hits),
    }
