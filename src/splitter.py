"""文本切分：按语义分隔符递归切分，并保留重叠，避免切断上下文。"""
from __future__ import annotations

from typing import Any

# 中文场景优先按段落/句号切，再退化到字符
SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """递归切分：优先在高层级分隔符处断开，超长块再往下一级切。"""
    def _split(content: str, separators: list[str]) -> list[str]:
        if len(content) <= chunk_size:
            return [content]
        if not separators:
            return [content[i:i + chunk_size] for i in range(0, len(content), chunk_size)]

        sep = separators[0]
        if sep:
            parts = content.split(sep)
        else:
            parts = list(content)

        chunks: list[str] = []
        buffer = ""
        for part in parts:
            candidate = buffer + (sep if buffer else "") + part
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer:
                    chunks.append(buffer)
                # 单个 part 仍然超长 -> 用下一级分隔符继续切
                if len(part) > chunk_size:
                    chunks.extend(_split(part, separators[1:]))
                    buffer = ""
                else:
                    buffer = part
        if buffer:
            chunks.append(buffer)
        return [c.strip() for c in chunks if c.strip()]

    raw = _split(text, SEPARATORS)

    # 加重叠：把上一块尾部 chunk_overlap 个字符接到下一块头部
    if chunk_overlap <= 0 or len(raw) <= 1:
        return raw
    overlapped = [raw[0]]
    for prev, cur in zip(raw, raw[1:]):
        tail = prev[-chunk_overlap:]
        overlapped.append(f"{tail}\n{cur}")
    return overlapped


def split_documents(records: list[dict[str, Any]], chunk_size: int,
                    chunk_overlap: int) -> list[dict[str, Any]]:
    """对带元数据的记录切分，产物带唯一 id。"""
    chunks = []
    for idx, record in enumerate(records):
        for sub_idx, piece in enumerate(split_text(record["content"], chunk_size, chunk_overlap)):
            chunks.append({
                "id": f"{idx:04d}-{sub_idx:04d}",
                "content": piece,
                "source": record["source"],
                "page": record["page"],
            })
    return chunks
