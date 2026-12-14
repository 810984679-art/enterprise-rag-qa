"""文档入库 CLI： python ingest.py [--reset] [--dir data/docs]"""
from __future__ import annotations

import argparse
from pathlib import Path

import config
from src import document_loader, embeddings, splitter, vectorstore


def ingest(doc_dir: Path, reset: bool = False) -> int:
    print(f"[1/4] 解析文档：{doc_dir}")
    records = document_loader.load_documents(doc_dir)
    if not records:
        print("未找到可处理的文档（支持 .txt/.md/.pdf/.docx）")
        return 0
    print(f"      共 {len(records)} 个页面/段落")

    print(f"[2/4] 切分文本（chunk={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}）")
    chunks = splitter.split_documents(records, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    print(f"      共 {len(chunks)} 个片段")

    print(f"[3/4] 生成向量（model={config.EMBEDDING_MODEL}）")
    vectors = embeddings.embed_texts([c["content"] for c in chunks])
    print(f"      向量维度 {len(vectors[0])}")

    print("[4/4] 写入 Chroma")
    total = vectorstore.add_chunks(chunks, vectors, reset=reset)
    print(f"  ✅ 入库完成，当前知识库共 {total} 个片段")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="企业知识库文档入库")
    parser.add_argument("--dir", type=Path, default=config.DOC_DIR, help="文档目录")
    parser.add_argument("--reset", action="store_true", help="清空后重建")
    args = parser.parse_args()
    ingest(args.dir, args.reset)
