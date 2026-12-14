"""离线冒烟测试：无需 API Key，验证「解析 -> 切分 -> 入库 -> 混合检索」全链路。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src import document_loader, embeddings, retriever, splitter, vectorstore


def fake_embed(texts, batch_size=32):
    """用字符哈希向量代替真实 Embedding，仅用于验证链路。"""
    vectors = []
    for text in texts:
        vec = [0.0] * 128
        for ch in text:
            vec[ord(ch) % 128] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        vectors.append([x / norm for x in vec])
    return vectors


def main():
    records = document_loader.load_documents(config.DOC_DIR)
    assert records, "没有解析到文档"
    chunks = splitter.split_documents(records, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    assert chunks, "切分结果为空"

    embeddings.embed_texts = fake_embed
    embeddings.embed_query = lambda q: fake_embed([q])[0]

    total = vectorstore.add_chunks(chunks, fake_embed([c["content"] for c in chunks]),
                                   reset=True)
    assert total == len(chunks), f"入库数量不符: {total} != {len(chunks)}"

    for question in ("年休假有几天？", "出差住宿标准", "专业版价格"):
        hits = retriever.retrieve(question, top_k=3)
        assert hits, f"未召回结果: {question}"
        print(f"\nQ: {question}")
        for hit in hits:
            print(f"  [{hit['source']} p{hit['page']}] rrf={hit['rrf_score']:.4f} "
                  f"{hit['content'][:50]}...")
    print("\n✅ 离线链路测试通过")


if __name__ == "__main__":
    main()
