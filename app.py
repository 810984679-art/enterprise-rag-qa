"""Streamlit 前端： streamlit run app.py"""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

import config
from src import qa_chain, vectorstore

st.set_page_config(page_title="企业知识库问答", page_icon="📚", layout="wide")
st.title("📚 企业知识库智能问答")
st.caption("RAG · 混合检索 · 引用溯源")

# ---------- 侧边栏 ----------
with st.sidebar:
    st.header("知识库管理")
    st.markdown(f"- 向量模型：`{config.EMBEDDING_MODEL}`")
    st.markdown(f"- 生成模型：`{config.LLM_MODEL}`")
    st.markdown(f"- 重排序：{'开启' if config.RERANK_ENABLED else '关闭'}")
    st.markdown(f"- 当前片段数：**{vectorstore.count()}**")

    st.divider()
    uploaded = st.file_uploader("上传文档入库", type=["txt", "md", "pdf", "docx"],
                                help="上传后立即解析并加入知识库")
    if uploaded and st.button("加入知识库", use_container_width=True):
        with st.spinner("解析并向量化中..."):
            suffix = Path(uploaded.name).suffix
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = Path(tmp.name)
            try:
                # 单独入库这个文件，避免把整个临时目录都吃进来
                from src import document_loader, embeddings, splitter
                records = document_loader.LOADERS[suffix.lower()](tmp_path)
                # 统一用上传时的文件名作为来源，便于溯源和覆盖更新
                for record in records:
                    record["source"] = uploaded.name
                chunks = splitter.split_documents(records, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
                vectors = embeddings.embed_texts([c["content"] for c in chunks])
                vectorstore.add_chunks(chunks, vectors)
                st.success(f"已入库 {len(chunks)} 个片段")
                st.rerun()
            except Exception as exc:
                st.error(f"入库失败：{exc}")
            finally:
                tmp_path.unlink(missing_ok=True)

    if st.button("清空知识库", use_container_width=True):
        vectorstore.get_collection(reset=True)
        st.warning("已清空")
        st.rerun()

# ---------- 主对话区 ----------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for src in msg.get("sources", []):
            with st.expander(f"[{src['index']}] {src['source']} · 第 {src['page']} 页 · 相关度 {src['score']}"):
                st.text(src["content"])

if question := st.chat_input("输入你的问题，例如：年休假有几天？"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if vectorstore.count() == 0:
            st.info("知识库还是空的，请先在左侧上传文档，或运行 `python ingest.py`。")
        else:
            with st.spinner("检索中..."):
                result = qa_chain.answer(question)
            st.markdown(result["answer"])
            for src in result["sources"]:
                with st.expander(f"[{src['index']}] {src['source']} · 第 {src['page']} 页 · 相关度 {src['score']}"):
                    st.text(src["content"])
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
            })
