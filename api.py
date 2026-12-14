"""FastAPI 服务： uvicorn api:app --reload --port 8000"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel, Field

import config
from src import document_loader, embeddings, qa_chain, splitter, vectorstore

app = FastAPI(title="企业知识库 RAG 服务", version="1.0.0")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")
    top_k: int | None = Field(default=None, ge=1, le=20, description="召回片段数")


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    hit_count: int


@app.get("/api/health")
def health():
    return {"status": "ok", "chunks": vectorstore.count(),
            "llm_model": config.LLM_MODEL, "embedding_model": config.EMBEDDING_MODEL}


@app.post("/api/query", response_model=QueryResponse)
def query(req: QueryRequest):
    return qa_chain.answer(req.question, req.top_k)


@app.post("/api/ingest")
async def ingest_file(file: UploadFile = File(...)):
    """上传单个文档并入库。"""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in document_loader.SUPPORTED_SUFFIXES:
        return {"error": f"不支持的文件类型: {suffix}"}

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    try:
        records = document_loader.LOADERS[suffix](tmp_path)
        for record in records:
            record["source"] = file.filename or tmp_path.name
        chunks = splitter.split_documents(records, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        vectors = embeddings.embed_texts([c["content"] for c in chunks])
        total = vectorstore.add_chunks(chunks, vectors)
        return {"filename": file.filename, "chunks_added": len(chunks), "total": total}
    finally:
        tmp_path.unlink(missing_ok=True)


@app.delete("/api/kb")
def reset_kb():
    vectorstore.get_collection(reset=True)
    return {"status": "cleared"}
