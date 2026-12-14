"""文档解析层：把 PDF / Word / Markdown / TXT 统一转成带来源元数据的文本块。"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".docx"}


def _clean(text: str) -> str:
    """基础清洗：统一换行、去掉多余空白行、压缩连续空格。"""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    cleaned = "\n".join(lines)
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    return cleaned.strip()


def load_txt(path: Path) -> list[dict]:
    return [{"content": _clean(path.read_text(encoding="utf-8")),
             "source": path.name, "page": 1}]


def load_md(path: Path) -> list[dict]:
    # 这里直接当纯文本处理；如需保留标题层级，可接入 markdown-it 解析后按标题切分
    return load_txt(path)


def load_pdf(path: Path) -> list[dict]:
    import fitz  # PyMuPDF
    doc = fitz.open(path)
    records = []
    for page_no, page in enumerate(doc, start=1):
        text = _clean(page.get_text("text"))
        if text:
            records.append({"content": text, "source": path.name, "page": page_no})
    doc.close()
    return records


def load_docx(path: Path) -> list[dict]:
    from docx import Document
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return [{"content": _clean("\n".join(parts)), "source": path.name, "page": 1}]


LOADERS = {".txt": load_txt, ".md": load_md, ".pdf": load_pdf, ".docx": load_docx}


def load_documents(input_dir: Path) -> list[dict]:
    """递归加载目录下所有支持的文档。"""
    results: list[dict] = []
    files: Iterable[Path] = sorted(p for p in input_dir.rglob("*")
                                   if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
    for path in files:
        try:
            records = LOADERS[path.suffix.lower()](path)
            results.extend(r for r in records if r["content"])
            print(f"  [OK] {path.name} -> {len(records)} 个页面/段落")
        except Exception as exc:  # 单个文档失败不应中断整批入库
            print(f"  [FAIL] {path.name}: {exc}")
    return results
