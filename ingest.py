#!/usr/bin/env python3
"""Ingest documents from docs/ into ChromaDB (auto-detects file type by extension)."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pypdf import PdfReader

load_dotenv()

# 文档目录、ChromaDB 持久化路径、集合名称
DOCS_DIR = Path("data")
CHROMA_PATH = "chroma_db"
COLLECTION = "rag_docs"

# 分块参数：每块字符数 / 相邻块重叠字符数
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# 向量嵌入模型，支持通过环境变量覆盖
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")


def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_docx(path: Path) -> str:
    import docx
    doc = docx.Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def read_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


# 文件扩展名 → 读取函数的路由表
READERS = {
    ".txt":      read_txt,
    ".md":       read_markdown,
    ".markdown": read_markdown,
    ".pdf":      read_pdf,
    ".docx":     read_docx,
}


def read_file(path: Path) -> str | None:
    """根据扩展名选择对应读取函数，不支持的格式返回 None。"""
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        return None
    return reader(path)


def chunk_text(text: str, source: str) -> list[dict]:
    """将长文本按 CHUNK_SIZE 切分，相邻块之间保留 CHUNK_OVERLAP 字符的重叠以保持上下文连贯。"""
    chunks = []
    start = 0
    i = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append({"text": text[start:end], "source": source, "chunk": i})
        start += CHUNK_SIZE - CHUNK_OVERLAP
        i += 1
    return chunks


def main():
    if not DOCS_DIR.exists():
        print(f"docs/ directory not found. Create it and add .txt/.pdf files.")
        sys.exit(1)

    # 只处理支持格式的文件
    exts = set(READERS.keys())
    files = [f for f in DOCS_DIR.rglob("*") if f.is_file() and f.suffix.lower() in exts]
    if not files:
        print(f"No supported files found in docs/. Supported: {', '.join(sorted(exts))}")
        sys.exit(1)

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)

    # 先删除旧集合，保证每次重新索引是幂等的
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION, embedding_function=ef)

    all_chunks, all_ids, all_metas = [], [], []
    for fpath in files:
        print(f"Reading {fpath}...")
        text = read_file(fpath)
        if text is None:
            print(f"  跳过不支持的格式: {fpath.suffix}")
            continue
        for chunk in chunk_text(text, str(fpath)):
            idx = f"{fpath.stem}_{chunk['chunk']}"
            all_chunks.append(chunk["text"])
            all_ids.append(idx)
            all_metas.append({"source": chunk["source"], "chunk": chunk["chunk"]})

    # 分批写入 ChromaDB，避免单次请求过大
    BATCH = 100
    for i in range(0, len(all_chunks), BATCH):
        collection.add(
            documents=all_chunks[i:i+BATCH],
            ids=all_ids[i:i+BATCH],
            metadatas=all_metas[i:i+BATCH],
        )

    print(f"Indexed {len(all_chunks)} chunks from {len(files)} file(s) into '{COLLECTION}'.")


if __name__ == "__main__":
    main()
