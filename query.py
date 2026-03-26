#!/usr/bin/env python3
"""Query the RAG index using Claude."""
import os
import sys

from dotenv import load_dotenv
import anthropic
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

load_dotenv()

# ChromaDB 路径与集合名须与 ingest.py 保持一致
CHROMA_PATH = "chroma_db"
COLLECTION = "rag_docs"

# 检索时返回的最相关分块数量
TOP_K = 5

# 向量嵌入模型，需与索引时使用的模型相同
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")

# Claude 模型，支持通过环境变量覆盖
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")


def get_collection():
    """加载已有的 ChromaDB 集合；若集合不存在则提示先运行 ingest.py。"""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    try:
        return client.get_collection(COLLECTION, embedding_function=ef)
    except Exception:
        print("Collection not found. Run ingest.py first.")
        sys.exit(1)


def retrieve(collection, question: str) -> list[str]:
    """将问题向量化后，从集合中检索 TOP_K 个最相关文本块。"""
    results = collection.query(query_texts=[question], n_results=TOP_K)
    return results["documents"][0]


def ask_claude(context_chunks: list[str], question: str) -> str:
    """将检索到的上下文拼接后发送给 Claude，要求仅依据上下文回答。"""
    context = "\n\n---\n\n".join(context_chunks)
    system = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the provided context. If the context does not contain enough information, "
        "say so honestly."
    )
    user_message = f"Context:\n{context}\n\nQuestion: {question}"

    base_url = os.environ.get("ANTHROPIC_BASE_URL") or None
    client = anthropic.Anthropic(
        api_key=os.environ["ANTHROPIC_API_KEY"], base_url=base_url)
    message = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=system,
        messages=[{"role": "user", "content": user_message}],
    )
    return message.content[0].text


def main():
    if len(sys.argv) > 1:
        # 支持直接以命令行参数传入问题：python query.py <question>
        question = " ".join(sys.argv[1:])
        collection = get_collection()
        chunks = retrieve(collection, question)
        print(ask_claude(chunks, question))
    else:
        # 无参数时进入交互式问答循环
        collection = get_collection()
        print("RAG Query CLI — type your question or 'quit' to exit.")
        while True:
            try:
                question = input("\nQuestion: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question or question.lower() in ("quit", "exit", "q"):
                break
            chunks = retrieve(collection, question)
            print("\nAnswer:", ask_claude(chunks, question))


if __name__ == "__main__":
    main()
