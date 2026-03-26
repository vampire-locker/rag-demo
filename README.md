# RAG Demo

基于 [ChromaDB](https://www.trychroma.com/) + [Anthropic Claude](https://www.anthropic.com/) 构建的本地 RAG（检索增强生成）示例，支持 TXT、Markdown、PDF、DOCX 格式文档。

## 架构

```
文档 (data/) → 分块 → 向量嵌入 (SentenceTransformer) → ChromaDB
                                                              ↓
用户问题 → 向量检索 (Top-K) → 拼接上下文 → Claude API → 答案
```

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env` 并填写你的 API Key：

```bash
cp .env.example .env  # 如无 .env.example，直接编辑 .env
```

`.env` 示例内容：

```env
ANTHROPIC_API_KEY=sk-ant-...
# 可选：自定义模型（默认 claude-sonnet-4-6）
# CLAUDE_MODEL=claude-sonnet-4-6
# 可选：自定义嵌入模型（默认 BAAI/bge-small-zh-v1.5）
# EMBED_MODEL=BAAI/bge-small-zh-v1.5
# 可选：自定义 API Base URL（如使用代理）
# ANTHROPIC_BASE_URL=https://...
```

### 3. 准备文档

将需要检索的文档放入 `data/` 目录，支持格式：

| 格式 | 扩展名 |
|------|--------|
| 纯文本 | `.txt` |
| Markdown | `.md` / `.markdown` |
| PDF | `.pdf` |
| Word 文档 | `.docx` |

```bash
mkdir data
cp your_docs/* data/
```

### 4. 建立索引

```bash
python ingest.py
```

首次运行会下载嵌入模型（约 100MB），之后会复用本地缓存。

### 5. 查询

**交互式问答：**

```bash
python query.py
```

**单次问答（命令行参数）：**

```bash
python query.py 你的问题是什么？
```

## 配置项

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `ANTHROPIC_API_KEY` | 必填 | Anthropic API Key |
| `CLAUDE_MODEL` | `claude-sonnet-4-6` | Claude 模型 ID |
| `EMBED_MODEL` | `BAAI/bge-small-zh-v1.5` | 向量嵌入模型（中文优化） |
| `ANTHROPIC_BASE_URL` | 无 | 自定义 API 端点（代理场景） |

代码内可调整的参数（`ingest.py`）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE` | `1000` | 每个文本块的字符数 |
| `CHUNK_OVERLAP` | `200` | 相邻块的重叠字符数 |
| `TOP_K` | `5` | 检索返回的最相关块数量 |

## 目录结构

```
rag-demo/
├── data/          # 放置待索引文档（已 .gitignore）
├── chroma_db/     # ChromaDB 持久化存储（已 .gitignore）
├── ingest.py      # 文档读取、分块、向量化、写入 ChromaDB
├── query.py       # 检索 + 调用 Claude 生成答案
├── requirements.txt
└── .env           # API Key 等配置（已 .gitignore）
```

## 重新索引

每次运行 `ingest.py` 会先清空旧集合再重建，操作是幂等的，可放心重复执行。
