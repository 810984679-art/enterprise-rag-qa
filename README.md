# 企业知识库智能问答系统（RAG）

一套可直接运行的企业级 RAG 问答应用：文档解析 → 切分 → 向量化入库 → 混合检索 → Rerank 重排 → 大模型生成 → 引用溯源，同时提供 Streamlit 对话界面和 FastAPI 服务接口。

## 技术架构

```mermaid
flowchart LR
    A[PDF/Word/MD/TXT] --> B[文档解析]
    B --> C[递归切分 + 重叠]
    C --> D[Embedding 向量化]
    D --> E[(Chroma 向量库)]

    F[用户问题] --> G[向量召回]
    F --> H[BM25 关键词召回]
    G --> I[RRF 融合]
    H --> I
    I --> J[Rerank 重排]
    E --> G
    E --> H
    J --> K[LLM 生成 + 引用标注]
    K --> L[Streamlit / FastAPI]
```

## 快速开始

需要 Python 3.10+。

```bash
# 1. 安装依赖
cd enterprise-rag-qa
pip install -r requirements.txt

# 2. 配置 .env（已按 DeepSeek + 本地 Embedding 方案配好）
cp .env.example .env      # Windows 用: copy .env.example .env
# 编辑 .env 填入你自己的 LLM_API_KEY（DeepSeek 官方）
# 当前方案：LLM=DeepSeek deepseek-chat，Embedding=本地 bge-small-zh-v1.5（首次运行自动下载，约 95MB）

# 3. 把企业文档放进 data/docs/，然后入库
python ingest.py          # 增量入库；全量重建用 python ingest.py --reset

# 4. 启动对话界面
streamlit run app.py
# 或启动 API 服务：
uvicorn api:app --reload --port 8000
```

`data/docs/` 里已放了两份示例文档（员工手册、产品白皮书），入库后可直接问：
- 「年休假有几天？可以结转吗？」
- 「出差住宿标准是多少？」
- 「专业版多少钱？试用期多久？」

## 目录结构

```
enterprise-rag-qa/
├── config.py              # 全局配置（.env 驱动）
├── ingest.py              # 批量入库 CLI
├── app.py                 # Streamlit 对话界面
├── api.py                 # FastAPI 服务接口
├── src/
│   ├── document_loader.py # PDF/Word/MD/TXT 解析
│   ├── splitter.py        # 递归切分 + 重叠
│   ├── embeddings.py      # Embedding 接口封装
│   ├── vectorstore.py     # Chroma 持久化与检索
│   ├── retriever.py       # 混合检索 + RRF + Rerank
│   └── qa_chain.py        # Prompt 构造 + LLM 生成 + 引用提取
├── data/
│   ├── docs/              # 原始文档
│   └── chroma_db/         # 向量库持久化目录
├── tests/
│   └── test_offline.py    # 无需密钥的链路冒烟测试
└── .env.example
```

## 简历怎么写（可直接改数字后使用）

> **企业知识库智能问答系统** ｜ 个人项目 ｜ 2025.X – 2025.X
> - 基于 RAG 架构搭建企业文档问答系统，支持 PDF/Word/Markdown 多格式解析，采用递归字符切分与重叠窗口保留语义上下文。
> - 实现向量检索（bge-small-zh 本地模型 + Chroma）与 BM25 关键词检索的**混合召回**，通过 RRF 算法融合排序（预留 Rerank 二次精排接口），召回准确率提升至 XX%。
> - 设计带**引用溯源**的问答链路，回答中标注来源文档与页码，支持多轮对话，有效抑制大模型幻觉。
> - 使用 FastAPI 封装 REST 服务、Streamlit 构建交互前端，完成本地持久化部署，平均响应时延 X.X 秒。
> - 构建 XX 份文档的评测集，对比纯向量检索与混合检索的 Recall@5，从 XX% 提升至 XX%。

**技术关键词**：RAG、LangChain/LlamaIndex（等价实现）、Embedding、向量数据库、混合检索、Rerank、Prompt Engineering、FastAPI、大模型幻觉治理。

## 面试高频问题（提前准备）

1. **为什么要切分文档？chunk size 怎么选？** — 受 Embedding 模型 token 上限和检索粒度影响；过大引入噪声、过小丢失上下文，需结合文档类型用评测集调参。
2. **为什么用混合检索？** — 向量检索擅长语义相近但关键词不匹配的场景，BM25 擅长精确术语/编号/人名，两者互补；RRF 无需归一化分数即可融合。
3. **怎么降低幻觉？** — 严格限定"只依据参考资料回答"、引用标注、低相似度时拒答、Rerank 过滤低相关片段、调优 temperature。
4. **知识库更新了怎么办？** — 增量入库（按文件哈希去重）、删除旧版本向量；本项目用 `--reset` 全量重建，生产环境可改为按 document id 增量更新。
5. **为什么不用微调？** — 知识频繁更新、需要溯源、成本敏感的场景 RAG 更合适；微调适合改变模型行为/风格，而非注入动态知识。
6. **如何评测 RAG 效果？** — Recall@K、MRR、答案正确率（人工或 LLM-as-judge）、幻觉率、端到端时延。

## 可扩展方向（加分项）

- 加 Redis / MySQL 实现会话记忆与用户权限隔离
- 用文件 MD5 做增量入库，避免重复向量化
- 接入 LangChain 的 RetrievalQA / LangGraph 编排，替换手写链路
- 用 vLLM 部署本地模型，彻底摆脱外部 API
- 加 Langfuse / Prometheus 做链路追踪与监控
- Docker 化部署 + Nginx 反向代理
