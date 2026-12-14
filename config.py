"""全局配置：所有可调参数集中在这里，通过 .env 覆盖。"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# ---------- 演示模式 ----------
# true = 用本地模拟向量和规则回答，无需密钥即可查看界面效果（仅用于演示，不可写进简历）
# false = 真实 AI，需配置下方 API Key
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"

# ---------- 大模型 ----------
# DeepSeek 官方（OpenAI 兼容接口）
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# ---------- Embedding ----------
# DeepSeek 不提供 Embedding 接口，默认走本地模型 bge-small-zh-v1.5（自动从 modelscope 下载）
# local = 本地模型；api = OpenAI 兼容的 Embedding 接口（需配 EMBEDDING_API_KEY）
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()
LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "AI-ModelScope/bge-small-zh-v1.5")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# ---------- Rerank（可选） ----------
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "false").lower() == "true"
RERANK_BASE_URL = os.getenv("RERANK_BASE_URL", LLM_BASE_URL)
RERANK_API_KEY = os.getenv("RERANK_API_KEY", LLM_API_KEY)
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")

# ---------- 切分与检索 ----------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))          # 每块字符数
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))     # 块间重叠字符数
TOP_K = int(os.getenv("TOP_K", "5"))                      # 最终送入 LLM 的片段数
CANDIDATE_K = TOP_K * 3                                   # 每路召回的候选数
RRF_K = 60                                                # RRF 融合常数

# ---------- 路径 ----------
DATA_DIR = BASE_DIR / "data"
DOC_DIR = DATA_DIR / "docs"
CHROMA_DIR = DATA_DIR / "chroma_db"
COLLECTION_NAME = "enterprise_kb"

for _dir in (DATA_DIR, DOC_DIR, CHROMA_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
