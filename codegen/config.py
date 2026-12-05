"""配置常量:路径、文档站点规则、LLM 参数与知识库构建参数。

站点结构变化时,通常只需调整本文件中的正则与元组常量。
"""

import re
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径:均相对本文件所在位置计算
# ---------------------------------------------------------------------------
PACKAGE_DIR = Path(__file__).resolve().parent  # codegen 目录
ROOT = PACKAGE_DIR.parent  # agents 目录,仅用于定位与 standaloneDemo 共用的密钥文件
DB_PATH = PACKAGE_DIR / "code_generation_kb.db"  # 知识库 SQLite 文件,放在 codegen 目录内
KEY_FILE = ROOT / "deepseek_api_key.txt"  # LLM 密钥文件(仅定义路径,不在此读取)

# ---------------------------------------------------------------------------
# 文档索引与页面判定规则
# ---------------------------------------------------------------------------
LLMS_URL = "https://docs.langchain.com/llms.txt"

# 跳过的子索引路径片段(TypeScript 文档、自托管与管理员文档)
INDEX_EXCLUDE = ("/type-script", "/products-and-setup")

# 路径显式面向 Python 的页面:LangChain、LangGraph 开源文档与 LangSmith 的 Python 专属页面
PYTHON_PAGE_RE = re.compile(
    r"^/(?:oss/python/(?:langchain|langgraph)|langsmith/python)/.+\.md$"
)

# 语言中立的 LangSmith 页面,需抓取后检查正文是否含 python 围栏代码块
NEUTRAL_PAGE_RE = re.compile(r"^/langsmith/[^/]+\.md$")

# 语言中立页面入库前需要移除的非 Python 围栏语言
NON_PYTHON_FENCES = frozenset({"typescript", "ts", "tsx", "javascript", "js", "jsx"})

# ---------------------------------------------------------------------------
# LLM 参数(与 shortest_path_langchain.py 的约定一致)
# ---------------------------------------------------------------------------
MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"

# ---------------------------------------------------------------------------
# 工作流与检索参数
# ---------------------------------------------------------------------------
MAX_REWORK = 2  # 审核不通过时最多返工次数
DEFAULT_TOP_K = 5  # 检索默认返回的片段数
CHUNK_MAX_CHARS = 1500  # 单个 Chunk 的最大字符数

# ---------------------------------------------------------------------------
# 抓取参数
# ---------------------------------------------------------------------------
FETCH_WORKERS = 8  # 并发抓取线程数
FETCH_TIMEOUT = (10, 30)  # (连接, 读取) 超时,单位秒
FETCH_RETRIES = 2  # 429 / 5xx / 网络错误的重试次数
