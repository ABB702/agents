"""知识库表结构与本地关键词检索:SQLite FTS5 + BM25。

- `create_schema` 创建 FTS5 虚拟表 `chunks` 与 `meta` 表(构建与检索共用同一份表结构)。
- `build_match_query` 把需求文本转换为安全的 FTS5 MATCH 表达式。
- `Retriever.search` 每次以只读连接检索,全程不依赖网络。
- `is_ready` 判断知识库文件是否可用。

所有 sqlite3 连接都用 `contextlib.closing` 保证关闭,否则在 Windows 上会锁住
`.db` 文件,导致构建流程后续的 `os.replace` 失败。
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from codegen.config import DEFAULT_TOP_K
from codegen.models import Chunk

# 知识库表结构版本;`meta.schema_version` 与之不一致时视为不可用并触发重建
SCHEMA_VERSION = 1

# 查询词的数量上限与最小长度
_MAX_TERMS = 24
_MIN_TERM_LEN = 2

# 少量英文停用词:这些词几乎出现在每个片段里,对排序没有帮助
_STOPWORDS = frozenset(
    {
        "the", "an", "and", "or", "not", "of", "to", "in", "on", "at", "by",
        "for", "with", "is", "are", "be", "as", "it", "this", "that", "from",
        "use", "using", "me", "my", "we", "you", "can", "how", "do", "does",
    }
)  # fmt: skip

_WORD_RE = re.compile(r"[A-Za-z0-9]+")

_SEARCH_SQL = (
    "SELECT title, heading, text, url FROM chunks WHERE chunks MATCH ? "
    "ORDER BY bm25(chunks, 4.0, 2.0, 1.0, 0.0, 0.0) LIMIT ?"
)


def create_schema(conn: sqlite3.Connection) -> None:
    """在给定连接上创建 `chunks` 虚拟表与 `meta` 表。

    `chunks` 同时承担存储与全文索引:title / heading / text 参与索引,
    url / ord 只存储。`unicode61` 会把 `create_agent` 拆成 `create` 与 `agent`,
    与 `build_match_query` 的取词口径一致。
    """
    conn.execute(
        "CREATE VIRTUAL TABLE chunks USING fts5("
        "title, heading, text, url UNINDEXED, ord UNINDEXED, "
        "tokenize = 'unicode61')"
    )
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")


def build_match_query(text: str) -> str | None:
    """从需求文本构造 FTS5 MATCH 表达式;没有可用词时返回 None。

    只取字母数字词(去重保序,丢弃过短词与停用词,最多 24 个),每个词加双引号后
    以 OR 连接。词内不含任何 FTS5 语法字符,因此不会触发查询语法错误。
    中文等非字母数字内容会被忽略(文档为英文,中文词无法命中)。
    """
    seen: set[str] = set()
    terms: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        if len(word) < _MIN_TERM_LEN or word in _STOPWORDS or word in seen:
            continue
        seen.add(word)
        terms.append(f'"{word}"')
        if len(terms) >= _MAX_TERMS:
            break
    if not terms:
        return None
    return " OR ".join(terms)


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    """以只读 URI 方式打开数据库。

    `as_uri()` 会正确转义 Windows 盘符路径;只读模式保证检索不会修改库文件,
    且文件不存在时抛 `sqlite3.OperationalError` 而不是悄悄新建空库。
    """
    uri = db_path.resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


class Retriever:
    """基于 FTS5 BM25 的本地检索器。"""

    def __init__(self, db_path: Path, top_k: int = DEFAULT_TOP_K) -> None:
        self.db_path = Path(db_path)
        self.top_k = top_k

    def search(self, query: str) -> list[Chunk]:
        """按 BM25 相关度从高到低返回前 top_k 个 Chunk。

        查询为空或没有可用词时返回 []。`sqlite3.OperationalError`
        (库不存在、缺表、查询异常等)以及库文件损坏时的 `sqlite3.DatabaseError`
        同样兜底返回 [],由工作流在无参考文档时继续。
        """
        match = build_match_query(query)
        if match is None:
            return []
        try:
            # 每次检索新开只读连接,用完立即关闭
            with closing(_connect_readonly(self.db_path)) as conn:
                rows = conn.execute(_SEARCH_SQL, (match, self.top_k)).fetchall()
        except sqlite3.DatabaseError:
            # OperationalError(缺库、缺表、查询异常)与库文件损坏均为其子类
            return []
        return [
            Chunk(url=url, title=title, heading=heading, text=text)
            for title, heading, text, url in rows
        ]


def is_ready(db_path: Path) -> bool:
    """知识库是否可用:文件存在、`chunks` 至少 1 行且 schema_version 匹配。

    缺文件、缺表、版本不符、文件损坏(`sqlite3.DatabaseError`)均返回 False。
    连接无论如何都会关闭。
    """
    db_path = Path(db_path)
    if not db_path.is_file():
        return False
    try:
        with closing(_connect_readonly(db_path)) as conn:
            (count,) = conn.execute("SELECT count(*) FROM chunks").fetchone()
            if count <= 0:
                return False
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
    except sqlite3.DatabaseError:
        # OperationalError 等均为 DatabaseError 的子类
        return False
    return row is not None and row[0] == str(SCHEMA_VERSION)
