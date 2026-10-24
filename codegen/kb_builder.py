"""知识库构建:索引解析、页面判定、抓取与原子写库。

纯函数部分:
- `parse_index`:解析 llms.txt 风格的索引文本;
- `classify_url`:按 URL 路径规则判定页面是否属于 Python_Page;
- `has_python_fence`:判断 Markdown 正文是否含 python 围栏代码块。

带副作用的部分:
- `fetch_markdown`:带退避重试地抓取单个 Markdown 页面;
- `collect_pages`:广度优先遍历索引,收集候选页面;
- `build_knowledge_base`:并发抓取、切分,写入临时库后原子替换正式库。

`session` 参数只要求提供 `session.get(url, timeout=...)`,
返回对象需带 `status_code`、`text`、`headers`,因此可以用 fake 对象替换。
"""

import os
import re
import sqlite3
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

from codegen.chunking import clean_page, split_markdown
from codegen.config import (
    FETCH_RETRIES,
    FETCH_TIMEOUT,
    FETCH_WORKERS,
    INDEX_EXCLUDE,
    LLMS_URL,
    NEUTRAL_PAGE_RE,
    PYTHON_PAGE_RE,
)
from codegen.models import BuildReport, FetchError, KnowledgeBaseBuildError
from codegen.retriever import SCHEMA_VERSION, create_schema

# 文档站点主机名;classify_url 只接受该主机
DOCS_HOST = "docs.langchain.com"

# 索引链接行:`- [title](url)`,其后可跟 `: 描述`(描述部分不参与解析)
_INDEX_LINE_RE = re.compile(r"^\s*-\s+\[(?P<title>.+?)\]\((?P<url>[^)\s]+)\)")

# 围栏代码块的起始/结束行:三个及以上的反引号或波浪线,后接信息串
_FENCE_RE = re.compile(r"^\s*(?P<fence>`{3,}|~{3,})(?P<info>.*)$")

# 视为 Python 的围栏语言标记(小写比较)
_PYTHON_FENCE_LANGS = frozenset({"python", "py"})


class PageKind(Enum):
    """页面类别。"""

    PYTHON = "python"  # 路径规则直接接受
    NEUTRAL = "neutral"  # 语言中立的 LangSmith 页面,需抓取后检查正文


@dataclass(frozen=True)
class IndexLink:
    """索引中的一条链接。"""

    title: str
    url: str  # 绝对 URL


def parse_index(text: str) -> tuple[list[IndexLink], list[IndexLink]]:
    """解析 llms.txt 风格文本,返回 (页面链接, 子索引链接)。

    行格式为 `- [title](url)`,可带 `: 描述`。规则如下:
    - 相对路径按 `LLMS_URL` 补全为绝对 URL;
    - URL 路径以 `.md` 结尾视为页面;
    - URL 路径含 `/_llms/` 且以 `.txt` 结尾视为子索引;
    - 其余(如 `.json`)与不匹配格式的行一律忽略。

    结果保持原文出现顺序,不在此去重(去重由遍历索引的调用方负责)。
    """
    pages: list[IndexLink] = []
    sub_indexes: list[IndexLink] = []
    for line in text.splitlines():
        m = _INDEX_LINE_RE.match(line)
        if m is None:
            continue
        url = urljoin(LLMS_URL, m.group("url"))
        path = urlparse(url).path
        link = IndexLink(title=m.group("title").strip(), url=url)
        if path.endswith(".md"):
            pages.append(link)
        elif "/_llms/" in path and path.endswith(".txt"):
            sub_indexes.append(link)
    return pages, sub_indexes


def classify_url(url: str) -> PageKind | None:
    """按 URL 路径规则判定页面类别,返回 None 表示拒绝。

    - 主机必须是 `docs.langchain.com`;
    - 路径含 `/javascript/` 或 `/api-reference/` 恒为 None;
    - 匹配 `PYTHON_PAGE_RE` 返回 `PYTHON`,匹配 `NEUTRAL_PAGE_RE` 返回 `NEUTRAL`;
    - 其余返回 None。
    """
    try:
        parsed = urlparse(url)
        host = parsed.hostname
    except ValueError:  # 例如方括号不成对的 IPv6 形式
        return None
    if parsed.scheme not in ("http", "https") or host != DOCS_HOST:
        return None
    path = parsed.path
    if "/javascript/" in path or "/api-reference/" in path:
        return None
    if PYTHON_PAGE_RE.match(path):
        return PageKind.PYTHON
    if NEUTRAL_PAGE_RE.match(path):
        return PageKind.NEUTRAL
    return None


def has_python_fence(markdown: str) -> bool:
    """判断 Markdown 是否含语言为 python 或 py 的围栏代码块。

    围栏信息串只取第一个词(站点会附带样式属性,如 ```` ```python theme={...} ````),
    语言名不区分大小写。逐行跟踪围栏状态,只检查起始围栏,
    因此代码块内部出现的类似围栏的文本不会被误判。
    """
    open_fence: str | None = None  # 当前打开的围栏标记(如 "```"),None 表示在围栏外
    for line in markdown.splitlines():
        m = _FENCE_RE.match(line)
        if open_fence is not None:
            # 围栏内:仅当遇到同字符、长度不小于起始围栏、且无信息串的行才结束
            if (
                m is not None
                and m.group("fence")[0] == open_fence[0]
                and len(m.group("fence")) >= len(open_fence)
                and not m.group("info").strip()
            ):
                open_fence = None
            continue
        if m is None:
            continue
        fence, info = m.group("fence"), m.group("info").strip()
        # 反引号围栏的信息串不能含反引号,否则是行内代码而不是围栏
        if fence[0] == "`" and "`" in info:
            continue
        open_fence = fence
        words = info.split(maxsplit=1)
        if words and words[0].lower() in _PYTHON_FENCE_LANGS:
            return True
    return False


# ---------------------------------------------------------------------------
# 抓取
# ---------------------------------------------------------------------------

# 重试前的退避秒数:第 1 次重试等 1s,第 2 次等 2s;次数超出时沿用最后一项
_RETRY_BACKOFF = (1.0, 2.0)

# 退避等待函数;模块级变量,自检时可替换为空操作以关闭等待
_sleep: Callable[[float], None] = time.sleep

# 可接受的 Markdown 内容类型:text/markdown、text/x-markdown 等
_MARKDOWN_TYPE_RE = re.compile(r"^\s*text/[^;\s]*markdown\b", re.IGNORECASE)


def _is_retryable_status(status: int) -> bool:
    """429 与 5xx 视为临时故障,值得重试。"""
    return status == 429 or 500 <= status < 600


def _get_ok(session: Any, url: str) -> Any:
    """GET 并返回状态码为 200 的响应,临时故障按退避重试。

    - 429 / 5xx / `requests.RequestException`:最多重试 `FETCH_RETRIES` 次,仍失败则抛 `FetchError`;
    - 其他非 200 状态(含其他 4xx、3xx):不重试,直接抛 `FetchError`。
    """
    last_reason = ""
    for attempt in range(FETCH_RETRIES + 1):
        if attempt > 0:
            _sleep(_RETRY_BACKOFF[min(attempt - 1, len(_RETRY_BACKOFF) - 1)])
        try:
            resp = session.get(url, timeout=FETCH_TIMEOUT)
        except requests.RequestException as e:
            last_reason = f"网络错误 {type(e).__name__}: {e}"
            continue
        status = resp.status_code
        if status == 200:
            return resp
        if _is_retryable_status(status):
            last_reason = f"HTTP {status}"
            continue
        raise FetchError(f"{url}: HTTP {status}")
    raise FetchError(f"{url}: 重试 {FETCH_RETRIES} 次后仍失败({last_reason})")


def fetch_markdown(session: Any, url: str) -> str:
    """抓取页面的原始 Markdown。

    要求状态码 200 且 `content-type` 为 `text/*markdown`;
    若返回 HTML,说明该 URL 的 `.md` 后缀不可用,抛 `FetchError`。
    """
    resp = _get_ok(session, url)
    content_type = resp.headers.get("content-type", "") or ""
    if not _MARKDOWN_TYPE_RE.match(content_type):
        raise FetchError(
            f"{url}: 内容类型不是 Markdown({content_type or '缺失'}),该 URL 的 .md 后缀不可用"
        )
    return resp.text


def _fetch_index_text(session: Any, url: str) -> str:
    """抓取索引文本:只要求 200,不检查 content-type(索引可能是 text/plain 或 markdown)。"""
    return _get_ok(session, url).text


def _failure_reason(e: BaseException) -> str:
    """把异常整理成写入 `report.failures` 的原因文本。"""
    msg = str(e)
    return msg if isinstance(e, FetchError) and msg else f"{type(e).__name__}: {msg}"


# ---------------------------------------------------------------------------
# 遍历索引
# ---------------------------------------------------------------------------
def collect_pages(session: Any, report: BuildReport) -> list[IndexLink]:
    """从 `LLMS_URL` 起广度优先遍历索引,返回通过 `classify_url` 的候选页面。

    - 页面与子索引都按 URL 去重;
    - 路径命中 `INDEX_EXCLUDE` 的子索引被跳过;
    - 顶层 llms.txt 获取失败抛 `KnowledgeBaseBuildError`;
    - 子索引获取失败记入 `report.failures` 并继续。
    """
    try:
        top_text = _fetch_index_text(session, LLMS_URL)
    except FetchError as e:
        raise KnowledgeBaseBuildError(f"无法获取文档索引:{e}") from e

    seen_indexes = {LLMS_URL}
    seen_pages: set[str] = set()
    pages: list[IndexLink] = []
    queue: deque[tuple[str, str | None]] = deque([(LLMS_URL, top_text)])

    while queue:
        index_url, text = queue.popleft()
        if text is None:  # 子索引:此时才抓取
            try:
                text = _fetch_index_text(session, index_url)
            except FetchError as e:
                report.failures.append((index_url, _failure_reason(e)))
                continue
        page_links, sub_links = parse_index(text)
        for link in page_links:
            if link.url in seen_pages:
                continue
            seen_pages.add(link.url)
            if classify_url(link.url) is not None:
                pages.append(link)
        for link in sub_links:
            if link.url in seen_indexes:
                continue
            seen_indexes.add(link.url)
            path = urlparse(link.url).path
            if any(part in path for part in INDEX_EXCLUDE):
                continue
            queue.append((link.url, None))
    return pages


# ---------------------------------------------------------------------------
# 构建与原子写库
# ---------------------------------------------------------------------------
def _process_page(
    session: Any, link: IndexLink
) -> tuple[str, list[tuple[str, str]]] | None:
    """抓取并处理一个页面,返回 (标题, [(heading, text), ...]);语言中立页面无 python 围栏时返回 None。

    在工作线程中运行,不接触 sqlite 连接。
    """
    kind = classify_url(link.url)
    neutral = kind is PageKind.NEUTRAL
    markdown = fetch_markdown(session, link.url)
    # 必须在清洗(会移除非 Python 围栏)之前,对原文判断是否含 python 围栏
    if neutral and not has_python_fence(markdown):
        return None
    title, body = clean_page(markdown, neutral=neutral)
    return title or link.title, split_markdown(body)


def _remove_quietly(path: Path) -> None:
    """删除文件(含 SQLite 可能遗留的附属文件),忽略不存在或删除失败。"""
    for suffix in ("", "-journal", "-wal", "-shm"):
        with suppress(OSError):
            Path(str(path) + suffix).unlink(missing_ok=True)


def build_knowledge_base(
    db_path: Path,
    session: Any = None,
    progress: Callable[[int, int], None] | None = None,
) -> BuildReport:
    """构建知识库并原子替换 `db_path`。

    流程:收集候选页面 → 在同目录建临时库 `<文件名>.tmp` → 线程池并发抓取、
    主线程写库 → 写 meta → 关闭连接 → `os.replace`。
    任何失败都不会修改旧库,且临时库会在 `finally` 中清理。

    `progress` 为可选回调 `progress(done, total)`,每处理完一个页面调用一次。
    """
    db_path = Path(db_path)
    own_session = session is None
    if own_session:
        session = requests.Session()
    try:
        report = BuildReport()
        pages = collect_pages(session, report)
        if not pages:
            raise KnowledgeBaseBuildError("索引中没有 Python 页面")

        db_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = db_path.with_name(db_path.name + ".tmp")
        _remove_quietly(tmp_path)  # 清掉上次中断遗留的临时库

        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(tmp_path)  # 连接只在本(主)线程使用
            create_schema(conn)
            conn.commit()
            _crawl_into(conn, session, pages, report, progress)

            if report.pages == 0:
                raise KnowledgeBaseBuildError(
                    f"没有可写入的页面(失败 {len(report.failures)} 项,或页面均无内容)"
                )
            meta = {
                "built_at": datetime.now(UTC).isoformat(),
                "source": LLMS_URL,
                "pages": str(report.pages),
                "chunks": str(report.chunks),
                "schema_version": str(SCHEMA_VERSION),
            }
            conn.executemany(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                list(meta.items()),
            )
            conn.commit()
            conn.close()  # Windows 上必须先关闭连接,os.replace 才能成功
            conn = None
            os.replace(tmp_path, db_path)
        finally:
            if conn is not None:
                with suppress(sqlite3.Error):
                    conn.close()
            _remove_quietly(tmp_path)  # 成功替换后文件已不存在,此处无副作用
        return report
    finally:
        if own_session:
            with suppress(Exception):
                session.close()


def _crawl_into(
    conn: sqlite3.Connection,
    session: Any,
    pages: list[IndexLink],
    report: BuildReport,
    progress: Callable[[int, int], None] | None,
) -> None:
    """并发抓取 `pages`,在调用线程中把结果写入 `conn` 并更新 `report`。"""
    total = len(pages)
    done = 0
    executor = ThreadPoolExecutor(max_workers=FETCH_WORKERS)
    try:
        futures = {
            executor.submit(_process_page, session, link): link for link in pages
        }
        for future in as_completed(futures):
            link = futures[future]
            try:
                result = future.result()
                if result is not None:
                    title, pieces = result
                    if pieces:
                        conn.executemany(
                            "INSERT INTO chunks (title, heading, text, url, ord) "
                            "VALUES (?, ?, ?, ?, ?)",
                            [
                                (title, heading, text, link.url, i)
                                for i, (heading, text) in enumerate(pieces)
                            ],
                        )
                        conn.commit()
                        report.pages += 1
                        report.chunks += len(pieces)
            except Exception as e:  # noqa: BLE001  单页失败不影响其余页面
                with suppress(sqlite3.Error):
                    conn.rollback()
                report.failures.append((link.url, _failure_reason(e)))
            done += 1
            if progress is not None:
                progress(done, total)
    finally:
        # 异常或中断时丢弃尚未开始的任务,不再继续抓取
        executor.shutdown(wait=True, cancel_futures=True)
