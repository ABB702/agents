"""测试公共夹具:hypothesis profile、临时库路径、FakeSession、语料写入、fake 聊天模型。

所有夹具都不访问真实网络,也不读取真实密钥文件。
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
import requests
from hypothesis import settings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

# 注册并加载 hypothesis 默认 profile:100 次迭代,不限制单例耗时
settings.register_profile("codegen", max_examples=100, deadline=None)
settings.load_profile("codegen")


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> Path:
    """临时知识库文件路径(文件本身尚未创建)。"""
    return tmp_path / "code_generation_kb.db"


# ---------------------------------------------------------------------------
# FakeSession:内存中的索引与页面表,可按 URL 注入故障
# ---------------------------------------------------------------------------

MARKDOWN_TYPE = "text/markdown; charset=utf-8"


class FakeResponse:
    """模拟 requests.Response 中被使用到的最小子集。"""

    def __init__(self, url: str, status_code: int = 200, text: str = "", content_type: str = MARKDOWN_TYPE):
        self.url = url
        self.status_code = status_code
        self.text = text
        self.content = text.encode("utf-8")
        self.headers = {"content-type": content_type}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for {self.url}", response=self)  # type: ignore[arg-type]


class FakeSession:
    """替代 requests.Session 的内存实现,仅提供 get()。

    - add(url, text):注册索引或页面,以 text/markdown 返回(索引 .txt 同样按此返回)
    - fail_http(url, status, times=None):返回指定 HTTP 状态码;times 为前 N 次,之后恢复正常
    - serve_html(url, html):以 text/html 返回(模拟 .md 后缀不可用)
    - fail_timeout(url, times=None):抛 requests.Timeout
    - calls:按顺序记录的请求 URL;count(url) 统计某 URL 的请求次数
    """

    def __init__(self, pages: dict[str, str] | None = None):
        self.pages: dict[str, str] = dict(pages or {})
        self._faults: dict[str, dict[str, Any]] = {}
        self.calls: list[str] = []
        self._lock = threading.Lock()  # 构建时会被线程池并发调用

    def add(self, url: str, text: str) -> FakeSession:
        self.pages[url] = text
        return self

    def fail_http(self, url: str, status: int, times: int | None = None) -> FakeSession:
        self._faults[url] = {"kind": "http", "status": status, "left": times}
        return self

    def serve_html(self, url: str, html: str = "<html><body>rendered</body></html>") -> FakeSession:
        self._faults[url] = {"kind": "html", "html": html, "left": None}
        return self

    def fail_timeout(self, url: str, times: int | None = None) -> FakeSession:
        self._faults[url] = {"kind": "timeout", "left": times}
        return self

    def count(self, url: str) -> int:
        return self.calls.count(url)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        with self._lock:
            self.calls.append(url)
            fault = self._faults.get(url)
            if fault is not None and fault["left"] is not None:
                if fault["left"] <= 0:
                    fault = None  # 次数用尽,恢复正常
                else:
                    fault["left"] -= 1
        if fault is not None:
            if fault["kind"] == "timeout":
                raise requests.Timeout(f"timeout: {url}")
            if fault["kind"] == "html":
                return FakeResponse(url, 200, fault["html"], "text/html; charset=utf-8")
            return FakeResponse(url, fault["status"], "error")
        if url not in self.pages:
            return FakeResponse(url, 404, "not found")
        return FakeResponse(url, 200, self.pages[url])


@pytest.fixture
def fake_session() -> FakeSession:
    return FakeSession()


# ---------------------------------------------------------------------------
# 语料写入辅助函数
# ---------------------------------------------------------------------------


def write_corpus(db_path: Path, chunks: list[tuple[str, str, str, str]]) -> Path:
    """把 (url, title, heading, text) 列表写入测试知识库并返回 db_path。

    create_schema 在调用时才导入(codegen.retriever 在任务 5.1 才实现)。
    """
    from codegen import retriever  # 延迟导入

    conn = sqlite3.connect(db_path)
    try:
        retriever.create_schema(conn)
        conn.executemany(
            "INSERT INTO chunks (title, heading, text, url, ord) VALUES (?, ?, ?, ?, ?)",
            [(title, heading, text, url, i) for i, (url, title, heading, text) in enumerate(chunks)],
        )
        meta = {
            "built_at": datetime.now(timezone.utc).isoformat(),
            "source": "test",
            "pages": str(len({c[0] for c in chunks})),
            "chunks": str(len(chunks)),
            "schema_version": str(getattr(retriever, "SCHEMA_VERSION", 1)),
        }
        conn.executemany("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", list(meta.items()))
        conn.commit()
    finally:
        conn.close()
    return db_path


# ---------------------------------------------------------------------------
# fake 聊天模型:脚本化的生成与审核响应
# ---------------------------------------------------------------------------


def make_api_error(message: str = "fake api error") -> openai.APIError:
    """构造一个可抛出的 openai.APIError。"""
    return openai.APIError(message, httpx.Request("POST", "https://fake.invalid/v1/chat/completions"), body=None)


class FakeChatModel(BaseChatModel):
    """按脚本依次返回响应的聊天模型,生成与审核各自独立计数。

    generations:每项为 str(模型输出文本)或 Exception(调用到该位置时抛出,如 make_api_error())
    reviews:每项为 (verdict, feedback) 元组、pydantic 模型实例、None(模拟无法解析)或 Exception
    脚本耗尽后再次调用会抛 AssertionError,以便发现多余调用。
    """

    generations: list[Any] = Field(default_factory=list)
    reviews: list[Any] = Field(default_factory=list)
    generate_calls: int = 0
    review_calls: int = 0
    generate_inputs: list[Any] = Field(default_factory=list)  # 每次生成收到的消息,便于断言提示词

    @property
    def _llm_type(self) -> str:
        return "fake-scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        index = self.generate_calls
        self.generate_calls += 1
        self.generate_inputs.append(messages)
        if index >= len(self.generations):
            raise AssertionError(f"生成脚本已耗尽(第 {index + 1} 次调用)")
        item = self.generations[index]
        if isinstance(item, Exception):
            raise item
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=item))])

    def with_structured_output(self, schema, **kwargs: Any):
        """返回按审核脚本取值的 Runnable,忽略 method 等参数。"""

        def next_review(_input: Any) -> Any:
            index = self.review_calls
            self.review_calls += 1
            if index >= len(self.reviews):
                raise AssertionError(f"审核脚本已耗尽(第 {index + 1} 次调用)")
            item = self.reviews[index]
            if isinstance(item, Exception):
                raise item
            if isinstance(item, tuple):
                return schema(verdict=item[0], feedback=item[1])
            return item  # BaseModel 实例或 None

        return RunnableLambda(next_review)


@pytest.fixture
def make_fake_llm():
    """工厂夹具:make_fake_llm(generations=[...], reviews=[...]) -> FakeChatModel。"""

    def factory(generations: list[Any] | None = None, reviews: list[Any] | None = None) -> FakeChatModel:
        return FakeChatModel(generations=list(generations or []), reviews=list(reviews or []))

    return factory


__all__ = [
    "FakeChatModel",
    "FakeResponse",
    "FakeSession",
    "make_api_error",
    "write_corpus",
]
