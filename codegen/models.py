"""数据模型:知识库片段、构建报告、审核结论、图状态、运行时上下文与自定义异常。

注意:`Retriever` 与 `Console` 仅在 `TYPE_CHECKING` 下导入,避免与 retriever / renderer
模块产生循环依赖。因此 `Context` 中对应字段的注解在运行时无法被解析为真实类型,
这对 LangGraph 的 `context_schema` 没有影响(它只需要 `Context` 是可实例化的类)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from rich.console import Console

    from codegen.retriever import Retriever

# 审核结论的取值
Verdict = Literal["通过", "不通过"]


# ---------------------------------------------------------------------------
# 知识库相关模型
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Chunk:
    """文档切分后的一个文本片段,是知识库存储与检索的最小单元。"""

    url: str  # 来源页面 URL
    title: str  # 页面标题
    heading: str  # 小节标题路径,如 "Checkpointers > Threads"
    text: str  # 片段正文


@dataclass
class BuildReport:
    """知识库构建结果报告。"""

    pages: int = 0  # 已写入的页面数
    chunks: int = 0  # 已写入的 Chunk 数
    failures: list[tuple[str, str]] = field(default_factory=list)  # (URL, 失败原因)


# ---------------------------------------------------------------------------
# 审核结论
# ---------------------------------------------------------------------------
class ReviewVerdict(BaseModel):
    """Reviewer_Node 输出的结构化审核结论。"""

    verdict: Literal["通过", "不通过"] = Field(description="审核结论")
    feedback: str = Field(description="审核意见;不通过时必须说明具体问题和修改建议")


# ---------------------------------------------------------------------------
# 图状态与运行时上下文
# ---------------------------------------------------------------------------
class State(TypedDict, total=False):
    """Workflow_Graph 的状态。不挂 checkpointer,因此可以直接存放 dataclass 对象。"""

    requirement: str  # 用户需求
    chunks: list[Chunk]  # 检索结果(可为空)
    code: str | None  # 当前生成的代码;生成无代码时保留上一次的值
    verdict: Verdict | None  # 最近一次审核结论
    feedback: str  # 最近一次审核意见
    rework_rounds: int  # 已用返工次数,0..2
    final_code: str  # 格式化后的最终代码,无代码时为空串
    warnings: list[str]  # 格式化与审核警告


@dataclass
class Context:
    """通过 LangGraph 的 `context_schema` 注入节点的运行时依赖。"""

    llm: BaseChatModel  # 聊天模型(测试时可注入 fake 模型)
    retriever: Retriever  # 本地 FTS5 检索器
    console: Console  # rich 终端
    output_path: Path | None = None  # `-o` 指定的保存路径


# ---------------------------------------------------------------------------
# 自定义异常
# ---------------------------------------------------------------------------
class KnowledgeBaseBuildError(Exception):
    """知识库构建失败(索引无法获取、无 Python 页面、全部页面失败等)。"""


class EmptyRequirementError(ValueError):
    """用户需求为空或仅含空白字符。"""


class FetchError(Exception):
    """单个页面或索引抓取失败(状态码异常、返回 HTML 等)。"""


class OutputError(Exception):
    """写入 `-o` 指定文件失败,消息包含路径与原因。"""
