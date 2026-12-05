"""Python 代码生成助手:命令行入口。

用户输入一段自然语言需求,系统从本地 SQLite FTS5 知识库检索 LangChain / LangGraph /
LangSmith 的 Python 官方文档片段,由 LLM 生成代码,经过静态检查与 LLM 审核(不通过时带
审核意见返工,最多 2 次),再用 ruff 格式化,最后用 rich 高亮输出到终端,可选保存到文件。

运行方式(使用项目虚拟环境,下面两种等价,与当前工作目录无关):
    python -X utf8 codegen/code_generation_assistant.py "需求" -o out.py
    python -X utf8 -m codegen.code_generation_assistant "需求" -o out.py   # 需在 agents 目录下

常用参数:
    requirement        需求文本(可选;缺省时在终端提示输入一次)
    -o / --output      把生成的代码以 UTF-8 保存到指定文件
    --refresh-kb       重新抓取文档并重建知识库
    -k / --top-k       检索返回的文档片段数(正整数,默认 5)

提示:文档是英文,检索只使用需求中的英文/数字词,建议在需求里带上关键 API 名称
(如 StateGraph、checkpointer)以提高命中率。

退出码:0 成功;1 用法错误、知识库构建失败、文件写入失败或无代码;2 LLM 接口错误。
"""

import argparse
import sys
from pathlib import Path

import openai
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)

# 直接运行本文件(python path/to/code_generation_assistant.py)时,sys.path[0] 是 codegen 目录本身,
# 找不到 codegen 包;这里把它换成上一级 agents 目录(替换而不是追加,避免 codegen 内的
# config.py、models.py 等同名模块遮蔽其他库)。以 -m 方式运行时 __package__ 非空,不会执行。
if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parent.parent)

from codegen.config import DB_PATH, DEFAULT_TOP_K
from codegen.graph import build_graph
from codegen.kb_builder import build_knowledge_base
from codegen.llm import create_llm, load_api_key, redact
from codegen.models import (
    Context,
    EmptyRequirementError,
    KnowledgeBaseBuildError,
    OutputError,
)
from codegen.retriever import Retriever, is_ready


# ---------------------------------------------------------------------------
# 参数解析与需求校验
# ---------------------------------------------------------------------------
def _positive_int(value: str) -> int:
    """argparse 的 type:把字符串解析为正整数,非法值给出清晰的中文报错。"""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"必须是正整数,收到:{value!r}") from None
    if number <= 0:
        raise argparse.ArgumentTypeError(f"必须是正整数(大于 0),收到:{value!r}")
    return number


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m codegen.code_generation_assistant",
        description=(
            "根据自然语言需求和 LangChain / LangGraph / LangSmith 的 Python 官方文档,"
            "生成经过静态检查与审核的 Python 代码。"
        ),
    )
    parser.add_argument(
        "requirement",
        nargs="?",
        help="代码需求的文本描述;省略时会在终端提示输入一次",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="把生成的代码以 UTF-8 编码保存到该文件路径",
    )
    parser.add_argument(
        "--refresh-kb",
        action="store_true",
        help="重新抓取官方文档并重建本地知识库(失败时保留原有知识库)",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=_positive_int,
        default=DEFAULT_TOP_K,
        metavar="N",
        help="检索时返回的文档片段数,必须为正整数(默认:%(default)s)",
    )
    return parser


def validate_requirement(text: str) -> str:
    """去除需求文本的首尾空白;结果为空则抛 EmptyRequirementError。

    str.strip() 默认会去掉包括全角空格在内的所有 Unicode 空白,这里保持该行为。
    """
    cleaned = text.strip()
    if not cleaned:
        raise EmptyRequirementError("需求不能为空")
    return cleaned


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _eprint(message: str) -> None:
    """向 stderr 输出一行信息(调用方负责确保不含密钥)。"""
    print(message, file=sys.stderr)


def _read_requirement(args: argparse.Namespace) -> str:
    """取得原始需求文本:优先位置参数,缺省时提示输入一次;EOF 视为空。"""
    if args.requirement is not None:
        return args.requirement
    try:
        return input("请输入代码需求:")
    except EOFError:
        return ""


def _build_kb_with_progress(console: Console):
    """构建知识库并在终端显示进度条;返回 BuildReport。

    进度信息只含页面计数,不含密钥。构建异常原样向上抛出,由调用方处理。
    """
    console.print("首次构建知识库,需要联网抓取文档,耗时可能较长")
    columns = (
        TextColumn("抓取文档"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
    )
    with Progress(*columns, console=console, transient=True) as bar:
        # 页面总数在索引遍历完成后才知道,首次回调时再补上
        task = bar.add_task("build", total=None)

        def on_progress(done: int, total: int) -> None:
            bar.update(task, completed=done, total=total)

        return build_knowledge_base(DB_PATH, progress=on_progress)


def main(argv: list[str] | None = None) -> int:
    """命令行入口。返回退出码:0 成功;1 用法/构建/写文件错误或无代码;2 LLM 接口错误。"""
    args = build_parser().parse_args(argv)

    # 1. 取得并校验需求:失败时不读密钥、不联网
    try:
        requirement = validate_requirement(_read_requirement(args))
    except EmptyRequirementError as e:
        _eprint(str(e))
        return 1

    # 2. 读取密钥:缺文件时 SystemExit 自然退出,消息只含路径
    api_key = load_api_key()

    console = Console()

    # 3. 知识库:仅在显式刷新或尚不可用时才联网构建
    if args.refresh_kb or not is_ready(DB_PATH):
        try:
            report = _build_kb_with_progress(console)
        except KnowledgeBaseBuildError as e:
            _eprint(f"知识库构建失败:{redact(str(e), api_key)}")
            return 1
        except Exception as e:  # noqa: BLE001 - 任何构建异常都按构建失败处理,旧库保持不变
            _eprint(f"知识库构建失败:{type(e).__name__}: {redact(str(e), api_key)}")
            return 1
        console.print(
            f"知识库构建完成:写入 {report.pages} 个页面、{report.chunks} 个 Chunk,"
            f"失败页面 {len(report.failures)} 个",
            markup=False,
            highlight=False,
        )

    # 4. 组装依赖并运行图
    context = Context(
        llm=create_llm(api_key),
        retriever=Retriever(DB_PATH, top_k=args.top_k),
        console=console,
        output_path=Path(args.output) if args.output else None,
    )
    try:
        result = build_graph().invoke(
            {"requirement": requirement, "rework_rounds": 0, "warnings": []},
            context=context,
            config={"recursion_limit": 40},
        )
    except openai.APIError as e:
        _eprint(f"LLM 接口错误 {type(e).__name__}: {redact(str(e), api_key)}")
        return 2
    except OutputError as e:
        _eprint(f"保存文件失败:{redact(str(e), api_key)}")
        return 1

    # 5. 审核最终未通过但有代码时仍返回 0;从未产出代码返回 1
    if not result.get("final_code"):
        _eprint("未生成任何代码,请调整需求描述后重试")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
