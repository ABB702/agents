"""终端输出与文件保存:用 rich 高亮显示最终代码,并按需写入 `-o` 指定的文件。

LLM 产生的文本(审核意见、警告)统一用 `rich.text.Text` 包装后再打印,
避免其中的 `[xxx]` 被当作 rich 标记而吞掉或抛出 MarkupError。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from codegen.models import OutputError

if TYPE_CHECKING:
    from rich.console import Console

# 审核未通过时使用的警告文案
_UNAPPROVED_WARNING = "审核未通过:以下代码未能通过 LLM 审核,请自行核对 API 用法"


def save_code(code: str, path: Path) -> None:
    """将代码以 UTF-8 编码写入 path;写入失败时抛出包含路径与原因的 OutputError。"""
    try:
        Path(path).write_text(code, encoding="utf-8")
    except OSError as e:
        raise OutputError(f"{path}: {e}") from e


def render_result(
    console: Console,
    *,
    code: str,
    warnings: list[str],
    approved: bool,
    feedback: str,
    rework_rounds: int,
    output_path: Path | None,
) -> None:
    """在终端展示最终结果,随后(如有需要)保存到文件。

    显示顺序:警告 → 代码 → 返工次数 → (未通过时)审核未通过警告与审核意见面板
    → (output_path 非空且代码非空时)保存并打印保存路径。
    文件在终端展示之后才写入,因此写入失败抛出 OutputError 时,用户已看到代码。
    """
    # 1. 警告(格式化失败、未安装 ruff、审核未通过等)
    for warning in warnings:
        console.print(Text(f"警告:{warning}", style="yellow"), soft_wrap=True)

    # 2. 代码块;无代码时不显示
    if code:
        console.print(Syntax(code, "python", theme="monokai"))

    # 3. 返工次数
    console.print(Text(f"返工次数:{rework_rounds}"), soft_wrap=True)

    # 4. 审核未通过:警告(若 warnings 中已包含则不重复)与审核意见面板
    if not approved:
        if not any(w.startswith("审核未通过") for w in warnings):
            console.print(
                Text(f"警告:{_UNAPPROVED_WARNING}", style="yellow"), soft_wrap=True
            )
        console.print(
            Panel(
                Text(feedback or "(无审核意见)"),
                title="审核意见",
                border_style="red",
            )
        )

    # 5. 保存文件:仅当指定了路径且有代码时才写入,写入在终端展示之后
    if output_path is not None and code:
        save_code(code, output_path)
        console.print(Text(f"已保存到:{output_path}", style="green"), soft_wrap=True)
