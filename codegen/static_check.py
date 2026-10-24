"""静态检查:使用 `ast.parse` 检查生成代码的语法正确性。

纯函数,无副作用;失败时生成包含错误类型、行号和错误信息的审核意见。
"""

from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class CheckResult:
    """静态检查结果。

    ok 为 True 时 feedback 为空串;否则 feedback 为可直接作为审核意见的文本。
    """

    ok: bool
    feedback: str


def check_syntax(code: str) -> CheckResult:
    """用 `ast.parse` 检查 code 的语法。

    - `SyntaxError`(含 `IndentationError`、`TabError` 等子类):
      feedback 为 `类型名: 第 N 行: 信息`,例如 `SyntaxError: 第 3 行: invalid syntax`;
      行号缺失时写成 `行号未知`,信息缺失时退回 `str(e)`。
    - `ValueError`(例如源码含空字节):同样视为不通过,feedback 为 `类型名: 信息`。
    - `RecursionError`(嵌套过深导致解析器栈溢出):同样视为不通过,
      避免异常穿透到图节点中断整个流程。
    """
    try:
        ast.parse(code)
    except SyntaxError as e:
        name = type(e).__name__
        where = f"第 {e.lineno} 行" if e.lineno is not None else "行号未知"
        msg = e.msg or str(e) or "未知错误"
        return CheckResult(ok=False, feedback=f"{name}: {where}: {msg}")
    except (ValueError, RecursionError) as e:
        name = type(e).__name__
        msg = str(e) or "未知错误"
        return CheckResult(ok=False, feedback=f"{name}: {msg}")
    return CheckResult(ok=True, feedback="")
