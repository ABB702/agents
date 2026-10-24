"""代码格式化:通过 ``python -m ruff format`` 经标准输入格式化生成的代码。

任何失败(未安装、语法错误、超时、无法启动子进程)都回退为原始代码并附带警告,
不抛出异常,也不创建临时文件。
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import dataclass

# ruff 未安装时的提示(需求 9.3)
_NOT_INSTALLED_WARNING = (
    "未安装 ruff,已输出未格式化的代码。请运行:pip install ruff==0.17.2"
)

# 子进程超时秒数
_TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class FormatResult:
    """格式化结果:code 为最终代码,warning 非空表示已回退为原始代码。"""

    code: str
    warning: str | None


def _failed(code: str, reason: str) -> FormatResult:
    """回退为原始代码并附带"格式化失败"警告。"""
    return FormatResult(code, f"格式化失败:{reason}")


def format_code(code: str) -> FormatResult:
    """使用 ruff 格式化代码;失败时返回原始代码与警告。"""
    # 先区分"未安装"与"格式化失败"(未安装时 -m ruff 只会报 No module named)
    if importlib.util.find_spec("ruff") is None:
        return FormatResult(code, _NOT_INSTALLED_WARNING)

    try:
        # 用 sys.executable -m ruff,不依赖 PATH;--isolated 忽略用户本机的 ruff 配置;
        # 代码经 stdin 传入、结果从 stdout 读取,不创建临时文件(需求 9.4)
        proc = subprocess.run(
            [sys.executable, "-m", "ruff", "format", "--isolated", "-"],
            input=code.encode("utf-8"),
            capture_output=True,
            check=False,
            timeout=_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return _failed(code, f"ruff 运行超过 {_TIMEOUT_SECONDS} 秒")
    except OSError as e:
        return _failed(code, f"无法运行 ruff:{e}")

    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", "replace").strip()
        return _failed(code, stderr or f"ruff 返回码 {proc.returncode}")

    return FormatResult(proc.stdout.decode("utf-8"), None)
