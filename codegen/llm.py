"""LLM 客户端:读取密钥、创建 ChatOpenAI、错误文本脱敏。

构造参数与 shortest_path_langchain.py 保持一致。密钥只在 create_llm 中使用,
不写日志,也不放进 State / Context;向终端输出的错误消息应先经过 redact。
"""

from __future__ import annotations

from pathlib import Path

from langchain_openai import ChatOpenAI

from codegen.config import BASE_URL, KEY_FILE, MODEL


def load_api_key(path: Path = KEY_FILE) -> str:
    """读取 API 密钥并去除首尾空白。

    文件不存在时以 SystemExit 退出,消息只含文件路径,不含任何文件内容。
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"找不到密钥文件:{path}")
    return path.read_text(encoding="utf-8").strip()


def create_llm(api_key: str) -> ChatOpenAI:
    """按 DeepSeek 兼容接口约定创建 ChatOpenAI。"""
    return ChatOpenAI(
        model=MODEL,
        api_key=api_key,
        base_url=BASE_URL,
        # 关闭思考模式:它与强制 tool_choice(结构化输出)不兼容
        extra_body={"thinking": {"type": "disabled"}},
    )


def redact(text: str, secret: str) -> str:
    """把 text 中出现的所有 secret 替换为 ***;secret 为空串时原样返回。"""
    if not secret:
        return text
    return text.replace(secret, "***")
