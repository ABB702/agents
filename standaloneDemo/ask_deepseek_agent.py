"""用 OpenAI Agents SDK 调用 DeepSeek（OpenAI 兼容接口），问一句“你是谁”。

DeepSeek 只支持 Chat Completions，不支持 Responses API，
所以要用 OpenAIChatCompletionsModel 包装自定义的 AsyncOpenAI 客户端。
"""
from pathlib import Path

from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled
from openai import APIError, AsyncOpenAI

# 密钥单独存放在上一级目录(agents/)的文件里，该文件已加入 .gitignore
KEY_FILE = Path(__file__).parent.parent / "deepseek_api_key.txt"
MODEL = "deepseek-flash"

# 默认会把 trace 上传到 OpenAI，需要 OpenAI 的密钥；这里只用 DeepSeek，所以关闭
set_tracing_disabled(True)


def main() -> None:
    if not KEY_FILE.exists():
        raise SystemExit(f"找不到密钥文件：{KEY_FILE}")
    api_key = KEY_FILE.read_text(encoding="utf-8").strip()

    client = AsyncOpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    agent = Agent(
        name="助手",
        instructions="你是一个乐于助人的助手，用中文简洁地回答。",
        model=OpenAIChatCompletionsModel(model=MODEL, openai_client=client),
    )

    try:
        result = Runner.run_sync(agent, "你是谁")
    except APIError as e:
        raise SystemExit(f"调用 DeepSeek 失败：{e}")

    print(result.final_output)


if __name__ == "__main__":
    main()
