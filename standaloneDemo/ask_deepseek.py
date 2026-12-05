"""调用 DeepSeek（OpenAI 兼容接口），问一句“你是谁”。"""
from pathlib import Path

from openai import APIError, OpenAI

# 密钥单独存放在上一级目录(agents/)的文件里，该文件已加入 .gitignore
KEY_FILE = Path(__file__).parent.parent / "deepseek_api_key.txt"


def main() -> None:
    if not KEY_FILE.exists():
        raise SystemExit(f"找不到密钥文件：{KEY_FILE}")
    api_key = KEY_FILE.read_text(encoding="utf-8").strip()

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    try:
        resp = client.chat.completions.create(
            model="deepseek-flash",
            messages=[{"role": "user", "content": "你支持多模态么"}],
        )
    except APIError as e:
        raise SystemExit(f"调用 DeepSeek 失败：{e}")

    print(resp.choices[0].message.content)


if __name__ == "__main__":
    main()
