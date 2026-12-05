"""用 OpenAI Agents SDK 重写的 ask_weather：DeepSeek 多轮对话 + get_weather 工具。

和 ask_weather.py 的区别：工具调用循环、参数 schema 生成、错误回传都由框架负责，
这里只保留工具本身、历史压缩和对话入口。

历史超过 TOKEN_LIMIT（用 DeepSeek 分词器计数）时，自动把旧对话压缩成摘要。

用法：
    python ask_weather_agent.py ["首个问题"]    # 之后可继续提问，空行或 exit 退出
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from agents import (
    Agent,
    MaxTurnsExceeded,
    ModelSettings,
    OpenAIChatCompletionsModel,
    RunHooks,
    Runner,
    function_tool,
    set_tracing_disabled,
)
from deepseek_tokenizer import ds_token
from openai import APIError, AsyncOpenAI

# 密钥单独存放在上一级目录(agents/)的文件里，该文件已加入 .gitignore
KEY_FILE = Path(__file__).parent.parent / "deepseek_api_key.txt"
MODEL = "deepseek-flash"
# 非思考模式，tool calling 流程更简单
SETTINGS = ModelSettings(extra_body={"thinking": {"type": "disabled"}})
DEFAULT_QUESTION = "杭州现在天气怎么样？适合出门跑步吗？"
TOKEN_LIMIT = 1000  # 历史超过该 token 数就压缩
MAX_TURNS = 5  # 单个问题最多几轮模型调用，防止死循环

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# WMO 天气代码 -> 中文描述
WEATHER_CODES = {
    0: "晴", 1: "大部晴朗", 2: "多云", 3: "阴", 45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨", 61: "小雨", 63: "中雨", 65: "大雨",
    71: "小雪", 73: "中雪", 75: "大雪", 80: "小阵雨", 81: "阵雨", 82: "强阵雨",
    95: "雷暴", 96: "雷暴伴小冰雹", 99: "雷暴伴大冰雹",
}

# 默认会把 trace 上传到 OpenAI，需要 OpenAI 的密钥；这里只用 DeepSeek，所以关闭
set_tracing_disabled(True)


# ---------- 工具 ----------
def fetch(url: str, **params) -> dict:
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=10) as r:
        return json.load(r)


@function_tool
def get_weather(location: str) -> dict:
    """查询某个城市当前的天气。用户必须先给出城市名。

    Args:
        location: 城市名，例如：杭州、Tokyo
    """
    # 网络超时等异常不用自己捕获：框架会把错误信息作为工具结果交还给模型
    places = fetch(GEO_URL, name=location, count=1, language="zh").get("results")
    if not places:
        return {"error": f"找不到城市：{location}"}
    p = places[0]
    cur = fetch(
        FORECAST_URL, latitude=p["latitude"], longitude=p["longitude"], timezone="auto",
        current="temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
    )["current"]
    return {
        "location": f"{p['name']}（{p.get('country', '')}）",
        "weather": WEATHER_CODES.get(cur["weather_code"], f"代码{cur['weather_code']}"),
        "temperature_c": cur["temperature_2m"],
        "feels_like_c": cur["apparent_temperature"],
        "humidity_percent": cur["relative_humidity_2m"],
        "wind_speed_kmh": cur["wind_speed_10m"],
        "time": cur["time"],
    }


class PrintToolHooks(RunHooks):
    """在终端打印每次工具调用及其结果。"""

    async def on_tool_end(self, context, agent, tool, result) -> None:
        print(f"[工具] {tool.name}({context.tool_arguments}) -> {result}")


# ---------- token 计数与历史压缩 ----------
def as_text(item: dict) -> str:
    """把一条输入项（消息 / 工具调用 / 工具结果）转成纯文本。"""
    content = item.get("content")
    if isinstance(content, list):  # assistant 消息的 content 是分段列表
        content = "".join(part.get("text", "") for part in content)
    parts = [content or "", item.get("name", ""), item.get("arguments", "")]
    output = item.get("output")
    parts.append(output if isinstance(output, str) else json.dumps(output, ensure_ascii=False) if output else "")
    return "".join(parts)


def count_tokens(items: list[dict]) -> int:
    # 每条加 4 个 token 作为角色/分隔符的粗略开销；不含 tools 定义本身
    return sum(len(ds_token.encode(as_text(i))) + 4 for i in items)


def compress(summarizer: Agent, items: list[dict]) -> list[dict]:
    """把整段历史压缩成一条摘要消息。"""
    transcript = "\n".join(f"{i.get('role') or i.get('type')}: {as_text(i)}" for i in items)
    summary = Runner.run_sync(
        summarizer,
        "请用不超过 150 字总结下面的对话，保留城市、关键天气数据和用户偏好：\n" + transcript,
    ).final_output
    return [{"role": "system", "content": f"此前对话的摘要：{summary}"}]


# ---------- 对话 ----------
def chat_turn(agent: Agent, summarizer: Agent, history: list[dict], question: str) -> tuple[str, list[dict]]:
    """跑一个问题，返回（回答, 新的历史）。"""
    before = count_tokens(history)
    if before > TOKEN_LIMIT:
        history = compress(summarizer, history)
        print(f"[压缩历史] {before} → {count_tokens(history)} tokens")

    result = Runner.run_sync(
        agent,
        [*history, {"role": "user", "content": question}],
        max_turns=MAX_TURNS,
        hooks=PrintToolHooks(),
    )
    return result.final_output, result.to_input_list()


# printf '北京呢？\n上海呢？\n' | python -X utf8 ask_weather_agent.py "杭州天气怎么样？"

def main() -> None:
    if not KEY_FILE.exists():
        raise SystemExit(f"找不到密钥文件：{KEY_FILE}")
    client = AsyncOpenAI(api_key=KEY_FILE.read_text(encoding="utf-8").strip(), base_url="https://api.deepseek.com")
    model = OpenAIChatCompletionsModel(model=MODEL, openai_client=client)  # DeepSeek 只支持 Chat Completions

    agent = Agent(
        name="天气助手",
        instructions="你是一个天气助手。需要实时天气时调用 get_weather 工具，然后用中文简洁地回答。",
        model=model,
        model_settings=SETTINGS,
        tools=[get_weather],
    )
    summarizer = Agent(name="摘要", instructions="你负责压缩对话历史。", model=model, model_settings=SETTINGS)

    history: list[dict] = []
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION
    print(f"用户> {question}")
    try:
        while question and question != "exit":
            try:
                answer, history = chat_turn(agent, summarizer, history, question)
                print(f"模型> {answer}")
            except MaxTurnsExceeded:
                print("模型> （超过最大轮数，未得到最终回答）")
            question = input("\n用户> ").strip()
    except EOFError:
        pass
    except APIError as e:
        raise SystemExit(f"调用 DeepSeek 失败：{e}")


if __name__ == "__main__":
    main()
