"""DeepSeek 多轮对话 + get_weather 工具调用。

历史对话超过 TOKEN_LIMIT（用 DeepSeek 分词器计数）时，自动把旧对话压缩成摘要。

用法：
    python ask_weather.py ["首个问题"]    # 之后可继续提问，空行或 exit 退出
提示词：
你运行在一个和思考、行动、观察和回答的循环，在循环结束时，你输出最终的答案。
用 “思考” 来描述你对被问问题的想法。
用 “操作” 运行您可用的操作之一。
“观察” 将是运行这些操作的结果。
“答案” 将是分析观察结果的结果。
"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from deepseek_tokenizer import ds_token
from openai import APIError, OpenAI

# 密钥单独存放在上一级目录(agents/)的文件里，该文件已加入 .gitignore
KEY_FILE = Path(__file__).parent.parent / "deepseek_api_key.txt"
MODEL = "deepseek-flash"
NO_THINK = {"thinking": {"type": "disabled"}}  # 非思考模式，tool calling 流程更简单
DEFAULT_QUESTION = "杭州现在天气怎么样？适合出门跑步吗？"
TOKEN_LIMIT = 1000  # 历史超过该 token 数就压缩
MAX_ROUNDS = 5  # 单个问题最多几轮工具调用，防止死循环

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# WMO 天气代码 -> 中文描述
WEATHER_CODES = {
    0: "晴", 1: "大部晴朗", 2: "多云", 3: "阴", 45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨", 61: "小雨", 63: "中雨", 65: "大雨",
    71: "小雪", 73: "中雪", 75: "大雪", 80: "小阵雨", 81: "阵雨", 82: "强阵雨",
    95: "雷暴", 96: "雷暴伴小冰雹", 99: "雷暴伴大冰雹",
}

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询某个城市当前的天气。用户必须先给出城市名。",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string", "description": "城市名，例如：杭州、Tokyo"}},
            "required": ["location"],
        },
    },
}]


# ---------- 工具 ----------
def fetch(url: str, **params) -> dict:
    with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=10) as r:
        return json.load(r)


def get_weather(location: str) -> dict:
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


def run_tool(name: str, arguments: str) -> str:
    """执行模型请求的工具；任何失败都以 error 形式返回，交给模型自己解释。"""
    try:
        if name != "get_weather":
            raise ValueError(f"未知工具：{name}")
        result = get_weather(**json.loads(arguments or "{}"))
    except (OSError, ValueError, KeyError, TypeError) as e:  # 网络/超时/JSON/参数错误
        result = {"error": f"工具执行失败：{e}"}
    return json.dumps(result, ensure_ascii=False)


# ---------- token 计数与历史压缩 ----------
def as_text(m: dict) -> str:
    """把一条消息转成纯文本（内容 + 工具调用）。"""
    calls = "".join(c["function"]["name"] + c["function"]["arguments"] for c in m.get("tool_calls", []))
    return (m.get("content") or "") + calls


def count_tokens(messages: list[dict]) -> int:
    # 每条消息加 4 个 token 作为角色/分隔符的粗略开销；不含 tools 定义本身
    return sum(len(ds_token.encode(as_text(m))) + 4 for m in messages)


def compress(client: OpenAI, messages: list[dict]) -> list[dict]:
    """把最近一个问题之前的历史压缩成一条摘要；当前问题（含工具调用）原样保留。"""
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    head, tail = messages[:last_user], messages[last_user:]
    if not head:
        return messages
    transcript = "\n".join(f"{m['role']}: {as_text(m)}" for m in head)
    summary = client.chat.completions.create(
        model=MODEL,
        extra_body=NO_THINK,
        messages=[{"role": "user", "content": "请用不超过 150 字总结下面的对话，"
                                              "保留城市、关键天气数据和用户偏好：\n" + transcript}],
    ).choices[0].message.content
    return [{"role": "system", "content": f"此前对话的摘要：{summary}"}, *tail]


# ---------- 对话 ----------
def chat_turn(client: OpenAI, messages: list[dict], question: str) -> str:
    messages.append({"role": "user", "content": question})
    for _ in range(MAX_ROUNDS):
        before = count_tokens(messages)
        if before > TOKEN_LIMIT:
            messages[:] = compress(client, messages)
            after = count_tokens(messages)
            if after < before:
                print(f"[压缩历史] {before} → {after} tokens")

        msg = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, extra_body=NO_THINK
        ).choices[0].message
        entry = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            entry["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls
            ]
        messages.append(entry)
        if not msg.tool_calls:
            return msg.content

        for c in msg.tool_calls:
            result = run_tool(c.function.name, c.function.arguments)
            print(f"[工具] {c.function.name}({c.function.arguments}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
    return "（超过最大轮数，未得到最终回答）"

# printf '北京呢？\n上海呢？\n' | python -X utf8 ask_weather.py "杭州天气怎么样？"

def main() -> None:
    if not KEY_FILE.exists():
        raise SystemExit(f"找不到密钥文件：{KEY_FILE}")
    client = OpenAI(api_key=KEY_FILE.read_text(encoding="utf-8").strip(), base_url="https://api.deepseek.com")

    messages: list[dict] = []
    question = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION
    print(f"用户> {question}")
    try:
        while question and question != "exit":
            print(f"模型> {chat_turn(client, messages, question)}")
            question = input("\n用户> ").strip()
    except EOFError:
        pass
    except APIError as e:
        raise SystemExit(f"调用 DeepSeek 失败：{e}")


if __name__ == "__main__":
    main()
