"""多 agent 协作求最短操作序列：从初始数变到目标数。

四个“算子 agent”各自只会一种运算（+1、-1、*2、/2），另有一个“调度 agent”负责规划并
逐步指派它们干活。调度 agent 通过 Agent.as_tool 把四个算子 agent 当作工具来调用。

- 当前数保存在共享的 context（Puzzle）里，算子 agent 的工具直接读写它，
  因此调度 agent 不会因为抄错数字而算错；
- 调度 agent 最多 MAX_TURNS（100）轮模型调用；
- 求解结束后，用 BFS 算出真正的最短步数，对比 agent 团队的结果（BFS 只用于校验，不提供给模型）。

用法：
    python -X utf8 shortest_path_agents.py [初始数] [目标数] [-v] [--think]

    -v       打印每一次 LLM 调用的细节：输入、模型回复的文字、工具调用及参数、token 用量
    --think  让调度员开启 DeepSeek 思考模式，并在 -v 下打印它的推理过程（reasoning）
"""
import argparse
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from agents import (
    Agent,
    MaxTurnsExceeded,
    ModelSettings,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    RunHooks,
    Runner,
    function_tool,
    set_tracing_disabled,
)
from openai import APIError, AsyncOpenAI

# 密钥单独存放在上一级目录(agents/)的文件里，该文件已加入 .gitignore
KEY_FILE = Path(__file__).parent.parent / "deepseek_api_key.txt"
MODEL = "deepseek-flash"
# 非思考模式，tool calling 流程更简单；调度 agent 禁止并行调用，因为所有运算共享同一个“当前数”
SETTINGS = ModelSettings(extra_body={"thinking": {"type": "disabled"}}, parallel_tool_calls=False)
# 只给调度员开思考模式（它负责规划）；算子 agent 只是执行单一运算，开了只会浪费 token
THINK_SETTINGS = ModelSettings(extra_body={"thinking": {"type": "enabled"}}, parallel_tool_calls=False)
MAX_TURNS = 100  # 调度 agent 的最大轮次
DEFAULT_START, DEFAULT_TARGET = 3, 25

# 四种运算；返回 None 表示该运算在此数上不可用（只有 /2 会遇到奇数）
OPS = {
    "+1": lambda x: x + 1,
    "-1": lambda x: x - 1,
    "*2": lambda x: x * 2,
    "/2": lambda x: x // 2 if x % 2 == 0 else None,
}

# 注册算子 agent：运算符 -> (agent 名, 工具名, 中文说明)
WORKERS = {
    "+1": ("加一员", "add_one", "把当前数加 1"),
    "-1": ("减一员", "sub_one", "把当前数减 1"),
    "*2": ("乘二员", "mul_two", "把当前数乘以 2"),
    "/2": ("除二员", "div_two", "把当前数除以 2（只有当前数为偶数时才能成功）"),
}

# 默认会把 trace 上传到 OpenAI，需要 OpenAI 的密钥；这里只用 DeepSeek，所以关闭
set_tracing_disabled(True)


# ---------- 共享状态 ----------
@dataclass
class Puzzle:
    start: int
    target: int
    current: int = field(init=False)
    ops: list[str] = field(default_factory=list)  # 已执行的运算序列

    def __post_init__(self) -> None:
        self.current = self.start

    @property
    def limit(self) -> int:
        """数值允许的上界；BFS 校验用同一个范围，保证两边口径一致。"""
        return 4 * max(self.start, self.target) + 10

    def apply(self, op: str) -> str:
        """执行一次运算，返回给 agent 看的结果文字。"""
        cur = self.current
        new = OPS[op](cur)
        if new is None:
            return f"失败：{cur} 是奇数，不能除以 2。当前数仍为 {cur}。"
        if not 0 <= new <= self.limit:
            return f"失败：结果 {new} 超出允许范围 [0, {self.limit}]。当前数仍为 {cur}。"
        self.current = new
        self.ops.append(op)
        print(f"  [第 {len(self.ops)} 步] {cur} {op} → {new}")
        tail = "已到达目标，不要再做任何运算。" if new == self.target else f"目标是 {self.target}。"
        return f"成功：{cur} {op} = {new}。当前数为 {new}，{tail}"


# ---------- 观察 LLM 的执行细节 ----------
def short(text: object, limit: int = 600) -> str:
    """转成字符串并截断，避免长内容刷屏。"""
    s = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + f"…（共 {len(s)} 字，已截断）"


def indent(text: str, prefix: str = "│ ") -> str:
    """给多行文字的每一行加前缀，方便看出属于哪次调用。"""
    return "\n".join(prefix + line for line in text.splitlines())


class TraceHooks(RunHooks):
    """打印每次 LLM 调用的输入、推理过程、回复文字、工具调用和 token 用量。"""

    def __init__(self) -> None:
        self.calls = 0
        self.seen_prompts: set[str] = set()  # 已打印过 system prompt 的 agent，避免重复打印

    async def on_llm_start(self, context, agent, system_prompt, input_items) -> None:
        self.calls += 1
        print(f"\n┌─ LLM 调用 #{self.calls} · {agent.name} · 历史共 {len(input_items)} 条")
        if agent.name not in self.seen_prompts:
            self.seen_prompts.add(agent.name)
            print(indent("[system prompt]\n" + short(system_prompt or "", 1500)))
        print(indent("[最新输入] " + short(input_items[-1], 500)))

    async def on_llm_end(self, context, agent, response) -> None:
        for item in response.output:
            kind = getattr(item, "type", "")
            if kind == "reasoning":
                parts = [p.text for p in (item.summary or [])] + [p.text for p in (getattr(item, "content", None) or [])]
                print(indent("[思考] " + short("\n".join(parts) or "（空）", 3000)))
            elif kind == "message":
                text = "".join(getattr(p, "text", "") for p in item.content)
                print(indent("[回复文字] " + short(text or "（空）", 1500)))
            elif kind == "function_call":
                print(indent(f"[调用工具] {item.name}({item.arguments})"))
            else:
                print(indent(f"[{kind}] {short(item, 300)}"))
        u = response.usage
        print(f"└─ token：输入 {u.input_tokens}，输出 {u.output_tokens}，合计 {u.total_tokens}")

    async def on_tool_end(self, context, agent, tool, result) -> None:
        print(f"   ↳ 工具 {tool.name} 返回：{short(result, 300)}")


# ---------- 算子 agent ----------
def make_worker(op: str, model: OpenAIChatCompletionsModel) -> Agent:
    """造一个只会运算 op 的 agent，它唯一的工具就是对共享状态执行 op。"""
    name, tool_name, desc = WORKERS[op]

    def run_op(ctx: RunContextWrapper[Puzzle]) -> str:
        return ctx.context.apply(op)

    tool = function_tool(run_op, name_override=tool_name, description_override=desc)
    return Agent[Puzzle](
        name=name,
        instructions=(
            f"你是{name}，只会一种运算：{desc}。收到任何指令后，必须且只能调用一次 {tool_name} 工具，"
            "然后把工具返回的结果原样告诉调度者，不要添加其他内容。"
        ),
        model=model,
        model_settings=ModelSettings(extra_body=SETTINGS.extra_body),
        tools=[tool],
    )


def make_orchestrator(model: OpenAIChatCompletionsModel, think: bool = False, hooks: RunHooks | None = None) -> Agent:
    worker_tools = [
        make_worker(op, model).as_tool(
            tool_name=f"ask_{WORKERS[op][1]}",
            tool_description=f"指派{WORKERS[op][0]}：{WORKERS[op][2]}。输入任意文字（如“执行”）即可。",
            max_turns=3,  # 算子 agent 只需 调用工具 + 回复 两轮
            # 嵌套运行不会自动继承外层的 hooks，要单独传，否则看不到算子 agent 内部的 LLM 调用
            hooks=hooks,
        )
        for op in OPS
    ]
    return Agent[Puzzle](
        name="调度员",
        instructions=(
            "你是调度员，管理四位算子员：加一员(+1)、减一员(-1)、乘二员(*2)、除二员(/2)。\n"
            "任务：用最少的运算步数，把初始数变成目标数。你自己不能计算，只能通过工具指派算子员执行，"
            "每次指派执行一步，工具会返回执行后的当前数。\n"
            "做法：\n"
            "1. 先在回复里写出完整计划（建议从目标数倒推：目标为偶数时可由 目标/2 乘 2 得到，"
            "其余情况考虑 ±1 后再倒推），确认步数最少后再开始指派；\n"
            "2. 每次只指派一位算子员；如果某步失败（如奇数不能除以 2），根据返回的当前数重新规划；\n"
            "3. 当前数等于目标数时立刻停止，用中文简要汇报最终的运算序列和步数。"
        ),
        model=model,
        model_settings=THINK_SETTINGS if think else SETTINGS,
        tools=worker_tools,
    )


# ---------- 校验用：BFS 求真正的最短步数 ----------
def bfs_shortest(start: int, target: int, limit: int) -> list[str] | None:
    # prev 记录“每个数是从哪个数、通过哪个运算得到的”，同时兼任“已访问集合”
    prev: dict[int, tuple[int, str] | None] = {start: None}
    queue = deque([start])
    while queue:
        x = queue.popleft()
        if x == target:
            path: list[str] = []
            while prev[x] is not None:
                x, op = prev[x]
                path.append(op)
            return path[::-1]  # 从终点回溯收集的，反转后才是从起点出发的顺序
        for op, fn in OPS.items():
            y = fn(x)
            if y is not None and 0 <= y <= limit and y not in prev:
                prev[y] = (x, op)
                queue.append(y)
    return None


# ---------- 入口 ----------
def main() -> None:
    parser = argparse.ArgumentParser(description="多 agent 协作求最短操作序列")
    parser.add_argument("start", nargs="?", type=int, default=DEFAULT_START, help="初始数")
    parser.add_argument("target", nargs="?", type=int, default=DEFAULT_TARGET, help="目标数")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印每次 LLM 调用的细节")
    parser.add_argument("--think", action="store_true", help="调度员开启思考模式")
    args = parser.parse_args()
    start, target = args.start, args.target
    if start < 0 or target < 0:
        raise SystemExit("初始数和目标数都必须是非负整数")
    if not KEY_FILE.exists():
        raise SystemExit(f"找不到密钥文件：{KEY_FILE}")

    client = AsyncOpenAI(api_key=KEY_FILE.read_text(encoding="utf-8").strip(), base_url="https://api.deepseek.com")
    model = OpenAIChatCompletionsModel(model=MODEL, openai_client=client)  # DeepSeek 只支持 Chat Completions

    puzzle = Puzzle(start, target)
    hooks = TraceHooks() if args.verbose else None
    print(f"初始数 {start}，目标数 {target}，调度员最多 {MAX_TURNS} 轮\n")
    try:
        result = Runner.run_sync(
            make_orchestrator(model, think=args.think, hooks=hooks),
            f"初始数是 {start}，目标数是 {target}，请开始。",
            context=puzzle,  # 这就是工具里 ctx.context 拿到的那个对象
            max_turns=MAX_TURNS,
            hooks=hooks,  # 调度员自己的 LLM 调用由这里的 hooks 观察；算子 agent 的在 as_tool 里挂
        )
        print(f"\n调度员> {result.final_output}")
    except MaxTurnsExceeded:
        print(f"\n调度员> （超过 {MAX_TURNS} 轮，未能完成）")
    except APIError as e:
        raise SystemExit(f"调用 DeepSeek 失败：{e}")

    # 用 BFS 校验 agent 团队的结果
    best = bfs_shortest(start, target, puzzle.limit)
    reached = puzzle.current == target
    print("\n===== 结果 =====")
    print(f"到达目标：{'是' if reached else '否'}（当前数 {puzzle.current}）")
    print(f"agent 团队：{len(puzzle.ops)} 步  {' '.join(puzzle.ops) or '-'}")
    print(f"BFS 最短：  {len(best)} 步  {' '.join(best) or '-'}")
    if reached and len(puzzle.ops) == len(best):
        print("结论：已得到最短流程")
    elif reached:
        print(f"结论：到达了目标，但比最短多 {len(puzzle.ops) - len(best)} 步")
    else:
        print("结论：未到达目标")


if __name__ == "__main__":
    main()
