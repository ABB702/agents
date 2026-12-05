"""多 agent 协作求最短操作序列：LangChain 版本（对比 shortest_path_agents.py 的 openai-agents 版本）。

结构不变：四个“算子 agent”各自只会一种运算（+1、-1、*2、/2），调度 agent 把它们当工具调用，
当前数保存在共享 context（Puzzle）里。这一版按 LangChain（1.x）的习惯用法做了几处优化：

- 结构化输入输出：工具用 response_format="content_and_artifact" 返回 (给模型看的文字, StepResult)，
  StepResult 是校验过的 Pydantic 对象，沿着“真实运算工具 → 算子 agent 的包装工具 → 调度员”一路向上
  携带，不必在每一层都转述/重新解析文字；调度员的最终答复用 response_format=Solution 收口，
  拿到的是结构化对象而不是要再解析的自然语言。
- 输出校验：main() 里拿到 Solution 后，和 Puzzle 的真实记录（权威数据）做比对，不一致就提示——
  不假定模型的自我汇报一定可信。
- 历史管理：用 SummarizationMiddleware，对话（工具调用）历史超过阈值自动压缩，避免 100 轮跑下来
  上下文无限增长。
- 轮次限制：用 ModelCallLimitMiddleware(run_limit=..., exit_behavior="end") 直接限制“模型调用次数”，
  语义上对应 openai-agents 版的 max_turns，到达上限时图正常结束而不是抛异常。

局限：DeepSeek 的思考模式和这里用到的强制 tool_choice（结构化输出、工具限流）不兼容，所以关闭了
思考模式；也因此没有 openai-agents 版里 --think 打印推理过程的功能。

用法：
    python -X utf8 shortest_path_langchain.py [初始数] [目标数] [-v]
"""
import argparse
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, SummarizationMiddleware
from langchain.tools import ToolRuntime
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

KEY_FILE = Path(__file__).parent.parent / "deepseek_api_key.txt"  # 密钥在上一级目录(agents/)
MODEL = "deepseek-flash"
MAX_TURNS = 100  # 调度 agent 的最大模型调用次数
WORKER_MAX_TURNS = 2  # 算子 agent 只需 调用工具 + 回复 两轮
SUMMARY_TRIGGER_TOKENS = 3000  # 历史超过这个 token 数就压缩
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


# ---------- 结构化输出 ----------
class StepResult(BaseModel):
    """一次运算的结构化结果：作为工具的 artifact 向上传递，不依赖任何一层 LLM 的转述。"""

    op: str
    ok: bool
    current: int  # 失败时是执行前的数，成功时是执行后的数
    note: str  # 给模型看的附加说明（失败原因 / 是否已到目标）


class Solution(BaseModel):
    """调度员的最终答复，用 response_format 强制收口成结构化对象。"""

    sequence: list[str] = Field(description='按顺序执行的运算，只用这四种符号："+1" "-1" "*2" "/2"')
    reached: bool = Field(description="是否到达目标数")


# ---------- 共享状态 ----------
@dataclass
class Puzzle:
    start: int
    target: int
    current: int = field(init=False)
    ops: list[str] = field(default_factory=list)  # 已执行的运算序列（权威记录，供最终校验用）

    def __post_init__(self) -> None:
        self.current = self.start

    @property
    def limit(self) -> int:
        """数值允许的上界；BFS 校验用同一个范围，保证两边口径一致。"""
        return 4 * max(self.start, self.target) + 10

    def apply(self, op: str) -> StepResult:
        """执行一次运算，返回结构化结果（含给模型看的文字）。"""
        cur = self.current
        new = OPS[op](cur)
        if new is None:
            return StepResult(op=op, ok=False, current=cur, note=f"失败：{cur} 是奇数，不能除以 2。")
        if not 0 <= new <= self.limit:
            return StepResult(op=op, ok=False, current=cur, note=f"失败：结果 {new} 超出允许范围 [0, {self.limit}]。")
        self.current = new
        self.ops.append(op)
        print(f"  [第 {len(self.ops)} 步] {cur} {op} → {new}")
        note = "已到达目标，不要再做任何运算。" if new == self.target else f"目标是 {self.target}。"
        return StepResult(op=op, ok=True, current=new, note=note)


def step_text(step: StepResult) -> str:
    """把结构化结果渲染成给模型看的一句话。"""
    return step.note if not step.ok else f"成功：{step.op} → 当前数 {step.current}。{step.note}"


# ---------- 观察 LLM 的执行细节 ----------
class TraceCallback(BaseCallbackHandler):
    """打印每次模型调用的输入、回复/工具调用，以及 token 用量。"""

    def __init__(self) -> None:
        self.calls = 0

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        self.calls += 1
        last = messages[0][-1]
        print(f"\n┌─ LLM 调用 #{self.calls} · {getattr(last, 'content', last)}"[:200])

    def on_llm_end(self, response, **kwargs) -> None:
        msg = response.generations[0][0].message
        if msg.content:
            print(f"│ [回复文字] {msg.content}")
        for call in msg.tool_calls:
            print(f"│ [调用工具] {call['name']}({call['args']})")
        u = msg.usage_metadata or {}
        print(f"└─ token：输入 {u.get('input_tokens')}，输出 {u.get('output_tokens')}，合计 {u.get('total_tokens')}")

    def on_tool_end(self, output: ToolMessage, **kwargs) -> None:
        extra = f"  artifact={output.artifact!r}" if output.artifact is not None else ""
        print(f"   ↳ 工具 {output.name} 返回：{output.content}{extra}")


# ---------- 算子 agent ----------
def make_worker(llm: ChatOpenAI, op: str, hooks: list[BaseCallbackHandler]):
    """造一个只会运算 op 的 agent，包成工具后返回；工具名是 ask_<tool_name>。"""
    name, tool_name, desc = WORKERS[op]

    @tool(tool_name, description=desc, response_format="content_and_artifact")
    def run_op(runtime: ToolRuntime[Puzzle]) -> tuple[str, StepResult]:
        step = runtime.context.apply(op)
        return step_text(step), step

    worker = create_agent(
        model=llm,
        tools=[run_op],
        system_prompt=(
            f"你是{name}，只会一种运算：{desc}。收到任何指令后，必须且只能调用一次 {tool_name} 工具。"
        ),
        middleware=[ModelCallLimitMiddleware(run_limit=WORKER_MAX_TURNS, exit_behavior="end")],
    )

    @tool(f"ask_{tool_name}", description=f"指派{name}：{desc}。输入任意文字（如“执行”）即可。",
          response_format="content_and_artifact")
    def ask_worker(runtime: ToolRuntime[Puzzle]) -> tuple[str, StepResult]:
        result = worker.invoke(
            {"messages": [{"role": "user", "content": "执行"}]},
            context=runtime.context,  # 把同一个 puzzle 继续传给子 agent，状态保持共享
            config={"recursion_limit": 10, "callbacks": hooks},
        )
        # 不取子 agent 最后一句话的转述，直接从它真正调用的工具里取结构化 artifact，更可靠
        step = next(m.artifact for m in result["messages"] if isinstance(m, ToolMessage) and m.name == tool_name)
        return step_text(step), step

    return ask_worker


def make_orchestrator(llm: ChatOpenAI, hooks: list[BaseCallbackHandler]):
    worker_tools = [make_worker(llm, op, hooks) for op in OPS]
    return create_agent(
        model=llm,
        tools=worker_tools,
        system_prompt=(
            "你是调度员，管理四位算子员：加一员(+1)、减一员(-1)、乘二员(*2)、除二员(/2)。\n"
            "任务：用最少的运算步数，把初始数变成目标数。你自己不能计算，只能通过工具指派算子员执行，"
            "每次指派执行一步，工具会返回执行后的当前数。\n"
            "注意：只要某次回复不调用工具，就会被视为任务结束，所以每次回复必须同时调用一个工具，"
            "不能单独用一次回复只写文字不调用工具。\n"
            "做法：\n"
            "1. 在第一次调用工具的同一条回复里，先用文字倒推出完整计划（目标为偶数时可由 目标/2 乘 2 "
            "得到，其余情况考虑 ±1 后再倒推），再调用工具执行第一步；\n"
            "2. 每次只指派一位算子员；如果某步失败（如奇数不能除以 2），根据返回的当前数重新规划；\n"
            "3. 当前数等于目标数时立刻停止。"
        ),
        context_schema=Puzzle,
        response_format=Solution,  # 最终答复强制走结构化输出，main() 里直接拿 Pydantic 对象，不用解析文字
        middleware=[
            # 到达轮次上限就正常结束（不抛异常），对应 openai-agents 版的 max_turns
            ModelCallLimitMiddleware(run_limit=MAX_TURNS, exit_behavior="end"),
            # 工具调用历史超过阈值就压缩成摘要，避免长流程把上下文撑爆
            SummarizationMiddleware(model=llm, trigger=("tokens", SUMMARY_TRIGGER_TOKENS), keep=("messages", 6)),
        ],
    )


# ---------- 校验用：BFS 求真正的最短步数 ----------
def bfs_shortest(start: int, target: int, limit: int) -> list[str] | None:
    prev: dict[int, tuple[int, str] | None] = {start: None}
    queue = deque([start])
    while queue:
        x = queue.popleft()
        if x == target:
            path: list[str] = []
            while prev[x] is not None:
                x, op = prev[x]
                path.append(op)
            return path[::-1]
        for op, fn in OPS.items():
            y = fn(x)
            if y is not None and 0 <= y <= limit and y not in prev:
                prev[y] = (x, op)
                queue.append(y)
    return None


# ---------- 入口 ----------
def main() -> None:
    parser = argparse.ArgumentParser(description="多 agent 协作求最短操作序列（LangChain 版）")
    parser.add_argument("start", nargs="?", type=int, default=DEFAULT_START, help="初始数")
    parser.add_argument("target", nargs="?", type=int, default=DEFAULT_TARGET, help="目标数")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印每次 LLM 调用的细节")
    args = parser.parse_args()
    start, target = args.start, args.target
    if start < 0 or target < 0:
        raise SystemExit("初始数和目标数都必须是非负整数")
    if not KEY_FILE.exists():
        raise SystemExit(f"找不到密钥文件：{KEY_FILE}")

    api_key = KEY_FILE.read_text(encoding="utf-8").strip()
    llm = ChatOpenAI(
        model=MODEL, api_key=api_key, base_url="https://api.deepseek.com",
        extra_body={"thinking": {"type": "disabled"}},  # 思考模式和下面的强制 tool_choice 不兼容
        # parallel_tool_calls 不是 ChatOpenAI 的内置参数，走 model_kwargs 原样传给请求体；
        # 关掉它是因为所有运算共享同一个“当前数”，并行调用会互相踩
        model_kwargs={"parallel_tool_calls": False},
    )
    hooks = [TraceCallback()] if args.verbose else []

    puzzle = Puzzle(start, target)
    print(f"初始数 {start}，目标数 {target}，调度员最多 {MAX_TURNS} 轮\n")
    result = make_orchestrator(llm, hooks).invoke(
        {"messages": [{"role": "user", "content": f"初始数是 {start}，目标数是 {target}，请开始。"}]},
        context=puzzle,
        config={"recursion_limit": 4 * MAX_TURNS, "callbacks": hooks},  # 宽松的硬上限，真正限流靠 middleware
    )
    solution: Solution | None = result.get("structured_response")
    if solution is None:
        print(f"\n调度员> （超过 {MAX_TURNS} 轮仍未停止，未产出结构化结论）")
    else:
        print(f"\n调度员> 序列 {solution.sequence}，共 {len(solution.sequence)} 步，到达目标：{solution.reached}")
        # 输出校验：不假定模型的自我汇报可信，和 Puzzle 的权威记录比对
        if solution.reached != (puzzle.current == target) or len(solution.sequence) != len(puzzle.ops):
            print(f"⚠ 校验不一致：真实记录是 {len(puzzle.ops)} 步 {puzzle.ops}，当前数 {puzzle.current}")

    # 用 BFS 校验 agent 团队的结果（权威数据来自 Puzzle，不是模型的结构化自述）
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
