"""LangGraph 最简 demo：写作 → 审稿 → （不通过则带着意见回去重写）的循环。

涉及 LangGraph 的四个核心概念：
- State：节点之间共享的状态（TypedDict），每个节点返回要更新的字段
- Node：普通函数，输入 State，返回对 State 的局部更新
- Edge：固定边（add_edge）决定下一步去哪
- Conditional Edge：条件边（add_conditional_edges），由函数根据 State 决定下一步，从而形成循环

流程：
    START → write → review ─┬─ 通过 / 达到最大轮数 → END
                            └─ 不通过 → write（带着审稿意见）

用法：
    python -X utf8 langgraph_demo.py [主题]
"""
import argparse
from pathlib import Path
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

KEY_FILE = Path(__file__).parent.parent / "deepseek_api_key.txt"  # 密钥在上一级目录(agents/)
MODEL = "deepseek-flash"
MAX_ROUNDS = 3  # 最多写几稿，防止审稿一直不通过导致死循环
DEFAULT_TOPIC = "程序员的周末"


# ---------- 1. 定义状态 ----------
class State(TypedDict):
    topic: str  # 写作主题
    draft: str  # 当前稿件
    feedback: str  # 最近一次审稿意见（首稿时为空）
    passed: bool  # 审稿是否通过
    round: int  # 已写了几稿


def build_graph(llm: ChatOpenAI):
    # ---------- 2. 定义节点 ----------
    def write(state: State) -> dict:
        """写作节点：首次按主题写；之后根据审稿意见修改上一稿。"""
        if state["feedback"]:
            prompt = (
                f"主题：{state['topic']}\n上一稿：\n{state['draft']}\n\n"
                f"审稿意见：{state['feedback']}\n请据此修改，只输出修改后的正文。"
            )
        else:
            prompt = f"请以“{state['topic']}”为主题写一段 50 字以内的幽默短文，只输出正文。"
        draft = llm.invoke(prompt).content
        rnd = state["round"] + 1
        print(f"\n[写作 · 第 {rnd} 稿]\n{draft}")
        return {"draft": draft, "round": rnd}

    def review(state: State) -> dict:
        """审稿节点：要求第一行只写“通过”或“不通过”，其余是理由。"""
        prompt = (
            "你是严格的编辑。审阅下面这段文字是否幽默、且不超过 50 字。\n"
            "第一行只回答“通过”或“不通过”，第二行起用一句话说明理由或修改建议。\n\n"
            f"{state['draft']}"
        )
        reply = llm.invoke(prompt).content.strip()
        verdict, _, reason = reply.partition("\n")
        passed = verdict.strip().startswith("通过")
        print(f"[审稿] {'通过' if passed else '不通过'}：{reason.strip()}")
        return {"passed": passed, "feedback": reason.strip()}

    # ---------- 3. 条件边：决定审稿后去哪 ----------
    # Literal["write", END]
    def route_after_review(state: State) -> str:
        if state["passed"] or state["round"] >= MAX_ROUNDS:
            return END
        return "write"

    # ---------- 4. 组装并编译 ----------
    graph = StateGraph(State)
    graph.add_node("write", write)
    graph.add_node("review", review)
    graph.add_edge(START, "write")
    graph.add_edge("write", "review")
    graph.add_conditional_edges("review", route_after_review, {"write": "write", END: END})
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph 写作-审稿循环 demo")
    parser.add_argument("topic", nargs="?", default=DEFAULT_TOPIC, help="写作主题")
    parser.add_argument("--png", action="store_true", help="把流程图保存为 graph.png（会调用 mermaid.ink 在线渲染）")
    args = parser.parse_args()
    if not KEY_FILE.exists():
        raise SystemExit(f"找不到密钥文件：{KEY_FILE}")

    api_key = KEY_FILE.read_text(encoding="utf-8").strip()
    llm = ChatOpenAI(
        model=MODEL, api_key=api_key, base_url="https://api.deepseek.com",
        extra_body={"thinking": {"type": "disabled"}},
    )
    app = build_graph(llm)

    final = app.invoke(
        {"topic": args.topic, "draft": "", "feedback": "", "passed": False, "round": 0},
        config={"recursion_limit": 4 * MAX_ROUNDS},
        # 还可配thread_id
    )

    print("\n===== 结果 =====")
    print(f"共写 {final['round']} 稿，审稿{'通过' if final['passed'] else '未通过（已达最大轮数）'}")
    print(final["draft"])

    # 流程图：脚本里没有 Jupyter 的 display，所以打印 Mermaid 文本（本地生成，不联网），
    # 可粘贴到 https://mermaid.live 或支持 Mermaid 的 Markdown 预览里查看
    graph = app.get_graph()
    print("\n===== 流程图（Mermaid）=====")
    print(graph.draw_mermaid())
    if args.png:
        # draw_mermaid_png 默认把图结构发给 mermaid.ink 渲染，只含节点/边名称，不含代码和密钥
        png_path = Path(__file__).parent / "graph.png"
        png_path.write_bytes(graph.draw_mermaid_png())
        print(f"流程图已保存：{png_path}")


if __name__ == "__main__":
    main()
