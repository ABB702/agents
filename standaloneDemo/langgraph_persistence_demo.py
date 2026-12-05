"""LangGraph 持久化 demo：MemorySaver（线程级短期记忆）+ InMemoryStore（用户级长期记忆）。

两种记忆的区别：
- MemorySaver（checkpointer）：按 thread_id 保存"这一次对话"的完整状态，同一 thread_id 再次 invoke 会接着上次的状态跑。
- InMemoryStore（store）：按 namespace（这里是 ("users", user_id)）保存跨对话的数据，换一个 thread_id 也能读到。

场景：用户在对话里说"我叫 xxx"，之后问"我叫什么"，由图去验证。
    1. 同一 user + 同一 thread：能答出（线程记忆和用户记忆都有）
    2. 同一 user + 新 thread：线程记忆是空的，但用户记忆还在，仍能答出
    3. 新 user + 新 thread：两边都没有，答"不知道"
    4. 新 user + 沿用别人的 thread_id：线程记忆会"串"进来，
       说明 thread_id 本身不做权限隔离，实际使用时要把 thread_id 与 user_id 绑定

本 demo 用正则识别名字，不调用大模型，无需密钥，离线可运行。
InMemory* 都只存在进程内存里，进程退出即丢失；生产环境换成 SqliteSaver / PostgresSaver / PostgresStore 即可，图的代码不用改。

用法：
    python -X utf8 langgraph_persistence_demo.py
"""
import re
from dataclasses import dataclass

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

NAME_PATTERN = re.compile(r"我(?:叫|是|的名字是)\s*([^\s，。,.!！?？]+)")
ASK_PATTERN = re.compile(r"我(?:叫什么|是谁|的名字)")


# ---------- 1. 状态与运行时上下文 ----------
class State(MessagesState):
    # 本线程内记住的名字：由 checkpointer 按 thread_id 持久化
    thread_name: str


@dataclass
class Context:
    # 不属于对话状态，每次 invoke 时传入；用来决定读写 store 的哪个 namespace
    user_id: str


# ---------- 2. 节点 ----------
def chat(state: State, runtime: Runtime[Context]) -> dict:
    """识别用户这句话：自报姓名则写入两种记忆；询问姓名则从两种记忆里查。"""
    text = state["messages"][-1].content
    namespace = ("users", runtime.context.user_id)  # store 的命名空间：每个用户一份
    update: dict = {}

    # 先判断提问："我叫什么"也会匹配"我叫 xxx"，顺序不能反
    if ASK_PATTERN.search(text):
        thread_name = state.get("thread_name")
        item = runtime.store.get(namespace, "name")
        user_name = item.value["value"] if item else None
        if thread_name or user_name:
            reply = (
                f"你叫 {thread_name or user_name}。"
                f"（本线程记忆：{thread_name or '无'}；用户长期记忆：{user_name or '无'}）"
            )
        else:
            reply = "我还不知道你的名字，请先告诉我。（本线程记忆：无；用户长期记忆：无）"
    elif m := NAME_PATTERN.search(text):
        name = m.group(1)
        runtime.store.put(namespace, "name", {"value": name})  # 用户级长期记忆
        update["thread_name"] = name  # 线程级短期记忆（写进 State，由 MemorySaver 存档）
        reply = f"好的，我记住了，你叫 {name}。"
    else:
        reply = "我只听得懂“我叫 xxx”和“我叫什么”。"

    update["messages"] = [AIMessage(reply)]
    return update


# ---------- 3. 组装并编译：同时挂上 checkpointer 和 store ----------
def build_graph():
    graph = StateGraph(State, context_schema=Context)
    graph.add_node("chat", chat)
    graph.add_edge(START, "chat")
    return graph.compile(checkpointer=MemorySaver(), store=InMemoryStore())


def say(app, user_id: str, thread_id: str, text: str) -> None:
    """以某个用户、在某个线程里说一句话并打印回复。"""
    result = app.invoke(
        {"messages": [("user", text)]},
        config={"configurable": {"thread_id": thread_id}},  # 线程：决定读写哪份 checkpoint
        context=Context(user_id=user_id),  # 用户：决定读写 store 的哪个 namespace
    )
    print(f"[user={user_id} thread={thread_id}] {text}\n    -> {result['messages'][-1].content}")


def main() -> None:
    app = build_graph()

    print("== 场景 1：alice 在 t1 自报姓名，再在 t1 询问 ==")
    say(app, "alice", "t1", "我叫小明")
    say(app, "alice", "t1", "我叫什么")

    print("\n== 场景 2：alice 换新线程 t2 询问（线程记忆空，用户记忆在）==")
    say(app, "alice", "t2", "我叫什么")

    print("\n== 场景 3：bob 在新线程 t3 询问（两边都没有）==")
    say(app, "bob", "t3", "我叫什么")

    print("\n== 场景 4：bob 沿用 alice 的 t1 询问（线程记忆串了，用户记忆仍是空）==")
    say(app, "bob", "t1", "我叫什么")

    # 直接查看持久化的内容
    print("\n== 查看持久化内容 ==")
    snapshot = app.get_state({"configurable": {"thread_id": "t1"}})
    print(f"t1 的 checkpoint：thread_name={snapshot.values['thread_name']}，消息数={len(snapshot.values['messages'])}")
    for user_id in ("alice", "bob"):
        item = app.store.get(("users", user_id), "name")
        print(f"store ('users', '{user_id}')：{item.value if item else None}")


if __name__ == "__main__":
    main()
