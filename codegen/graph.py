"""Workflow_Graph:路由函数与图组装。

本文件分为两个分区:
1. 路由函数(本分区):纯函数,只读取 State,不产生副作用,便于单独测试。
2. 图组装(build_graph):由任务 9.1 在文件末尾追加。
"""

from typing import Literal

from langgraph.graph import END, START, StateGraph

from codegen.config import MAX_REWORK
from codegen.models import Context, State
from codegen.nodes import NODES

# ===========================================================================
# 分区一:路由函数
# 三个"不通过"出口(生成无代码、静态检查失败、LLM 审核不通过)共用
# rework_or_finish,保证返工次数口径一致。
# ===========================================================================


def rework_or_finish(state: State) -> Literal["prepare_rework", "format"]:
    """返工判定:已用返工次数未达上限则返工,否则结束并进入格式化。"""
    if state.get("rework_rounds", 0) < MAX_REWORK:
        return "prepare_rework"
    return "format"


def route_after_generate(
    state: State,
) -> Literal["static_check", "prepare_rework", "format"]:
    """生成之后:未返回代码(不通过)走返工判定,否则进入静态检查。"""
    if state.get("verdict") == "不通过":
        return rework_or_finish(state)
    return "static_check"


def route_after_static(
    state: State,
) -> Literal["review", "prepare_rework", "format"]:
    """静态检查之后:语法检查失败(不通过)走返工判定,否则进入 LLM 审核。"""
    if state.get("verdict") == "不通过":
        return rework_or_finish(state)
    return "review"


def route_after_review(state: State) -> Literal["format", "prepare_rework"]:
    """审核之后:通过则格式化,否则走返工判定。"""
    if state.get("verdict") == "通过":
        return "format"
    return rework_or_finish(state)


# ===========================================================================
# 分区二:图组装
# ===========================================================================


def build_graph():
    """组装并编译 Workflow_Graph。

    调用方式:app.invoke({"requirement": ..., "rework_rounds": 0, "warnings": []},
    context=Context(...), config={"recursion_limit": 40})。
    """
    g = StateGraph(State, context_schema=Context)
    for name, fn in NODES.items():
        g.add_node(name, fn)

    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_conditional_edges(
        "generate", route_after_generate, ["static_check", "prepare_rework", "format"]
    )
    g.add_conditional_edges(
        "static_check", route_after_static, ["review", "prepare_rework", "format"]
    )
    g.add_conditional_edges("review", route_after_review, ["format", "prepare_rework"])
    g.add_edge("prepare_rework", "generate")
    g.add_edge("format", "output")
    g.add_edge("output", END)
    return g.compile()
