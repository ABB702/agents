"""图节点、LCEL 链与提示词渲染。

文件分区(后续任务在对应分区末尾追加):
  1. 导入            —— 新增导入统一加在本区
  2. 提示词          —— GENERATOR_PROMPT / REVIEWER_PROMPT
  3. 渲染函数        —— 片段渲染、生成 / 审核输入渲染(返回提示模板所需变量字典)
  4. 代码提取        —— extract_code
  5. LCEL 链         —— (任务 7.4)
  6. 图节点          —— (任务 7.5、9.1)

提示模板的变量值由调用方传入,LangChain 不会对变量值再次解析,
所以检索片段、旧代码、审核意见里的 `{}` 不会出问题;
但模板正文里的字面花括号必须写成 `{{` `}}`。
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 1. 导入
# ---------------------------------------------------------------------------
import ast
import re
from collections.abc import Sequence

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langgraph.runtime import Runtime
from pydantic import ValidationError

from codegen.formatter import format_code
from codegen.models import Chunk, Context, ReviewVerdict, State
from codegen.renderer import render_result
from codegen.static_check import check_syntax

# ---------------------------------------------------------------------------
# 2. 提示词
# ---------------------------------------------------------------------------
# 生成提示词变量:requirement、references、rework_section
# (rework_section 在首轮为空串,返工轮次由 render_generator_inputs 填充)
GENERATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "你是一名资深 Python 工程师,根据用户需求和参考文档编写代码。\n"
                "要求:\n"
                "1. 只输出一个完整可运行的 Python 代码块(用 ```python 围栏包裹),"
                "代码块之外不要输出任何解释或多余文字。\n"
                "2. 使用参考文档中的 API;LangChain / LangGraph 按 1.x 写法,不使用已废弃接口。\n"
                "3. 参考文档部分写着“无参考文档”时,说明没有可用文档:"
                "无参考文档,按你的知识作答并保持 API 保守。\n"
                "4. 如果提供了上一次的代码和审核意见,请针对审核意见修改后输出完整的新代码,"
                "而不是只输出差异。"
            ),
        ),
        (
            "human",
            "## 需求\n{requirement}\n\n## 参考文档\n{references}{rework_section}",
        ),
    ]
)

# 审核提示词变量:requirement、code、references
REVIEWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "你是一名严格的 Python 代码审核员。\n"
                "请对照参考文档检查 API 名称、参数、导入路径是否与文档一致,"
                "并检查代码是否满足需求。\n"
                "参考文档部分写着“无参考文档”时,仅依据你的知识判断,"
                "不要因为缺少文档而判定不通过。\n"
                "审核结论只有“通过”和“不通过”两种;不通过时必须在审核意见中说明具体问题和修改建议。\n"
                "只通过工具调用返回结论,不要输出其他文字。"
            ),
        ),
        (
            "human",
            (
                "## 需求\n{requirement}\n\n## 待审核代码\n```python\n{code}\n```\n\n"
                "## 参考文档\n{references}"
            ),
        ),
    ]
)

# ---------------------------------------------------------------------------
# 3. 渲染函数
# ---------------------------------------------------------------------------
NO_REFERENCES = "无参考文档"


def render_chunks(chunks: Sequence[Chunk]) -> str:
    """把检索片段渲染成提示词中的参考文档文本。

    每个片段格式为 `[序号] 标题 | URL`,换行后接正文,片段之间空一行;序号从 1 开始。
    没有片段时返回“无参考文档”。不额外截断(总长已由 K × CHUNK_MAX_CHARS 限定)。
    """
    if not chunks:
        return NO_REFERENCES
    return "\n\n".join(
        f"[{i}] {c.title} | {c.url}\n{c.text}" for i, c in enumerate(chunks, start=1)
    )


def render_generator_inputs(
    requirement: str,
    chunks: Sequence[Chunk],
    previous_code: str | None = None,
    feedback: str | None = None,
) -> dict[str, str]:
    """渲染生成提示词所需的变量字典(requirement、references、rework_section)。

    - 首轮(previous_code 与 feedback 均为 None):rework_section 为空串。
    - 返工轮次:追加“上一次生成的代码”和“审核意见”两部分;
      previous_code 为 None(上一轮未返回代码)时省略代码部分,只带审核意见。
    """
    sections: list[str] = []
    if previous_code is not None:
        sections.append(f"## 上一次生成的代码\n```python\n{previous_code}\n```")
    if feedback is not None:
        sections.append(f"## 审核意见\n{feedback.strip() or '(未提供审核意见)'}")
    rework_section = "".join(f"\n\n{s}" for s in sections)
    return {
        "requirement": requirement,
        "references": render_chunks(chunks),
        "rework_section": rework_section,
    }


def render_reviewer_inputs(
    requirement: str, code: str, chunks: Sequence[Chunk]
) -> dict[str, str]:
    """渲染审核提示词所需的变量字典(requirement、code、references)。"""
    return {
        "requirement": requirement,
        "code": code,
        "references": render_chunks(chunks),
    }


# ---------------------------------------------------------------------------
# 4. 代码提取
# ---------------------------------------------------------------------------
# 围栏块:开头 ``` 后跟可选信息串(到行尾),正文到下一个 ``` 为止(非贪婪)
_FENCE_RE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
_PYTHON_LANGS = frozenset({"python", "py"})


def extract_code(text: str) -> str | None:
    """从 LLM 响应中提取纯 Python 代码,结果不含围栏标记。

    1. 有围栏块:优先取第一个语言为 python / py 的块,否则取第一个块;
       块内容去首尾空白后为空则视为无代码,返回 None。
    2. 无围栏:仅当整段去空白后非空且能被 `ast.parse` 解析才返回,否则返回 None。
       `ast.parse("")` 会成功,所以空串必须单独排除。
    """
    text = text.replace("\r\n", "\n")
    blocks = _FENCE_RE.findall(text)
    if blocks:
        chosen = next(
            (
                body
                for info, body in blocks
                if (info.split() or [""])[0].lower() in _PYTHON_LANGS
            ),
            blocks[0][1],
        )
        return chosen.strip() or None

    stripped = text.strip()
    if not stripped:
        return None
    try:
        ast.parse(stripped)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return stripped


# ---------------------------------------------------------------------------
# 5. LCEL 链
# ---------------------------------------------------------------------------
def make_generator_chain(llm):
    """生成链:提示词 → 模型 → 文本 → 提取代码。

    输入为 `render_generator_inputs` 返回的变量字典;输出为纯代码字符串,
    响应中没有可用代码时输出 None(由 generate 节点处理)。
    """
    return GENERATOR_PROMPT | llm | StrOutputParser() | RunnableLambda(extract_code)


def make_reviewer_chain(llm):
    """审核链:提示词 → 结构化输出的模型,结果为 `ReviewVerdict`。

    必须显式指定 method="function_calling":DeepSeek 不支持默认的 json_schema。
    模型未按结构返回时,结果可能为 None 或抛出解析异常,由 review 节点兜底。
    """
    structured_llm = llm.with_structured_output(
        ReviewVerdict, method="function_calling"
    )
    return REVIEWER_PROMPT | structured_llm


# ---------------------------------------------------------------------------
# 6. 图节点
# ---------------------------------------------------------------------------
# 节点只返回需要更新的字段;依赖(llm、retriever)统一从 runtime.context 取得。
def retrieve(state: State, runtime: Runtime[Context]) -> dict:
    """以需求原文检索参考文档;无命中时 chunks 为空列表。"""
    chunks = runtime.context.retriever.search(state["requirement"])
    return {"chunks": list(chunks)}


def generate(state: State, runtime: Runtime[Context]) -> dict:
    """调用生成链。

    首轮不带上一次的代码与意见;返工轮次(rework_rounds > 0)带上一次的 code 与 feedback。
    响应中没有代码时判为不通过,且不写入 code,保留上一次的值。
    """
    rounds = state.get("rework_rounds", 0)
    previous_code = state.get("code") if rounds > 0 else None
    feedback = state.get("feedback") if rounds > 0 else None

    inputs = render_generator_inputs(
        state["requirement"], state.get("chunks", []), previous_code, feedback
    )
    code = make_generator_chain(runtime.context.llm).invoke(inputs)
    if code is None:
        return {"verdict": "不通过", "feedback": "未返回代码"}
    return {"code": code, "verdict": None}


def static_check(state: State, runtime: Runtime[Context]) -> dict:
    """语法检查。失败设为不通过并给出意见;通过时 verdict 置 None,交由路由进入 LLM 审核。"""
    result = check_syntax(state["code"])
    if not result.ok:
        return {"verdict": "不通过", "feedback": result.feedback}
    return {"verdict": None}


def review(state: State, runtime: Runtime[Context]) -> dict:
    """调用审核链。

    只兜底“结果无法解析”类问题(None、OutputParserException、ValidationError);
    openai.APIError 等接口错误不捕获,向上传播给 CLI 处理。
    """
    inputs = render_reviewer_inputs(
        state["requirement"], state["code"], state.get("chunks", [])
    )
    try:
        result = make_reviewer_chain(runtime.context.llm).invoke(inputs)
    except (OutputParserException, ValidationError):
        return {"verdict": "不通过", "feedback": "审核结果无法解析"}

    if not isinstance(result, ReviewVerdict):
        return {"verdict": "不通过", "feedback": "审核结果无法解析"}

    feedback = result.feedback
    if result.verdict != "通过" and not feedback.strip():
        feedback = "审核未给出具体意见"
    return {"verdict": result.verdict, "feedback": feedback}


def prepare_rework(state: State, runtime: Runtime[Context]) -> dict:
    """返工计数加一。"""
    return {"rework_rounds": state.get("rework_rounds", 0) + 1}


def format(state: State, runtime: Runtime[Context]) -> dict:  # 节点名即 format
    """格式化最终代码并汇总警告。

    - 从未产出代码:不调用 ruff,final_code 为空串。
    - 否则调用 format_code,格式化警告追加到 warnings;
      最终审核未通过时再追加“审核未通过”警告(feedback 保留在状态中,无需重写)。
    """
    code = state.get("code")
    if not code:
        return {"final_code": ""}

    result = format_code(code)
    warnings = list(state.get("warnings", []))
    if result.warning:
        warnings.append(result.warning)
    if state.get("verdict") != "通过":
        warnings.append(
            "审核未通过:已达到最大返工次数,以下代码仍可能存在问题,请人工检查"
        )
    return {"final_code": result.code, "warnings": warnings}


def output(state: State, runtime: Runtime[Context]) -> dict:
    """终端展示最终结果;指定了输出路径时由 render_result 负责保存。

    OutputError(保存失败)不在节点内捕获,向上传播给 CLI。不修改状态。
    """
    ctx = runtime.context
    render_result(
        ctx.console,
        code=state.get("final_code", ""),
        warnings=state.get("warnings", []),
        approved=(state.get("verdict") == "通过"),
        feedback=state.get("feedback", ""),
        rework_rounds=state.get("rework_rounds", 0),
        output_path=ctx.output_path,
    )
    return {}


# 节点名 → 节点函数,供 graph.build_graph 遍历添加(nodes 不得导入 graph,避免循环导入)
NODES = {
    "retrieve": retrieve,
    "generate": generate,
    "static_check": static_check,
    "review": review,
    "prepare_rework": prepare_rework,
    "format": format,
    "output": output,
}
