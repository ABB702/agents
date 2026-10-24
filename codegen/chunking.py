"""Markdown 清洗与切分(纯函数,无 I/O)。

- `clean_page`:剥离头部引用块、提取页面标题、按需移除非 Python 围栏代码块。
- `split_markdown`:按 `##` / `###` 标题切段,段内按空行累积到 `max_chars`,
  保证每个 Chunk 内围栏标记成对出现。

围栏判定遵循 CommonMark 的核心规则:以 3 个及以上反引号(或波浪线)开头的行开启围栏,
关闭行只含同种标记且数量不少于开启行;允许缩进(文档里常见于 Steps / Tabs 组件内)。
"""

from __future__ import annotations

import re

from codegen.config import CHUNK_MAX_CHARS, NON_PYTHON_FENCES

# 围栏开启行:缩进 + 3 个以上 ` 或 ~ + 信息串
_FENCE_OPEN_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<marker>`{3,}|~{3,})(?P<info>.*)$")
# `##` / `###` 标题(缩进不超过 3 个空格);`####` 及更深层级不作为切段依据
_HEADING_RE = re.compile(r"^ {0,3}(?P<level>#{2,3})[ \t]+(?P<text>.+?)[ \t]*$")
# 页面标题 `# xxx`
_TITLE_RE = re.compile(r"^ {0,3}#[ \t]+(?P<text>.+?)[ \t]*$")
# 标题行尾部可选的闭合 `#`,如 `## A ##`
_TRAILING_HASH_RE = re.compile(r"[ \t]+#+$")


# ---------------------------------------------------------------------------
# 围栏辅助函数
# ---------------------------------------------------------------------------
def _open_fence(line: str) -> tuple[str, int, str] | None:
    """若 `line` 是围栏开启行,返回 (标记字符, 标记数量, 信息串),否则返回 None。"""
    m = _FENCE_OPEN_RE.match(line)
    if m is None:
        return None
    marker = m.group("marker")
    info = m.group("info")
    # 反引号围栏的信息串不能含反引号,否则是行内代码(如 ```foo```)
    if marker[0] == "`" and "`" in info:
        return None
    return marker[0], len(marker), info.strip()


def _is_fence_close(line: str, char: str, count: int) -> bool:
    """`line` 是否是关闭标记为 `char * count` 的围栏的关闭行。"""
    s = line.strip()
    return len(s) >= count and set(s) == {char}


def fence_language(info: str) -> str:
    """围栏信息串的语言:只取第一个词并转小写。

    例如 `bash pip theme={...}` 的语言是 `bash`;信息串为空时返回空串。
    """
    words = info.split()
    return words[0].lower() if words else ""


def _clean_heading_text(text: str) -> str:
    return _TRAILING_HASH_RE.sub("", text).strip()


# ---------------------------------------------------------------------------
# 页面清洗
# ---------------------------------------------------------------------------
def clean_page(markdown: str, *, neutral: bool) -> tuple[str, str]:
    """返回 (标题, 正文)。

    - 剥离文件头部连续的 `> ` 引用块(指回 llms.txt 的提示);
    - 标题取围栏之外的第一个 `# ` 行,并从正文中移除该行;缺失时标题为空串,由调用方补;
    - `neutral=True` 时移除语言属于 `NON_PYTHON_FENCES` 的围栏代码块。
    """
    lines = markdown.splitlines()

    # 1. 剥离头部引用块:先跳过空行,再吃掉连续的 `>` 行,最后再跳过空行
    i = 0
    while i < len(lines) and not lines[i].strip():
        i += 1
    while i < len(lines) and lines[i].lstrip().startswith(">"):
        i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    lines = lines[i:]

    # 2. 单次扫描:跟踪围栏状态,提取标题,按需丢弃非 Python 围栏
    title = ""
    kept: list[str] = []
    fence: tuple[str, int] | None = None  # 当前所在围栏的 (标记字符, 数量)
    dropping = False  # 当前围栏是否整体丢弃
    for line in lines:
        if fence is not None:
            if _is_fence_close(line, *fence):
                fence = None
                if dropping:
                    dropping = False
                    continue
            if dropping:
                continue
            kept.append(line)
            continue

        opened = _open_fence(line)
        if opened is not None:
            char, count, info = opened
            fence = (char, count)
            if neutral and fence_language(info) in NON_PYTHON_FENCES:
                dropping = True
                continue
            kept.append(line)
            continue

        if not title:
            m = _TITLE_RE.match(line)
            if m is not None:
                title = _clean_heading_text(m.group("text"))
                continue
        kept.append(line)

    body = "\n".join(kept).strip("\n")
    return title, body


# ---------------------------------------------------------------------------
# 切分
# ---------------------------------------------------------------------------
def _greedy_groups(lines: list[str], budget: int) -> list[list[str]]:
    """按行贪心分组,每组拼接后(以换行连接)尽量不超过 budget;每组至少含一行。"""
    groups: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for line in lines:
        add = len(line) + (1 if cur else 0)
        if cur and size + add > budget:
            groups.append(cur)
            cur = [line]
            size = len(line)
        else:
            cur.append(line)
            size += add
    if cur:
        groups.append(cur)
    return groups


def _fence_pieces(
    open_line: str, body: list[str], marker: str, max_chars: int
) -> list[str]:
    """把一个围栏块渲染成若干片;超长时按行拆分,每片都补全开闭围栏。"""
    indent = open_line[: len(open_line) - len(open_line.lstrip())]
    close_line = indent + marker
    whole = "\n".join([open_line, *body, close_line])
    if len(whole) <= max_chars:
        return [whole]

    budget = max_chars - len(open_line) - len(close_line) - 2  # 两个换行
    pieces: list[str] = []
    for group in _greedy_groups(body, max(budget, 1)):
        if not any(line.strip() for line in group):
            continue  # 纯空白的片没有意义
        pieces.append("\n".join([open_line, *group, close_line]))
    return pieces


def _paragraph_pieces(lines: list[str], max_chars: int) -> list[str]:
    """渲染一个普通段落;超长时按行拆分(单行超长则保持整行)。"""
    text = "\n".join(lines).rstrip()
    if not text.strip():
        return []
    if len(text) <= max_chars:
        return [text]
    return ["\n".join(g).rstrip() for g in _greedy_groups(lines, max_chars)]


def _pack(blocks: list[str], max_chars: int) -> list[str]:
    """把块(段落、围栏片)按空行连接,累积到 max_chars 为止,不拆开任何块。"""
    out: list[str] = []
    cur: list[str] = []
    size = 0
    for block in blocks:
        add = len(block) + (2 if cur else 0)
        if cur and size + add > max_chars:
            out.append("\n\n".join(cur))
            cur = [block]
            size = len(block)
        else:
            cur.append(block)
            size += add
    if cur:
        out.append("\n\n".join(cur))
    return out


def split_markdown(
    body: str, max_chars: int = CHUNK_MAX_CHARS
) -> list[tuple[str, str]]:
    """把 Markdown 正文切分为 [(heading_path, text), ...]。

    - 按行扫描并跟踪围栏状态,围栏内的 `#` 不当作标题;
    - 以 `##` / `###` 标题开新段,`heading_path` 形如 `A > B`(标题之前的内容路径为空串);
    - 标题行保留在所属段的文本开头;只含标题、没有正文的段,其标题行并入下一段,
      避免产生只有标题的低价值 Chunk;
    - 段内按空行累积到 `max_chars`,不拆围栏块;
    - 超长围栏块按行拆分,每一片都补全开闭围栏(未闭合的围栏也会补上关闭行);
    - 空白内容不产出 Chunk。
    """
    if max_chars <= 0:
        raise ValueError("max_chars 必须是正整数")

    sections: list[tuple[str, list[str]]] = []  # (heading_path, 块列表)

    h2 = ""
    h3 = ""
    path = ""
    blocks: list[str] = []  # 当前段的块(含标题行)
    has_content = False  # 当前段是否含标题行之外的内容
    carry: list[str] = []  # 只有标题的段遗留下来、待并入下一段的标题行
    para: list[str] = []  # 正在累积的普通段落行
    fence: tuple[str, int, str, list[str]] | None = (
        None  # (字符, 数量, 开启行, 围栏内行)
    )

    def flush_para() -> None:
        nonlocal para, has_content
        pieces = _paragraph_pieces(para, max_chars)
        para = []
        if pieces:
            blocks.extend(pieces)
            has_content = True

    def close_section() -> None:
        nonlocal blocks, has_content
        if blocks:
            if has_content:
                sections.append((path, blocks))
            else:
                carry.extend(blocks)
        blocks = []
        has_content = False

    def flush_fence() -> None:
        nonlocal fence, has_content
        if fence is None:
            return
        char, count, open_line, inner = fence
        fence = None
        pieces = _fence_pieces(open_line, inner, char * count, max_chars)
        if pieces:
            blocks.extend(pieces)
            has_content = True

    for line in body.splitlines():
        if fence is not None:
            if _is_fence_close(line, fence[0], fence[1]):
                flush_fence()
            else:
                fence[3].append(line)
            continue

        opened = _open_fence(line)
        if opened is not None:
            flush_para()
            char, count, _info = opened
            fence = (char, count, line.rstrip(), [])
            continue

        m = _HEADING_RE.match(line)
        if m is not None:
            flush_para()
            close_section()
            text = _clean_heading_text(m.group("text"))
            if len(m.group("level")) == 2:
                h2, h3 = text, ""
            else:
                h3 = text
            path = " > ".join(p for p in (h2, h3) if p)
            blocks = [*carry, line.strip()]
            carry = []
            continue

        if line.strip():
            para.append(line)
        else:
            flush_para()

    # 结尾:未闭合的围栏补全关闭行后输出
    flush_fence()
    flush_para()
    close_section()
    if carry:
        sections.append((path, carry))

    result: list[tuple[str, str]] = []
    for section_path, section_blocks in sections:
        for text in _pack(section_blocks, max_chars):
            text = text.lstrip("\n").rstrip()
            if text.strip():
                result.append((section_path, text))
    return result
