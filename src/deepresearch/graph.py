"""LangGraph 多 Agent 编排 - 深度报告生成工作流

架构:
    用户输入主题
        ↓
    [Research Agent] — 搜索收集资料（LLM 生成搜索词 + 去重）
        ↓
    [Outline Agent] — 生成报告大纲（JSON 容错解析）
        ↓
    [Writer Agent] — 逐章节撰写（串行，避免速率限制）
        ↓
    [Review Agent] — 审校优化（结构化输出）
        ↓ (条件判断)
    通过 → [Integration Agent] → END
    未通过 → 回到 Writer 重写指定章节 → Review 再次审校
"""

import json
import re
import time

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from deepresearch.config import (
    API_CALL_INTERVAL,
    MAX_RETRIES,
    MAX_REVISION_ITERATIONS,
    MAX_TOKENS_DEFAULT,
    MAX_TOKENS_INTEGRATION,
    MAX_TOKENS_WRITER,
    RETRY_BASE_DELAY,
    SEARCH_DIMENSION_COUNT,
    SEARCH_RESULT_COUNT,
)
from deepresearch.llm import create_llm
from deepresearch.prompts import (
    INTEGRATION_SYSTEM,
    OUTLINE_SYSTEM,
    RESEARCH_SYSTEM,
    REVIEW_SYSTEM,
    SEARCH_QUERY_SYSTEM,
    WRITER_SYSTEM,
)
from deepresearch.search import search_raw
from deepresearch.state import OverallState, Section

load_dotenv()


def _make_llm(temperature: float = 0.7, max_tokens: int = MAX_TOKENS_DEFAULT):
    return create_llm(temperature=temperature, streaming=False, max_tokens=max_tokens)


def _invoke_with_retry(llm, messages, max_retries: int = MAX_RETRIES):
    """带重试的 LLM 调用，处理速率限制"""
    for attempt in range(max_retries):
        try:
            return llm.invoke(messages)
        except Exception as e:
            error_str = str(e)
            is_rate_limit = "429" in error_str or "速率限制" in error_str or "rate" in error_str.lower()
            if is_rate_limit and attempt < max_retries - 1:
                delay = RETRY_BASE_DELAY * (attempt + 1)
                print(f"  [重试] 速率限制，{delay}秒后重试 ({attempt + 1}/{max_retries})...")
                time.sleep(delay)
            else:
                raise


def _extract_json_from_response(content: str) -> str:
    """从 LLM 回复中提取 JSON 字符串（兼容 markdown 代码块包裹）"""
    json_str = content
    if "```json" in content:
        json_str = content.split("```json")[1].split("```")[0]
    elif "```" in content:
        json_str = content.split("```")[1].split("```")[0]
    return json_str.strip()


# ──────────────────────────────────────────────
# Agent 1: Research Agent — 资料搜集
# ──────────────────────────────────────────────
def research_agent(state: OverallState) -> dict:
    """搜索并整理主题相关资料"""
    topic = state["topic"]
    llm = _make_llm(temperature=0.3)

    # 让 LLM 根据主题智能生成搜索查询词
    time.sleep(API_CALL_INTERVAL)
    query_response = _invoke_with_retry(llm, [
        SystemMessage(content=SEARCH_QUERY_SYSTEM),
        HumanMessage(content=(
            f"主题: {topic}\n"
            f"请生成 {SEARCH_DIMENSION_COUNT} 组搜索引擎查询词，"
            f"以 JSON 数组格式输出，例如：[\"查询词1\", \"查询词2\", \"查询词3\"]\n"
            f"不要输出任何其他文字。"
        )),
    ])

    # 解析搜索查询词（容错：解析失败时用默认模板）
    try:
        search_queries = json.loads(_extract_json_from_response(query_response.content))
        if not isinstance(search_queries, list) or len(search_queries) == 0:
            raise ValueError("查询词格式不正确")
    except (json.JSONDecodeError, ValueError):
        search_queries = [
            f"{topic} 最新发展 趋势",
            f"{topic} 核心概念 分析",
            f"{topic} 行业现状 数据",
        ]

    print(f"  [Research] 搜索查询词: {search_queries}")

    all_results: list[dict] = []
    for q in search_queries:
        try:
            results = search_raw(q, count=SEARCH_RESULT_COUNT)
            all_results.extend(results)
            time.sleep(API_CALL_INTERVAL)
        except Exception as e:
            all_results.append({"title": f"搜索失败: {q}", "content": str(e), "link": ""})

    # 按 link 去重
    seen_links: set[str] = set()
    unique_results: list[dict] = []
    for r in all_results:
        link = r.get("link", "")
        if link and link not in seen_links:
            seen_links.add(link)
            unique_results.append(r)
        elif not link:
            unique_results.append(r)  # 无链接的结果保留
    all_results = unique_results

    print(f"  [Research] 去重后剩余 {len(all_results)} 条资料")

    # 格式化搜索结果供 LLM 分析
    formatted_results: list[str] = []
    for i, r in enumerate(all_results, 1):
        formatted_results.append(
            f"[{i}] {r.get('media', '')} - {r.get('title', '')}\n"
            f"{r.get('content', '')}\n"
            f"链接: {r.get('link', '')}"
        )

    research_material = "\n\n".join(formatted_results)

    # LLM 分析整理
    time.sleep(API_CALL_INTERVAL)
    response = _invoke_with_retry(llm, [
        SystemMessage(content=RESEARCH_SYSTEM),
        HumanMessage(content=f"主题: {topic}\n\n请分析以下搜索结果，整理为结构化的研究资料：\n\n{research_material}"),
    ])

    return {
        "research_data": response.content,
        "search_results": all_results,
    }


# ──────────────────────────────────────────────
# Agent 2: Outline Agent — 大纲规划
# ──────────────────────────────────────────────
def outline_agent(state: OverallState) -> dict:
    """生成报告大纲（支持 JSON 解析容错重试）"""
    topic = state["topic"]
    research_data = state["research_data"]
    llm = _make_llm(temperature=0.4)

    # 读取审校反馈（如果有，来自 review 循环）
    review_feedback = state.get("review_feedback", "")

    time.sleep(API_CALL_INTERVAL)

    human_content = (
        f"主题: {topic}\n\n"
        f"以下是研究资料:\n{research_data}\n\n"
        f"请生成详细的报告大纲，严格以JSON数组格式输出，"
        f"不要包含任何其他文字说明。"
    )
    if review_feedback:
        human_content += f"\n\n上一轮审校反馈:\n{review_feedback}\n请根据反馈调整大纲。"

    response = _invoke_with_retry(llm, [
        SystemMessage(content=OUTLINE_SYSTEM),
        HumanMessage(content=human_content),
    ])

    # JSON 解析（带一次容错重试）
    outline = _parse_outline_json(llm, response.content)

    return {"outline": outline}


def _parse_outline_json(llm, content: str) -> list[Section]:
    """解析大纲 JSON，解析失败时自动重试一次"""
    json_str = _extract_json_from_response(content)

    for attempt in range(2):
        try:
            outline: list[Section] = json.loads(json_str)
            # 基本格式校验
            if not isinstance(outline, list) or len(outline) == 0:
                raise ValueError("大纲为空")
            for s in outline:
                if "section_id" not in s or "title" not in s:
                    raise ValueError("章节缺少必要字段")
            return outline
        except (json.JSONDecodeError, ValueError) as e:
            if attempt == 0:
                print(f"  [Outline] JSON 解析失败，正在重试: {e}")
                time.sleep(API_CALL_INTERVAL)
                retry_response = _invoke_with_retry(llm, [
                    SystemMessage(content="你的上一次输出不是合法JSON。请严格输出JSON数组，不要包含任何其他文字、解释或markdown标记。"),
                    HumanMessage(content=f"请修正以下输出:\n{content}"),
                ])
                json_str = _extract_json_from_response(retry_response.content)
                content = retry_response.content
            else:
                raise ValueError(f"无法解析大纲JSON（重试后仍失败）: {content[:300]}")


# ──────────────────────────────────────────────
# Agent 3: Writer Agent — 逐章节撰写（串行执行，避免速率限制）
# ──────────────────────────────────────────────
def writer_agent(state: OverallState) -> dict:
    """逐章节撰写（串行），支持增量重写指定章节"""
    outline = state["outline"]
    research_data = state["research_data"]
    topic = state["topic"]
    review_feedback = state.get("review_feedback", "")
    revision_needed = state.get("revision_needed", [])
    existing_sections = state.get("completed_sections", [])

    llm = _make_llm(temperature=0.7, max_tokens=MAX_TOKENS_WRITER)

    # 构建已有章节映射（用于增量重写）
    existing_map: dict[int, str] = {}
    for entry in existing_sections:
        parts = entry.split("|||", 2)
        if len(parts) == 3:
            existing_map[int(parts[0])] = entry

    completed: list[str] = []
    sections_to_write: list[Section]

    if revision_needed:
        # 增量模式：只重写指定章节
        sections_to_write = [s for s in outline if s["section_id"] in revision_needed]
        # 保留不需要重写的章节
        for s in outline:
            if s["section_id"] not in revision_needed and s["section_id"] in existing_map:
                completed.append(existing_map[s["section_id"]])
        print(f"  [Writer] 增量重写 {len(sections_to_write)} 个章节: {revision_needed}")
    else:
        # 全量模式：重写所有章节
        sections_to_write = outline

    for section in sections_to_write:
        time.sleep(API_CALL_INTERVAL)
        print(f"  [Writer] 正在撰写章节: {section['title']}...")

        human_content = (
            f"报告主题: {topic}\n"
            f"章节: {section['title']}\n"
            f"核心论点: {section['core_argument']}\n"
            f"素材指引: {section['source_materials']}\n"
            f"写作风格: {section['writing_style']}\n"
            f"目标字数: {section['target_words']}字\n\n"
            f"以下是研究资料供参考:\n{research_data}\n\n"
        )
        if revision_needed and review_feedback:
            human_content += f"审校反馈:\n{review_feedback}\n\n请根据反馈重点修改。\n\n"

        human_content += "请撰写本章节正文。"

        response = _invoke_with_retry(llm, [
            SystemMessage(content=WRITER_SYSTEM),
            HumanMessage(content=human_content),
        ])

        # 格式: "章节ID|||章节标题|||正文内容"
        result = f"{section['section_id']}|||{section['title']}|||{response.content}"
        completed.append(result)

    return {"completed_sections": completed}


# ──────────────────────────────────────────────
# Agent 4: Review Agent — 审校
# ──────────────────────────────────────────────
def review_agent(state: OverallState) -> dict:
    """审校所有章节（结构化输出解析）"""
    outline = state["outline"]
    completed = state["completed_sections"]
    llm = _make_llm(temperature=0.3)

    # 按章节ID排序
    section_map: dict[int, str] = {}
    for entry in completed:
        parts = entry.split("|||", 2)
        if len(parts) == 3:
            section_map[int(parts[0])] = f"### {parts[1]}\n\n{parts[2]}"

    full_draft = "\n\n---\n\n".join(
        section_map.get(s["section_id"], "[缺失]")
        for s in outline
    )

    time.sleep(API_CALL_INTERVAL)

    response = _invoke_with_retry(llm, [
        SystemMessage(content=REVIEW_SYSTEM),
        HumanMessage(content=(
            f"报告主题: {state['topic']}\n\n"
            f"以下是各章节草稿:\n\n{full_draft}\n\n"
            f"请进行审校。"
        )),
    ])

    feedback = response.content

    # 结构化解析审校结果
    status_match = re.search(r"STATUS:\s*(APPROVED|REVISION_NEEDED)", feedback, re.IGNORECASE)
    approved = bool(status_match and status_match.group(1).upper() == "APPROVED")

    revision_needed: list[int] = []
    if not approved:
        # 尝试解析 REVISION_SECTIONS: [1, 3, 5] 格式
        sections_match = re.search(r"REVISION_SECTIONS:\s*\[([^\]]*)\]", feedback)
        if sections_match:
            try:
                revision_needed = [int(x.strip()) for x in sections_match.group(1).split(",") if x.strip()]
            except ValueError:
                pass
        # 兜底：如果结构化解析没拿到，尝试从反馈中匹配章节编号
        if not revision_needed:
            for s in outline:
                pattern = rf"\b章节\s*{s['section_id']}\b|\bsection\s*{s['section_id']}\b"
                if re.search(pattern, feedback, re.IGNORECASE):
                    revision_needed.append(s["section_id"])

    return {
        "review_feedback": feedback,
        "review_approved": approved,
        "revision_needed": revision_needed,
        "iteration_count": state.get("iteration_count", 0) + 1,
    }


# ──────────────────────────────────────────────
# Agent 5: Integration Agent — 整合
# ──────────────────────────────────────────────
def integration_agent(state: OverallState) -> dict:
    """整合所有章节为完整报告"""
    outline = state["outline"]
    completed = state["completed_sections"]
    topic = state["topic"]
    llm = _make_llm(temperature=0.5, max_tokens=MAX_TOKENS_INTEGRATION)

    # 按章节ID排序并组装
    section_map: dict[int, tuple[str, str]] = {}
    for entry in completed:
        parts = entry.split("|||", 2)
        if len(parts) == 3:
            section_map[int(parts[0])] = (parts[1], parts[2])

    ordered_sections: list[str] = []
    for s in outline:
        title, content = section_map.get(s["section_id"], (s["title"], "[缺失]"))
        ordered_sections.append(f"## {title}\n\n{content}")

    draft = "\n\n".join(ordered_sections)

    time.sleep(API_CALL_INTERVAL)

    response = _invoke_with_retry(llm, [
        SystemMessage(content=INTEGRATION_SYSTEM),
        HumanMessage(content=(
            f"报告主题: {topic}\n\n"
            f"以下是按顺序排列的各章节:\n\n{draft}\n\n"
            f"请整合为一篇完整的深度报告。"
        )),
    ])

    return {"final_report": response.content}


# ──────────────────────────────────────────────
# 条件路由
# ──────────────────────────────────────────────
def should_continue_review(state: OverallState) -> str:
    """审校后判断：通过则整合，否则回到 writer 重写指定章节"""
    if state.get("review_approved", False):
        return "integrate"
    if state.get("iteration_count", 0) >= MAX_REVISION_ITERATIONS:
        print(f"  [Review] 已达最大迭代次数 ({MAX_REVISION_ITERATIONS})，直接整合")
        return "integrate"
    return "revise"


# ──────────────────────────────────────────────
# 构建工作流图
# ──────────────────────────────────────────────
def build_graph() -> StateGraph:
    """构建并编译 LangGraph 工作流"""
    builder = StateGraph(OverallState)

    # 添加节点
    builder.add_node("research", research_agent)
    builder.add_node("outline", outline_agent)
    builder.add_node("writer", writer_agent)
    builder.add_node("review", review_agent)
    builder.add_node("integrate", integration_agent)

    # 定义边
    builder.add_edge(START, "research")
    builder.add_edge("research", "outline")
    builder.add_edge("outline", "writer")
    builder.add_edge("writer", "review")

    # Review → 条件判断
    # 通过 → integrate
    # 未通过 → 回到 writer 重写指定章节（而非回到 outline）
    builder.add_conditional_edges(
        "review",
        should_continue_review,
        {
            "integrate": "integrate",
            "revise": "writer",
        },
    )

    # Integration → END
    builder.add_edge("integrate", END)

    return builder.compile()


def run_research(topic: str) -> str:
    """运行完整研究报告流程"""
    graph = build_graph()
    result = graph.invoke({
        "topic": topic,
        "completed_sections": [],
        "iteration_count": 0,
    })
    return result["final_report"]


def stream_research(topic: str):
    """流式运行研究报告流程，yield 每个节点的输出"""
    graph = build_graph()
    for event in graph.stream({
        "topic": topic,
        "completed_sections": [],
        "iteration_count": 0,
    }):
        yield event
