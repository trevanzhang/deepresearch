"""LangGraph 多 Agent 编排 - 深度报告生成工作流

架构:
    用户输入主题
        ↓
    [Research Agent] — 搜索收集资料
        ↓
    [Outline Agent] — 生成报告大纲
        ↓
    [Writer Agent] — 逐章节撰写（串行，避免速率限制）
        ↓
    [Review Agent] — 审校优化
        ↓ (条件判断)
    通过 → [Integration Agent] → END
    未通过 → 回到 Writer 重写 → Review 再次审校
"""

import json
import time

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from deepresearch.llm import create_llm
from deepresearch.prompts import (
    INTEGRATION_SYSTEM,
    OUTLINE_SYSTEM,
    RESEARCH_SYSTEM,
    REVIEW_SYSTEM,
    WRITER_SYSTEM,
)
from deepresearch.search import search_raw
from deepresearch.state import OverallState, Section

load_dotenv()

MAX_REVISION_ITERATIONS = 2
# API 调用间隔（秒），避免触发智谱速率限制
API_CALL_INTERVAL = 3
# 单次 LLM 调用最大重试次数
MAX_RETRIES = 3
# 重试等待基础时间（秒）
RETRY_BASE_DELAY = 10


def _make_llm(temperature: float = 0.7):
    return create_llm(temperature=temperature, streaming=False)


def _invoke_with_retry(llm, messages, max_retries: int = MAX_RETRIES) -> object:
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


# ──────────────────────────────────────────────
# Agent 1: Research Agent — 资料搜集
# ──────────────────────────────────────────────
def research_agent(state: OverallState) -> dict:
    """搜索并整理主题相关资料"""
    topic = state["topic"]
    llm = _make_llm(temperature=0.3)

    # 分多维度搜索
    search_queries = [
        f"{topic} 最新发展 趋势",
        f"{topic} 核心概念 分析",
        f"{topic} 行业现状 数据",
    ]

    all_results: list[dict] = []
    for q in search_queries:
        try:
            results = search_raw(q, count=8)
            all_results.extend(results)
            time.sleep(API_CALL_INTERVAL)
        except Exception as e:
            all_results.append({"title": f"搜索失败: {q}", "content": str(e), "link": ""})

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
    """生成报告大纲"""
    topic = state["topic"]
    research_data = state["research_data"]
    llm = _make_llm(temperature=0.4)

    time.sleep(API_CALL_INTERVAL)

    response = _invoke_with_retry(llm, [
        SystemMessage(content=OUTLINE_SYSTEM),
        HumanMessage(content=(
            f"主题: {topic}\n\n"
            f"以下是研究资料:\n{research_data}\n\n"
            f"请生成详细的报告大纲，严格以JSON数组格式输出，"
            f"不要包含任何其他文字说明。"
        )),
    ])

    # 解析 JSON 大纲
    content = response.content
    # 提取 JSON 部分（兼容 markdown 代码块包裹）
    json_str = content
    if "```json" in content:
        json_str = content.split("```json")[1].split("```")[0]
    elif "```" in content:
        json_str = content.split("```")[1].split("```")[0]

    outline: list[Section] = json.loads(json_str.strip())

    return {"outline": outline}


# ──────────────────────────────────────────────
# Agent 3: Writer Agent — 逐章节撰写（串行执行，避免速率限制）
# ──────────────────────────────────────────────
def writer_agent(state: OverallState) -> dict:
    """逐章节撰写（串行），每个章节间隔调用避免速率限制"""
    outline = state["outline"]
    research_data = state["research_data"]
    topic = state["topic"]
    llm = _make_llm(temperature=0.7)

    completed: list[str] = []
    for section in outline:
        time.sleep(API_CALL_INTERVAL)
        print(f"  [Writer] 正在撰写章节: {section['title']}...")

        response = _invoke_with_retry(llm, [
            SystemMessage(content=WRITER_SYSTEM),
            HumanMessage(content=(
                f"报告主题: {topic}\n"
                f"章节: {section['title']}\n"
                f"核心论点: {section['core_argument']}\n"
                f"素材指引: {section['source_materials']}\n"
                f"写作风格: {section['writing_style']}\n"
                f"目标字数: {section['target_words']}字\n\n"
                f"以下是研究资料供参考:\n{research_data}\n\n"
                f"请撰写本章节正文。"
            )),
        ])

        # 格式: "章节ID|||章节标题|||正文内容"
        result = f"{section['section_id']}|||{section['title']}|||{response.content}"
        completed.append(result)

    return {"completed_sections": completed}


# ──────────────────────────────────────────────
# Agent 4: Review Agent — 审校
# ──────────────────────────────────────────────
def review_agent(state: OverallState) -> dict:
    """审校所有章节"""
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
            f"请进行审校，如需修改请明确指出章节编号和修改要求。"
        )),
    ])

    feedback = response.content
    approved = "APPROVED" in feedback.upper()

    # 尝试解析需要重写的章节
    revision_needed: list[int] = []
    if not approved:
        for s in outline:
            if str(s["section_id"]) in feedback:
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
    llm = _make_llm(temperature=0.5)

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
    """审校后判断：通过则整合，否则重写"""
    if state.get("review_approved", False):
        return "integrate"
    if state.get("iteration_count", 0) >= MAX_REVISION_ITERATIONS:
        return "integrate"  # 超过最大迭代次数，直接整合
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
    builder.add_conditional_edges(
        "review",
        should_continue_review,
        {
            "integrate": "integrate",
            "revise": "outline",  # 回到大纲重新规划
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
