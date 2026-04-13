"""LangGraph 状态定义"""

from typing import Any, TypedDict


class Section(TypedDict):
    """单个章节定义"""

    section_id: int
    title: str
    core_argument: str
    source_materials: str
    target_words: int
    writing_style: str


class OverallState(TypedDict):
    """全局状态 - 贯穿整个工作流"""

    # 输入
    topic: str

    # Research Agent 输出
    research_data: str
    search_results: list[dict[str, Any]]

    # Outline Agent 输出
    outline: list[Section]

    # Writer Agent 输出（串行逐章节撰写）
    completed_sections: list[str]

    # Review Agent 输出
    review_feedback: str
    review_approved: bool
    revision_needed: list[int]  # 需要重写的章节ID

    # Integration Agent 输出
    final_report: str

    # 流程控制
    iteration_count: int
