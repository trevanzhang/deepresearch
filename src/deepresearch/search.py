"""智谱AI Web Search 工具"""

import os

import httpx
from langchain_core.tools import tool


def _get_api_key() -> str:
    """从环境变量获取智谱API Key"""
    key = os.environ.get("ZHIPU_API_KEY", "")
    if not key:
        raise ValueError("ZHIPU_API_KEY 环境变量未设置")
    return key


@tool
def zhipu_web_search(query: str, count: int = 10) -> str:
    """使用智谱AI进行网络搜索，获取最新信息。

    Args:
        query: 搜索关键词，建议不超过70个字符
        count: 返回结果数量，1-50之间
    """
    api_key = _get_api_key()
    response = httpx.post(
        "https://open.bigmodel.cn/api/paas/v4/tools",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "request_id": "deepresearch-search",
            "tool": "web_search_pro",
            "stream": False,
            "input": {
                "search_query": query,
                "search_engine": "search_pro_quark",
                "search_intent": True,
                "count": min(count, 50),
                "content_size": "high",
            },
        },
        timeout=30.0,
    )
    response.raise_for_status()
    data = response.json()

    # 解析搜索结果
    results = data.get("search_result", [])
    if not results:
        return "未找到相关搜索结果"

    formatted = []
    for i, r in enumerate(results, 1):
        media = r.get("media", "未知来源")
        title = r.get("title", "")
        content = r.get("content", "")
        link = r.get("link", "")
        formatted.append(f"[{i}] {media} - {title}\n{content}\n链接: {link}")

    return "\n\n".join(formatted)


def search_raw(query: str, count: int = 10) -> list[dict]:
    """原始搜索接口，返回结构化数据供 Research Agent 使用"""
    api_key = _get_api_key()
    response = httpx.post(
        "https://open.bigmodel.cn/api/paas/v4/tools",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "request_id": "deepresearch-raw",
            "tool": "web_search_pro",
            "stream": False,
            "input": {
                "search_query": query,
                "search_engine": "search_pro_quark",
                "search_intent": True,
                "count": min(count, 50),
                "content_size": "high",
            },
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json().get("search_result", [])
