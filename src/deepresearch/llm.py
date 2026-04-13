"""智谱AI GLM-5 LLM 封装"""

import os

from langchain_openai import ChatOpenAI

from deepresearch.config import MAX_TOKENS_DEFAULT


def create_llm(
    temperature: float = 0.7,
    streaming: bool = True,
    max_tokens: int = MAX_TOKENS_DEFAULT,
) -> ChatOpenAI:
    """创建智谱GLM-5 LLM实例"""
    api_key = os.environ.get("ZHIPU_API_KEY")
    if not api_key:
        raise ValueError("ZHIPU_API_KEY 环境变量未设置")
    return ChatOpenAI(
        model="glm-5",
        temperature=temperature,
        streaming=streaming,
        base_url="https://open.bigmodel.cn/api/paas/v4/",
        api_key=api_key,
        max_tokens=max_tokens,
    )
