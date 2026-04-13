# CLAUDE.md — DeepResearch 项目上下文

## 项目概述

深度报告拆解多 Agent 系统。输入研究主题，通过 5 个协作 Agent（Research → Outline → Writer×N → Review → Integration）自动生成 3000-5000 字的完整深度报告。

## 技术栈

- **语言**: Python 3.12+
- **包管理**: uv
- **LLM**: 智谱 GLM-5（OpenAI 兼容接口，base_url: `open.bigmodel.cn/api/paas/v4/`）
- **搜索**: 智谱 Web Search Pro API（`web_search_pro` 工具）
- **框架**: LangChain + LangGraph
- **CLI**: typer + rich

## 项目结构

```
src/deepresearch/
├── llm.py          # GLM-5 封装（ChatOpenAI 兼容接口）
├── search.py       # 智谱搜索工具（@tool + search_raw）
├── state.py        # LangGraph 状态：OverallState, Section
├── prompts.py      # 5 个 Agent 的系统提示词
├── graph.py        # LangGraph 工作流编排（StateGraph 串行 + 重试）
└── cli.py          # CLI 入口（typer generate/agents 子命令）
```

## 关键约定

### 运行命令

```bash
uv run deepresearch generate "主题"              # 生成报告
uv run deepresearch generate "主题" -o report.md # 保存到文件
uv run deepresearch agents                       # 查看 Agent 架构
```

### 环境变量

- `ZHIPU_API_KEY`: 智谱 API Key（必需，从 open.bigmodel.cn 获取）

### 代码规范

- 注释语言与现有代码保持一致（中文）
- 类型注解：使用 `TypedDict` 定义状态，不要使用 `from __future__ import annotations`（与 LangGraph 运行时类型解析冲突）
- Writer Agent 串行逐章节撰写（避免智谱 API 速率限制 429），每次调用间隔 `API_CALL_INTERVAL`（3秒）
- LLM 调用使用 `_invoke_with_retry()` 包装，遇到 429 自动指数退避重试（`MAX_RETRIES=3`）
- 章节数据编码格式：`"章节ID|||章节标题|||正文内容"`

### Agent 工作流

1. **Research Agent**: 3 组搜索维度，每组 8 条结果，LLM 分析整理
2. **Outline Agent**: 输出严格 JSON 数组，每个元素为 `Section` 结构
3. **Writer Agent**: 串行逐章节撰写，每次调用间隔 3 秒避免速率限制
4. **Review Agent**: 审校循环最多 2 轮（`MAX_REVISION_ITERATIONS`）
5. **Integration Agent**: 整合摘要 + 章节 + 结论 + 参考文献

### 常见陷阱

- `state.py` 中**不能**使用 `from __future__ import annotations`，否则类型注解在运行时无法被 LangGraph 解析
- `llm.py` 中必须显式传入 `api_key=os.environ.get("ZHIPU_API_KEY")`，`ChatOpenAI` 默认只认 `OPENAI_API_KEY` 环境变量
- 搜索 API 端点是 `/api/paas/v4/tools`（使用 `web_search_pro` 工具），不是独立的 `/web_search`
- 智谱 API 有速率限制（429），Writer 串行调用 + `_invoke_with_retry` 指数退避处理
