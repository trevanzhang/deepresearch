# DeepResearch

深度报告拆解多 Agent 系统 — 基于 LangGraph + 智谱 GLM-5。

输入一个研究主题，自动完成资料搜集、大纲规划、逐章节撰写、审校修改、整合输出，生成一篇 3000-5000 字的完整深度报告。

## 架构

```
用户输入主题
    │
    ▼
┌──────────────────────┐
│  Research Agent      │  智谱 Web Search API，多维度搜索
│  资料搜集            │  3 组查询 × 8 条结果 ≈ 24 条原始资料
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  Outline Agent       │  分析研究资料，生成 JSON 大纲
│  大纲规划            │  4-6 个章节，每章含论点/素材/风格
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Writer Agent        │  逐章节串行撰写（避免 API 速率限制）
│  章节撰写            │  自动重试 + 指数退避
└──────────┬───────────┘
             ▼
┌──────────────────────┐
│  Review Agent        │  审校内容准确性、逻辑、语言质量
│  审校检查            │  通过 → Integration | 未通过 → 回到 Outline
└──────────┬───────────┘  （最多重试 2 轮）
           ▼
┌──────────────────────┐
│  Integration Agent   │  整合摘要、章节、结论、参考文献
│  报告整合            │  输出完整 Markdown 报告
└──────────────────────┘
```

## 快速开始

### 1. 环境准备

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.12+。

```bash
# 安装依赖
uv sync
```

### 2. 配置 API Key

从 [open.bigmodel.cn](https://open.bigmodel.cn) 获取智谱 API Key。

```bash
cp .env.example .env
# 编辑 .env，填入：
# ZHIPU_API_KEY=your_api_key_here
```

### 3. 运行

```bash
# 生成报告（流式进度显示）
uv run deepresearch generate "2025年中国AI大模型行业发展趋势"

# 保存到文件
uv run deepresearch generate "主题" -o report.md

# 关闭流式输出
uv run deepresearch generate "主题" --no-stream

# 查看 Agent 架构
uv run deepresearch agents
```

## 项目结构

```
src/deepresearch/
├── __init__.py     # 包入口
├── llm.py          # 智谱 GLM-5 LLM 封装（ChatOpenAI 兼容接口）
├── search.py       # 智谱 Web Search 工具（LangChain Tool + 原始接口）
├── state.py        # LangGraph 状态定义（OverallState, WriterState）
├── prompts.py      # 5 个 Agent 的系统提示词
├── graph.py        # LangGraph 工作流编排（核心）
└── cli.py          # CLI 入口（typer + rich）
```

## 核心模块说明

| 模块 | 职责 |
|------|------|
| `llm.py` | 通过 `ChatOpenAI` 兼容接口封装智谱 GLM-5，base_url 指向 `open.bigmodel.cn` |
| `search.py` | 封装智谱 `web_search_pro` 工具，提供 LangChain `@tool` 和原始 `search_raw()` 两种接口 |
| `state.py` | 定义 `OverallState`（全局状态，含 `Annotated[list, operator.add]` reducer）和 `WriterState`（Worker 局部状态）|
| `prompts.py` | 5 个 Agent 的系统提示词：Research / Outline / Writer / Review / Integration |
| `graph.py` | `StateGraph` 编排，串行 Writer + 速率限制重试，条件路由实现审校循环 |
| `cli.py` | `typer` CLI，支持 `generate` 和 `agents` 子命令，`rich` 进度显示 |

## 技术栈

- **LLM**: 智谱 GLM-5（通过 OpenAI 兼容接口）
- **搜索**: 智谱 Web Search Pro API
- **框架**: LangChain + LangGraph
- **环境管理**: uv
- **CLI**: typer + rich
- **HTTP**: httpx

## 状态流转

`OverallState` 中的关键字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `topic` | `str` | 用户输入的研究主题 |
| `research_data` | `str` | Research Agent 整理的结构化资料 |
| `outline` | `list[Section]` | Outline Agent 生成的章节大纲 |
| `completed_sections` | `list[str]` | Writer 串行输出，逐章节追加 |
| `review_approved` | `bool` | 审校是否通过 |
| `final_report` | `str` | 最终完整报告 |

## License

MIT
