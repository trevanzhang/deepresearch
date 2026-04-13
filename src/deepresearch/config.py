"""全局配置 - 集中管理所有可调参数"""

# ──────────────────────────────────────────────
# API 调用控制
# ──────────────────────────────────────────────
# API 调用间隔（秒），避免触发智谱速率限制
API_CALL_INTERVAL: float = 3.0
# 单次 LLM 调用最大重试次数
MAX_RETRIES: int = 3
# 重试等待基础时间（秒），实际等待 = BASE * attempt
RETRY_BASE_DELAY: float = 10.0
# 审校循环最大迭代次数
MAX_REVISION_ITERATIONS: int = 2

# ──────────────────────────────────────────────
# LLM 参数
# ──────────────────────────────────────────────
# 各 Agent 的 max_tokens 设置
MAX_TOKENS_WRITER: int = 4096
MAX_TOKENS_INTEGRATION: int = 8192
MAX_TOKENS_DEFAULT: int = 4096

# ──────────────────────────────────────────────
# 搜索参数
# ──────────────────────────────────────────────
# 每次搜索返回结果数
SEARCH_RESULT_COUNT: int = 8
# 搜索维度数量（会先让 LLM 生成这么多个查询词）
SEARCH_DIMENSION_COUNT: int = 3

# ──────────────────────────────────────────────
# 报告参数
# ──────────────────────────────────────────────
# 章节数量范围
SECTION_COUNT_MIN: int = 4
SECTION_COUNT_MAX: int = 6
# 目标总字数范围
TARGET_TOTAL_WORDS_MIN: int = 3000
TARGET_TOTAL_WORDS_MAX: int = 5000
