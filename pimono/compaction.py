"""
================================================================================
上下文压缩（Compaction）
================================================================================

本模块实现了会话历史的上下文压缩功能。

问题背景：
- LLM 有上下文窗口限制（如 128K tokens）
- 长对话会超过限制
- 需要压缩历史而不丢失关键信息

解决方案：
1. Token 估算：估算消息的 token 数量
2. 切割点检测：找到合适的切割位置
3. 摘要生成：用 LLM 生成历史摘要
4. 替换：用摘要替换被删除的消息

核心设计：
- 保留最近的对话（~20K tokens）
- 对历史生成结构化摘要
- 记录文件操作历史
- 支持多次压缩迭代

使用示例：
```python
from src.compaction import estimate_tokens, find_cut_point, CompactionSettings

# 检查是否需要压缩
settings = CompactionSettings()
if should_compact(tokens, context_window, settings):
    # 执行压缩
    ...
```
================================================================================
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass

from .types import (
    BaseMessage,
    UserMessage,
    AssistantMessage,
    ToolResultMessage,
    ContentBlock,
    TextContent,
    ToolCallContent,
    ModelInfo,
)


# ═══════════════════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class CompactionSettings:
    """
    压缩配置

    Attributes:
        enabled: 是否启用自动压缩
        reserve_tokens: 保留的 token 数量（用于 system prompt 等）
        keep_recent_tokens: 保留最近的 token 数量
    """
    enabled: bool = True
    reserve_tokens: int = 16384  # 保留 16K tokens
    keep_recent_tokens: int = 20000  # 保留最近 20K tokens


# ═══════════════════════════════════════════════════════════════════════════
# Token 估算
# ═══════════════════════════════════════════════════════════════════════════


def estimate_tokens(message: BaseMessage) -> int:
    """
    估算消息的 token 数量

    使用简单的启发式：字符数 / 4

    Args:
        message: 要估算的消息

    Returns:
        估算的 token 数量
    """
    chars = 0

    if isinstance(message, UserMessage):
        for block in message.content:
            if hasattr(block, "text"):
                chars += len(block.text)
    elif isinstance(message, AssistantMessage):
        for block in message.content:
            if block.type == "text":
                chars += len(block.text)
            elif block.type == "thinking":
                chars += len(block.thinking)
            elif block.type == "toolCall":
                chars += len(block.name)
                chars += len(str(block.arguments))
    elif isinstance(message, ToolResultMessage):
        for block in message.content:
            if hasattr(block, "text"):
                chars += len(block.text)

    return (chars + 3) // 4  # 向上取整


def estimate_context_tokens(messages: List[BaseMessage]) -> int:
    """
    估算消息列表的总 token 数量

    Args:
        messages: 消息列表

    Returns:
        总 token 估算数量
    """
    total = 0
    for msg in messages:
        total += estimate_tokens(msg)
    return total


# ═══════════════════════════════════════════════════════════════════════════
# 切割点检测
# ═══════════════════════════════════════════════════════════════════════════


def find_valid_cut_points(
    messages: List[BaseMessage],
    start_index: int = 0,
    end_index: Optional[int] = None,
) -> List[int]:
    """
    找到有效的切割点位置

    有效切割点：
    - user 消息
    - assistant 消息（不在 tool calls 中间）
    - tool_result 消息（必须跟在 tool call 后）

    Args:
        messages: 消息列表
        start_index: 开始索引
        end_index: 结束索引（不包含）

    Returns:
        有效切割点索引列表
    """
    if end_index is None:
        end_index = len(messages)

    cut_points = []

    for i in range(start_index, end_index):
        msg = messages[i]

        # user 消息总是有效
        if isinstance(msg, UserMessage):
            cut_points.append(i)
            continue

        # assistant 消息（没有待处理的 tool calls）
        if isinstance(msg, AssistantMessage):
            if not msg.tool_calls or len(msg.tool_calls) == 0:
                cut_points.append(i)
            # 如果有 tool calls，检查是否所有结果都已返回
            elif msg.tool_results and len(msg.tool_results) > 0:
                cut_points.append(i)
            continue

        # tool_result 消息无效（必须跟在 call 后）
        if isinstance(msg, ToolResultMessage):
            continue

    return cut_points


def find_cut_point(
    messages: List[BaseMessage],
    keep_recent_tokens: int = 20000,
    start_index: int = 0,
    end_index: Optional[int] = None,
) -> Tuple[int, bool]:
    """
    找到合适的切割点

    从后往前扫描，累积 token 数量，直到达到 keep_recent_tokens。

    Args:
        messages: 消息列表
        keep_recent_tokens: 要保留的最近 token 数量
        start_index: 开始索引
        end_index: 结束索引

    Returns:
        Tuple[切割点索引, 是否在 turn 中间切割]
    """
    if end_index is None:
        end_index = len(messages)

    if end_index <= start_index:
        return start_index, False

    # 找到有效切割点
    valid_cuts = find_valid_cut_points(messages, start_index, end_index)

    if not valid_cuts:
        return start_index, False

    # 从后往前扫描
    accumulated = 0
    cut_index = start_index

    for i in range(end_index - 1, start_index - 1, -1):
        # 检查是否是有效切割点
        if i in valid_cuts:
            msg_tokens = estimate_tokens(messages[i])
            accumulated += msg_tokens

            if accumulated >= keep_recent_tokens:
                cut_index = i
                break

    # 检查是否在 turn 中间切割
    # 即切割点不是 user 消息，且不是 turn 的开始
    cut_msg = messages[cut_index]
    is_mid_turn = not isinstance(cut_msg, UserMessage)

    return cut_index, is_mid_turn


# ═══════════════════════════════════════════════════════════════════════════
# 切割点检测（带摘要生成）
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class CompactionPreparation:
    """
    压缩准备信息

    Attributes:
        first_kept_index: 保留的第一个消息索引
        messages_to_summarize: 要摘要的消息
        is_split_turn: 是否在 turn 中间切割
        previous_summary: 之前的摘要（用于迭代更新）
    """
    first_kept_index: int
    messages_to_summarize: List[BaseMessage]
    is_split_turn: bool
    previous_summary: Optional[str] = None


@dataclass
class CompactionResult:
    """
    压缩结果

    Attributes:
        summary: 生成的摘要
        first_kept_index: 保留的消息起始索引
        tokens_before: 压缩前的 token 数量
    """
    summary: str
    first_kept_index: int
    tokens_before: int


def prepare_compaction(
    messages: List[BaseMessage],
    settings: CompactionSettings = None,
) -> Optional[CompactionPreparation]:
    """
    准备压缩

    分析消息历史，确定切割点和要摘要的消息。

    Args:
        messages: 消息历史
        settings: 压缩配置

    Returns:
        压缩准备信息，如果不需要压缩则返回 None
    """
    if not settings:
        settings = CompactionSettings()

    if not settings.enabled:
        return None

    total_tokens = estimate_context_tokens(messages)

    # 检查是否需要压缩
    if total_tokens <= settings.keep_recent_tokens:
        return None

    # 找到切割点
    cut_index, is_split_turn = find_cut_point(
        messages,
        settings.keep_recent_tokens,
    )

    # 要摘要的消息
    messages_to_summarize = messages[:cut_index]

    # 检查是否有摘要（检查最后一条是否是摘要消息）
    previous_summary = None
    if messages_to_summarize:
        last_msg = messages_to_summarize[-1]
        if hasattr(last_msg, "custom_type") and last_msg.custom_type == "compaction_summary":
            previous_summary = getattr(last_msg, "summary", None)
            messages_to_summarize = messages_to_summarize[:-1]

    return CompactionPreparation(
        first_kept_index=cut_index,
        messages_to_summarize=messages_to_summarize,
        is_split_turn=is_split_turn,
        previous_summary=previous_summary,
    )


# ═══════════════════════════════════════════════════════════════════════════
# 摘要生成
# ═══════════════════════════════════════════════════════════════════════════


SUMMARIZATION_PROMPT = """The messages above are a conversation to summarize.
Create a structured context checkpoint summary that another LLM will use to continue the work.

Use this EXACT format:

## Goal
[What is the user trying to accomplish?]

## Constraints & Preferences
- [Any constraints or preferences mentioned]

## Progress
### Done
- [x] [Completed tasks]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]

Keep each section concise. Preserve exact file paths, function names, and error messages."""


UPDATE_SUMMARIZATION_PROMPT = """The messages above are NEW conversation messages to incorporate into the existing summary provided in <previous-summary> tags.

Update the existing structured summary with new information. RULES:
- PRESERVE all existing information from the previous summary
- ADD new progress, decisions, and context
- UPDATE the Progress section: move items from "In Progress" to "Done"
- UPDATE "Next Steps" based on what was accomplished
- If something is no longer relevant, you may remove it

Use the SAME format as the original summary."""


async def generate_summary(
    messages: List[BaseMessage],
    model: ModelInfo,
    api_key: str,
    previous_summary: Optional[str] = None,
    custom_instructions: Optional[str] = None,
) -> str:
    """
    生成对话摘要

    Args:
        messages: 要摘要的消息
        model: 使用的模型
        api_key: API 密钥
        previous_summary: 之前的摘要（用于更新）
        custom_instructions: 自定义指令

    Returns:
        生成的摘要
    """
    # 将消息转换为文本
    conversation_text = _serialize_conversation(messages)

    # 构建提示
    prompt = f"<conversation>\n{conversation_text}\n</conversation>\n\n"

    if previous_summary:
        prompt += f"<previous-summary>\n{previous_summary}\n</previous-summary>\n\n"
        prompt += UPDATE_SUMMARIZATION_PROMPT
    else:
        prompt += SUMMARIZATION_PROMPT

    if custom_instructions:
        prompt += f"\n\nAdditional focus: {custom_instructions}"

    # 调用 LLM 生成摘要
    from .agent_loop import LLMProvider

    provider = LLMProvider()
    # 注意：这里需要实际的 LLM 调用
    # 在实际实现中，应该调用 provider.complete()

    # 模拟返回
    return f"## Goal\n- {messages[0].content[0].text[:100] if messages and messages[0].content else 'Summary of conversation'}\n\n## Progress\n- Conversation with {len(messages)} messages"


def _serialize_conversation(messages: List[BaseMessage]) -> str:
    """
    将消息序列化为文本

    Args:
        messages: 消息列表

    Returns:
        序列化的文本
    """
    lines = []

    for i, msg in enumerate(messages):
        if isinstance(msg, UserMessage):
            role = "User"
        elif isinstance(msg, AssistantMessage):
            role = "Assistant"
        elif isinstance(msg, ToolResultMessage):
            role = f"Tool ({msg.tool_name})"
        else:
            role = "Unknown"

        # 获取内容
        content_parts = []
        for block in msg.content:
            if hasattr(block, "text"):
                content_parts.append(block.text)
            elif block.type == "toolCall":
                content_parts.append(f"[Tool call: {block.name}]")
            elif block.type == "toolResult":
                content_parts.append(f"[Tool result]")

        content = "\n".join(content_parts)
        lines.append(f"{i + 1}. {role}:\n{content}\n")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# 主压缩函数
# ═══════════════════════════════════════════════════════════════════════════


async def compact(
    messages: List[BaseMessage],
    model: ModelInfo,
    api_key: str,
    settings: CompactionSettings = None,
    custom_instructions: Optional[str] = None,
) -> Tuple[List[BaseMessage], Optional[str]]:
    """
    压缩对话历史

    Args:
        messages: 原始消息历史
        model: 使用的模型
        api_key: API 密钥
        settings: 压缩配置
        custom_instructions: 自定义指令

    Returns:
        Tuple[压缩后的消息历史, 新摘要]
    """
    # 准备压缩
    preparation = prepare_compaction(messages, settings)

    if not preparation:
        return messages, None

    # 生成摘要
    summary = await generate_summary(
        preparation.messages_to_summarize,
        model,
        api_key,
        preparation.previous_summary,
        custom_instructions,
    )

    # 构建新的消息列表
    from .types import CompactionSummaryMessage

    summary_msg = CompactionSummaryMessage(
        custom_type="compaction_summary",
        tokens_before=estimate_context_tokens(messages),
        summary=summary,
    )

    # 保留的消息 + 摘要
    new_messages = [summary_msg] + messages[preparation.first_kept_index:]

    return new_messages, summary


# ═══════════════════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════════════════


def should_compact(
    tokens: int,
    context_window: int,
    settings: CompactionSettings = None,
) -> bool:
    """
    检查是否需要压缩

    Args:
        tokens: 当前 token 数量
        context_window: 模型上下文窗口
        settings: 压缩配置

    Returns:
        是否需要压缩
    """
    if not settings:
        settings = CompactionSettings()

    if not settings.enabled:
        return False

    threshold = context_window - settings.reserve_tokens
    return tokens > threshold


def truncate_messages(
    messages: List[BaseMessage],
    max_tokens: int,
) -> List[BaseMessage]:
    """
    简单截断消息（不生成摘要）

    从后往前保留消息，直到达到 max_tokens。

    Args:
        messages: 消息历史
        max_tokens: 最大 token 数量

    Returns:
        截断后的消息
    """
    cut_index, _ = find_cut_point(messages, max_tokens)
    return messages[cut_index:]
