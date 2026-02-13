"""
================================================================================
pi-mono-python
================================================================================

一个 Python 实现的 pi-mono Agent 框架。

本框架实现了智能 Agent 的核心功能，包括：
- Agent 循环（LLM 调用、工具执行）
- 事件系统（事件驱动架构）
- 上下文管理（消息历史、压缩）
- 工具系统（内置工具、可扩展）

快速开始：
    from pimono import Agent
    from pimono.tools import ReadTool, WriteTool

    agent = Agent()
    agent.set_system_prompt("You are a helpful coding assistant")
    agent.set_tools([ReadTool(), WriteTool()])

    async for event in agent.prompt("Hello!"):
        print(event.type)

文档：
    https://github.com/yourusername/pi-mono-python
================================================================================
"""

from .types import (
    Role,
    StopReason,
    ContentType,
    TextContent,
    ImageContent,
    ToolCallContent,
    ToolResultContent,
    ThinkingContent,
    ContentBlock,
    UserMessage,
    AssistantMessage,
    ToolResultMessage,
    BashExecutionMessage,
    CustomMessage,
    BranchSummaryMessage,
    CompactionSummaryMessage,
    Tool,
    ToolParameters,
    ToolParameter,
    AgentTool,
    AgentToolResult,
    AgentEvent,
    AgentEventType,
    AgentState,
    AgentContext,
    ModelInfo,
    TokenUsage,
    AgentLoopConfig,
    ThinkingLevel,
)

from .agent import Agent
from .agent_loop import LLMProvider, MockLLMProvider
from .event_stream import EventStream

from .tools import (
    ReadTool,
    WriteTool,
    EditTool,
    BashTool,
    GlobTool,
    GrepTool,
)

from .compaction import (
    CompactionSettings,
    CompactionPreparation,
    CompactionResult,
    estimate_tokens,
    estimate_context_tokens,
    find_cut_point,
    prepare_compaction,
    generate_summary,
    compact,
    should_compact,
    truncate_messages,
)

__version__ = "0.1.0"
__author__ = "pi-mono-python"

__all__ = [
    # 类型
    "Role",
    "StopReason",
    "ContentType",
    "TextContent",
    "ImageContent",
    "ToolCallContent",
    "ToolResultContent",
    "ThinkingContent",
    "ContentBlock",
    "UserMessage",
    "AssistantMessage",
    "ToolResultMessage",
    "BashExecutionMessage",
    "CustomMessage",
    "BranchSummaryMessage",
    "CompactionSummaryMessage",
    "Tool",
    "ToolParameters",
    "ToolParameter",
    "AgentTool",
    "AgentToolResult",
    "AgentEvent",
    "AgentEventType",
    "AgentState",
    "AgentContext",
    "ModelInfo",
    "TokenUsage",
    "AgentLoopConfig",
    "ThinkingLevel",
    # 核心
    "Agent",
    "LLMProvider",
    "MockLLMProvider",
    "EventStream",
    # 工具
    "ReadTool",
    "WriteTool",
    "EditTool",
    "BashTool",
    "GlobTool",
    "GrepTool",
    # 压缩
    "CompactionSettings",
    "CompactionPreparation",
    "CompactionResult",
    "estimate_tokens",
    "estimate_context_tokens",
    "find_cut_point",
    "prepare_compaction",
    "generate_summary",
    "compact",
    "should_compact",
    "truncate_messages",
]
