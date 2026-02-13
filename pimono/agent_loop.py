"""
================================================================================
Agent Loop（代理循环）
================================================================================

本模块是 pi-mono Agent 的核心，实现了 Agent 的主循环逻辑。

核心工作流程：
```
用户消息 → LLM 调用 → [有工具调用？]
                     ├── 是 → 执行工具 → 工具结果 → 回到 LLM 调用
                     └── 否 → 结束
```

双层循环设计：
1. 内层循环：处理工具调用和 steering（用户打断）
2. 外层循环：处理 follow-up（排队消息）

关键设计点：
- 事件驱动：所有状态变化都通过事件发出
- 消息转换边界：convertToLlm() 是 AgentMessage 和 LLM Message 之间的边界
- 工具执行隔离：每个工具独立执行，支持取消
================================================================================
"""

from __future__ import annotations

import asyncio
import uuid
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    TypeVar,
    Awaitable,
)
from dataclasses import dataclass

from .types import (
    Role,
    StopReason,
    ContentBlock,
    TextContent,
    ToolCallContent,
    ToolResultContent,
    ToolResultMessage,
    BaseMessage,
    AssistantMessage,
    AgentTool,
    AgentToolResult,
    AgentContext,
    AgentLoopConfig,
    ModelInfo,
    AgentEvent,
    AgentEventType,
)
from .event_stream import (
    EventStream,
    agent_start_event,
    agent_end_event,
    turn_start_event,
    turn_end_event,
    message_start_event,
    message_end_event,
    message_update_event,
    tool_execution_start_event,
    tool_execution_end_event,
    tool_execution_update_event,
)


# ═══════════════════════════════════════════════════════════════════════════
# LLM 提供商接口（抽象）
# ═══════════════════════════════════════════════════════════════════════════


class LLMProvider:
    """
    LLM 提供商抽象接口

    所有 LLM 实现（OpenAI、Anthropic、Google 等）都需要实现此接口。

    这使得 Agent 可以支持多种 LLM，而不需要修改核心逻辑。
    """

    async def stream(
        self,
        model: ModelInfo,
        system_prompt: str,
        messages: List[BaseMessage],
        tools: List[AgentTool],
        api_key: Optional[str] = None,
        reasoning: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        流式生成响应

        子类必须实现此方法。

        Args:
            model: 模型信息
            system_prompt: 系统提示词
            messages: 消息历史
            tools: 可用工具
            api_key: API 密钥
            reasoning: 思考级别

        Yields:
            事件字典，包含事件类型和数据
        """
        raise NotImplementedError()

    async def complete(
        self,
        model: ModelInfo,
        system_prompt: str,
        messages: List[BaseMessage],
        tools: List[AgentTool],
        api_key: Optional[str] = None,
        reasoning: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        非流式生成响应

        用于摘要生成等不需要流式的场景。

        Returns:
            响应结果
        """
        raise NotImplementedError()


# ═══════════════════════════════════════════════════════════════════════════
# 默认 LLM 提供商（模拟）
# ═══════════════════════════════════════════════════════════════════════════


class MockLLMProvider(LLMProvider):
    """
    模拟 LLM 提供商

    用于测试和开发。不调用真实 API，而是模拟响应。

    特点：
    - 立即返回
    - 可以配置返回内容
    - 支持模拟工具调用
    """

    def __init__(self):
        self.responses: List[Dict[str, Any]] = []
        self.response_index = 0
        self._error: Optional[Exception] = None

    def set_responses(self, responses: List[Dict[str, Any]]):
        """设置要返回的响应列表"""
        self.responses = responses
        self.response_index = 0

    def set_error(self, error: Exception):
        """设置要抛出的错误"""
        self._error = error

    def reset(self):
        """重置状态"""
        self.response_index = 0
        self._error = None

    async def stream(
        self,
        model: ModelInfo,
        system_prompt: str,
        messages: List[BaseMessage],
        tools: List[AgentTool],
        api_key: Optional[str] = None,
        reasoning: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """模拟流式响应"""
        if self._error:
            raise self._error

        if self.response_index >= len(self.responses):
            # 默认响应
            last_message = messages[-1] if messages else None
            user_content = ""
            if last_message:
                for block in last_message.content:
                    if block.type == "text":
                        user_content = block.text
                        break

            assistant_msg = AssistantMessage(
                role=Role.ASSISTANT,
                content=[TextContent(text=f"我收到了你的消息: {user_content[:50]}...")],
                stop_reason=StopReason.STOP,
            )
            # 返回字典而不是对象
            yield {"type": "start", "partial": assistant_msg.model_dump()}
            yield {"type": "done"}
            return

        response = self.responses[self.response_index]
        self.response_index += 1

        # 解析响应
        if isinstance(response, dict):
            response_type = response.get("type", "text")
            response_content = response.get("content", "")
            stop = response.get("stop_reason", StopReason.STOP)

            # 构建 assistant 消息
            assistant_msg = AssistantMessage(
                role=Role.ASSISTANT,
                content=[TextContent(text=response_content)] if response_content else [],
                stop_reason=stop,
            )

            # 检查是否需要工具调用
            if response_type == "tool_calls" or response.get("tool_calls"):
                tool_calls = []
                for tc in response.get("tool_calls", []):
                    tool_calls.append(ToolCallContent(
                        id=str(uuid.uuid4()),
                        name=tc["name"],
                        arguments=tc.get("arguments", {}),
                    ))
                assistant_msg.tool_calls = tool_calls

            # 返回字典而不是对象
            yield {"type": "start", "partial": assistant_msg.model_dump()}
            yield {"type": "done"}
        else:
            # 直接返回内容
            assistant_msg = AssistantMessage(
                role=Role.ASSISTANT,
                content=[TextContent(text=str(response))],
                stop_reason=StopReason.STOP,
            )
            yield {"type": "start", "partial": assistant_msg.model_dump()}
            yield {"type": "done"}

    async def complete(
        self,
        model: ModelInfo,
        system_prompt: str,
        messages: List[BaseMessage],
        tools: List[AgentTool],
        api_key: Optional[str] = None,
        reasoning: Optional[str] = None,
    ) -> Dict[str, Any]:
        """模拟非流式响应"""
        response_text = "这是一个摘要..."
        return {
            "content": [{"type": "text", "text": response_text}],
            "stop_reason": StopReason.STOP,
            "usage": {"input_tokens": 100, "output_tokens": 50},
        }


# ═══════════════════════════════════════════════════════════════════════════
# Agent Loop 核心函数
# ═══════════════════════════════════════════════════════════════════════════


async def agent_loop(
    prompts: List[BaseMessage],
    context: AgentContext,
    config: AgentLoopConfig,
    llm_provider: Optional[LLMProvider] = None,
) -> AsyncGenerator[AgentEvent, None]:
    """
    启动 Agent 循环（新增对话）

    这是 Agent 的主要入口函数之一。用于开始新的对话。

    工作流程：
        1. 创建事件流
        2. 将用户消息添加到上下文
        3. 发出 agent_start、turn_start、message_start/end 事件
        4. 启动主循环并 yield 事件

    Args:
        prompts: 用户消息列表
        context: Agent 上下文（包含历史消息、工具等）
        config: Agent 循环配置
        llm_provider: LLM 提供商（可选，默认使用 Mock）

    Yields:
        AgentEvent: 运行过程中产生的事件

    Example:
        ```python
        async for event in agent_loop(
            [UserMessage(content=[TextContent(text="Hello"])],
            context,
            config,
        ):
            print(event.type)
        ```
    """
    stream = EventStream(terminate_on=AgentEventType.AGENT_END)
    new_messages: List[BaseMessage] = list(prompts)

    # 构建当前上下文（包含历史消息 + 新消息）
    current_context = AgentContext(
        system_prompt=context.system_prompt,
        messages=[*context.messages, *prompts],
        tools=context.tools,
    )

    # 发出生命周期开始事件
    stream.push(agent_start_event())
    stream.push(turn_start_event())

    # 发出消息开始/结束事件
    for prompt in prompts:
        stream.push(message_start_event(prompt))
        stream.push(message_end_event(prompt))

    # 启动主循环（不 await，而是通过事件流 yield）
    # 注意：必须使用 asyncio.create_task 来启动后台任务
    loop_task = asyncio.create_task(_run_loop(
        current_context=current_context,
        new_messages=new_messages,
        config=config,
        stream=stream,
        llm_provider=llm_provider,
    ))

    # 直接 yield 事件流中的事件
    async for event in stream:
        yield event

    # 等待循环完成
    await loop_task


async def agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    llm_provider: Optional[LLMProvider] = None,
) -> AsyncGenerator[AgentEvent, None]:
    """
    继续 Agent 循环（不添加新消息）

    用于：
    - 重试失败的请求
    - 处理队列中的 steering/follow-up 消息

    注意：上下文的最后一条消息必须是 user 或 tool_result，
    否则 LLM 提供商会拒绝请求。

    Args:
        context: Agent 上下文
        config: Agent 循环配置
        llm_provider: LLM 提供商

    Yields:
        AgentEvent: 运行过程中产生的事件
    """
    stream = EventStream(terminate_on=AgentEventType.AGENT_END)

    # 验证
    if not context.messages:
        raise ValueError("Cannot continue: no messages in context")

    if context.messages[-1].role == Role.ASSISTANT:
        raise ValueError("Cannot continue from assistant message")

    stream.push(agent_start_event())
    stream.push(turn_start_event())

    # 启动主循环并 yield 事件
    loop_task = asyncio.create_task(_run_loop(
        current_context=context,
        new_messages=[],  # 不添加新消息
        config=config,
        stream=stream,
        llm_provider=llm_provider,
    ))

    # 直接 yield 事件流中的事件
    async for event in stream:
        yield event

    # 等待循环完成
    await loop_task


# ═══════════════════════════════════════════════════════════════════════════
# 主循环逻辑
# ═══════════════════════════════════════════════════════════════════════════


async def _run_loop(
    current_context: AgentContext,
    new_messages: List[BaseMessage],
    config: AgentLoopConfig,
    stream: EventStream,
    llm_provider: Optional[LLMProvider] = None,
):
    """
    主循环：处理工具调用、steering、follow-up

    这是 Agent 的核心逻辑，采用双层循环设计：

    ┌─────────────────────────────────────────────────────────────┐
    │  OUTER LOOP (外层) - 处理 follow-up 消息                    │
    │  while True:                                               │
    │    ┌─────────────────────────────────────────────────────┐  │
    │    │  INNER LOOP (内层) - 核心 Agent 循环                 │  │
    │    │  while 有工具调用 OR 有 pending messages:            │  │
    │    │                                                     │  │
    │    │    1. 注入 pending messages                         │  │
    │    │                                                     │  │
    │    │    2. 调用 LLM → 获取响应                            │  │
    │    │                                                     │  │
    │    │    3. 执行工具调用（如有）                            │  │
    │    │                                                     │  │
    │    │    4. 检查 steering（用户打断）                       │  │
    │    │                                                     │  │
    │    │  结束内层循环                                        │  │
    │    └─────────────────────────────────────────────────────┘  │
    │                                                              │
    │    5. 检查 follow-up messages                               │
    │       - 有 → 继续外层循环                                    │
    │       - 无 → 退出                                           │
    └─────────────────────────────────────────────────────────────┘

    Args:
        current_context: 当前 Agent 上下文
        new_messages: 本轮新增的消息
        config: Agent 循环配置
        stream: 事件流
        llm_provider: LLM 提供商
    """
    provider = llm_provider or MockLLMProvider()
    first_turn = True
    pending_messages: List[BaseMessage] = []

    # ═══════════════════════════════════════════════════════════════
    # 外层循环：处理 follow-up
    # ═══════════════════════════════════════════════════════════════
    while True:
        has_more_tool_calls = True
        steering_after_tools: Optional[List[BaseMessage]] = None

        # ═══════════════════════════════════════════════════════════
        # 内层循环：处理工具调用
        # ═══════════════════════════════════════════════════════════
        while has_more_tool_calls or pending_messages:
            if not first_turn:
                stream.push(turn_start_event())
            else:
                first_turn = False

            # ─────────────────────────────────────────────────────
            # 步骤 1: 注入 pending messages
            # ─────────────────────────────────────────────────────
            if pending_messages:
                for msg in pending_messages:
                    stream.push(message_start_event(msg))
                    stream.push(message_end_event(msg))
                    current_context.messages.append(msg)
                    new_messages.append(msg)
                pending_messages = []

            # ─────────────────────────────────────────────────────
            # 步骤 2: 调用 LLM 获取响应
            # ─────────────────────────────────────────────────────
            message = await _stream_assistant_response(
                current_context=current_context,
                config=config,
                stream=stream,
                llm_provider=provider,
            )
            new_messages.append(message)

            # 检查是否错误或中断
            if message.stop_reason in (StopReason.ERROR, StopReason.ABORTED):
                stream.push(turn_end_event(message, []))
                stream.push(agent_end_event(new_messages))
                stream.end()
                return

            # ─────────────────────────────────────────────────────
            # 步骤 3: 执行工具调用
            # ─────────────────────────────────────────────────────
            if message.has_tool_calls:
                tool_results, steering = await _execute_tool_calls(
                    tools=current_context.tools,
                    assistant_message=message,
                    stream=stream,
                    get_steering_messages=config.get_steering_messages,
                )

                # 将工具结果添加到上下文
                for result in tool_results:
                    current_context.messages.append(result)
                    new_messages.append(result)

                steering_after_tools = steering

            stream.push(turn_end_event(message, []))

            # 如果没有工具调用，设置标志为 False 以退出内层循环
            if not message.has_tool_calls:
                has_more_tool_calls = False

            # ─────────────────────────────────────────────────────
            # 步骤 4: 处理 steering messages（用户打断）
            # ─────────────────────────────────────────────────────
            if steering_after_tools:
                pending_messages = steering_after_tools
                steering_after_tools = None
            elif config.get_steering_messages:
                pending_messages = await config.get_steering_messages()

        # ═══════════════════════════════════════════════════════════
        # 外层循环：检查 follow-up
        # ═══════════════════════════════════════════════════════════
        if config.get_follow_up_messages:
            follow_up_messages = await config.get_follow_up_messages()
            if follow_up_messages:
                pending_messages = follow_up_messages
                continue  # 继续外层循环

        # 没有更多消息，结束
        stream.push(agent_end_event(new_messages))
        stream.end()
        return


# ═══════════════════════════════════════════════════════════════════════════
# LLM 调用
# ═══════════════════════════════════════════════════════════════════════════


async def _stream_assistant_response(
    current_context: AgentContext,
    config: AgentLoopConfig,
    stream: EventStream,
    llm_provider: LLMProvider,
) -> AssistantMessage:
    """
    调用 LLM 获取助手响应

    这是 Agent 与 LLM 交互的核心函数。

    消息转换流程：
    ┌─────────────────────────────────────────────────────────────┐
    │  AgentMessage[]                                             │
    │      │                                                     │
    │      ▼                                                     │
    │  transformContext() [可选]                                  │
    │      │  - 上下文压缩                                        │
    │      │  - 注入外部信息                                       │
    │      │                                                     │
    │      ▼                                                     │
    │  AgentMessage[] (转换后)                                    │
    │      │                                                     │
    │      ▼                                                     │
    │  convertToLlm() [必需 - 边界！]                            │
    │      │  - 过滤自定义消息类型                                 │
    │      │  - 转换为 LLM 兼容格式                                │
    │      │                                                     │
    │      ▼                                                     │
    │  Message[]                                                 │
    │      │                                                     │
    │      ▼                                                     │
    │  LLM API                                                   │
    └─────────────────────────────────────────────────────────────┘

    Args:
        current_context: Agent 上下文
        config: Agent 循环配置
        stream: 事件流
        llm_provider: LLM 提供商

    Returns:
        AssistantMessage: LLM 的响应消息
    """
    # ═══════════════════════════════════════════════════════════════
    # 步骤 1: 可选 - 转换上下文（压缩、注入信息等）
    # ═══════════════════════════════════════════════════════════════
    messages = current_context.messages
    if config.transform_context:
        messages = await config.transform_context(messages)

    # ═══════════════════════════════════════════════════════════════
    # 步骤 2: 必需 - 转换为 LLM 消息格式
    # ═══════════════════════════════════════════════════════════════
    llm_messages = await config.convert_to_llm(messages)

    # ═══════════════════════════════════════════════════════════════
    # 步骤 3: 调用 LLM
    # ═══════════════════════════════════════════════════════════════
    response_stream = llm_provider.stream(
        model=config.model,
        system_prompt=current_context.system_prompt,
        messages=llm_messages,
        tools=current_context.tools,
        api_key=config.api_key,
        reasoning=config.reasoning,
    )

    # ═══════════════════════════════════════════════════════════════
    # 步骤 4: 处理流式响应
    # ═══════════════════════════════════════════════════════════════
    partial_message: Optional[AssistantMessage] = None
    added_partial = False

    async for event in response_stream:
        event_type = event.get("type", "")

        if event_type == "start":
            # 开始流式响应
            partial_message = AssistantMessage(**event.get("partial", {}))
            current_context.messages.append(partial_message)
            added_partial = True
            stream.push(message_start_event(partial_message))

        elif event_type in ("text_start", "text_delta", "text_end",
                            "thinking_start", "thinking_delta", "thinking_end",
                            "toolcall_start", "toolcall_delta", "toolcall_end"):
            # 流式更新
            if partial_message:
                partial_message = AssistantMessage(**event.get("partial", {}))
                current_context.messages[-1] = partial_message
                stream.push(message_update_event(partial_message, event))

        elif event_type in ("done", "error"):
            # 响应完成
            result = event.get("result", {})
            final_message = AssistantMessage(**result) if result else partial_message

            if added_partial:
                current_context.messages[-1] = final_message
            else:
                current_context.messages.append(final_message)

            if not added_partial:
                stream.push(message_start_event(final_message))

            stream.push(message_end_event(final_message))
            return final_message

    # 如果流结束但没有 done 事件，返回当前部分消息
    return partial_message


# ═══════════════════════════════════════════════════════════════════════════
# 工具执行
# ═══════════════════════════════════════════════════════════════════════════


async def _execute_tool_calls(
    tools: List[AgentTool],
    assistant_message: AssistantMessage,
    stream: EventStream,
    get_steering_messages: Optional[Callable[[], Awaitable[List[BaseMessage]]]] = None,
) -> Tuple[List[ToolResultMessage], Optional[List[BaseMessage]]]:
    """
    执行助手消息中的所有工具调用

    工作流程：
        for 每个 tool_call:
            1. 找到对应工具
            2. 验证参数
            3. 执行工具
            4. 发出事件
            5. 检查 steering（用户打断）
            6. 如果打断，跳过剩余工具

    Args:
        tools: 可用工具列表
        assistant_message: 助手消息（包含 tool_calls）
        stream: 事件流
        get_steering_messages: 获取 steering 消息的回调

    Returns:
        Tuple[工具结果列表, steering 消息列表]
    """
    tool_calls = assistant_message.tool_calls
    results: List[ToolResultMessage] = []
    steering_messages: Optional[List[BaseMessage]] = None

    for i, tool_call in enumerate(tool_calls):
        # ═══════════════════════════════════════════════════════════
        # 查找工具
        # ═══════════════════════════════════════════════════════════
        tool = next((t for t in tools if t.name == tool_call.name), None)

        # ═══════════════════════════════════════════════════════════
        # 发出工具执行开始事件
        # ═══════════════════════════════════════════════════════════
        stream.push(tool_execution_start_event(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            args=tool_call.arguments,
        ))

        # ═══════════════════════════════════════════════════════════
        # 执行工具
        # ═══════════════════════════════════════════════════════════
        try:
            if not tool:
                raise ValueError(f"Tool '{tool_call.name}' not found")

            # 验证参数
            validated_args = tool._validate_arguments(tool_call.arguments)

            # 执行工具
            result = await tool.execute(
                tool_call_id=tool_call.id,
                arguments=validated_args,
                signal=None,  # 可以传入 AbortSignal
                on_update=lambda partial: stream.push(
                    tool_execution_update_event(
                        tool_call_id=tool_call.id,
                        tool_name=tool_call.name,
                        args=tool_call.arguments,
                        partial_result=partial,
                    )
                ),
            )
            is_error = False

        except Exception as e:
            # 工具执行出错
            result = AgentToolResult(
                content=[TextContent(text=f"Error: {str(e)}")],
                details={"error": str(e)},
            )
            is_error = True

        # ═══════════════════════════════════════════════════════════
        # 发出工具执行结束事件
        # ═══════════════════════════════════════════════════════════
        stream.push(tool_execution_end_event(
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            result=result.model_dump(),
            is_error=is_error,
        ))

        # ═══════════════════════════════════════════════════════════
        # 构建工具结果消息
        # ═══════════════════════════════════════════════════════════
        tool_result_msg = ToolResultMessage(
            role=Role.TOOL_RESULT,
            tool_call_id=tool_call.id,
            tool_name=tool_call.name,
            content=result.content,
            is_error=is_error,
            timestamp=int(__import__("time").time() * 1000),
        )
        results.append(tool_result_msg)

        # 发出消息事件
        stream.push(message_start_event(tool_result_msg))
        stream.push(message_end_event(tool_result_msg))

        # ═══════════════════════════════════════════════════════════
        # 检查 steering（用户打断）
        # ═══════════════════════════════════════════════════════════
        if get_steering_messages:
            steering = await get_steering_messages()
            if steering:
                steering_messages = steering

                # 跳过剩余工具
                for skipped in tool_calls[i + 1:]:
                    _skip_tool_call(skipped, stream)

                break  # 退出循环

    return results, steering_messages


def _skip_tool_call(tool_call: ToolCallContent, stream: EventStream):
    """
    跳过工具调用

    当用户打断（steering）时，标记后续工具为跳过状态。

    Args:
        tool_call: 被跳过的工具调用
        stream: 事件流
    """
    result = AgentToolResult(
        content=[TextContent(text="Skipped due to queued user message.")],
        details={"skipped": True},
    )

    # 发出开始事件
    stream.push(tool_execution_start_event(
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        args=tool_call.arguments,
    ))

    # 发出结束事件（标记为错误）
    stream.push(tool_execution_end_event(
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        result=result.model_dump(),
        is_error=True,
    ))

    # 发出消息事件
    skipped_msg = ToolResultMessage(
        role=Role.TOOL_RESULT,
        tool_call_id=tool_call.id,
        tool_name=tool_call.name,
        content=[TextContent(text="Skipped due to queued user message.")],
        is_error=True,
    )
    stream.push(message_start_event(skipped_msg))
    stream.push(message_end_event(skipped_msg))
