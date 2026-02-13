"""
================================================================================
Agent 类
================================================================================

本模块提供了 Agent 类，这是用户使用 pi-mono 的主要入口。

功能：
1. 状态管理：系统提示词、模型、工具、消息历史
2. 消息队列：steering（打断）和 follow-up（排队）机制
3. 事件订阅：监听 Agent 运行过程中的事件
4. 生命周期控制：prompt()、continue()、abort()、reset()

使用示例：
```python
# 创建 Agent
agent = Agent()

# 配置
agent.set_system_prompt("You are a helpful assistant")
agent.set_tools([ReadTool(), WriteTool()])

# 订阅事件
agent.subscribe(lambda e: print(f"{e.type}: {e.message}"))

# 发送消息
async for event in agent.prompt("Hello!"):
    print(event.type)
```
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
    Set,
    Tuple,
    Union,
)
from dataclasses import dataclass, field

from .types import (
    Role,
    BaseMessage,
    UserMessage,
    AssistantMessage,
    ToolResultMessage,
    TextContent,
    ImageContent,
    AgentTool,
    AgentToolResult,
    AgentContext,
    AgentState,
    AgentEvent,
    AgentEventType,
    ModelInfo,
    ConvertToLlmCallable,
    TransformContextCallable,
    AgentLoopConfig,
    SteeringMode,
    FollowUpMode,
    ThinkingLevel,
    BashExecutionMessage,
)
from .agent_loop import (
    agent_loop,
    agent_loop_continue,
    LLMProvider,
)
from .event_stream import EventStream


# ============================================================================
# Agent 类
# ============================================================================


class Agent:
    """
    Agent 类

    这是使用 pi-mono 的主要入口类，封装了：
    - 状态管理（消息历史、工具、模型配置）
    - 消息队列（steering、follow-up）
    - 事件系统
    - 生命周期控制

    Attributes:
        _state: Agent 运行状态
        _listeners: 事件监听器集合
        _running_task: 当前运行的任务
        _abort_controller: 取消控制器
    """

    def __init__(
        self,
        system_prompt: str = "",
        model: Optional[ModelInfo] = None,
        tools: Optional[List[AgentTool]] = None,
        convert_to_llm: Optional[Callable[[List[BaseMessage]], List[BaseMessage]]] = None,
        transform_context: Optional[Callable] = None,
    ):
        """
        初始化 Agent

        Args:
            system_prompt: 系统提示词
            model: 模型信息
            tools: 可用工具列表
            convert_to_llm: 消息转换函数
            transform_context: 上下文转换函数
        """
        # 状态
        self._state = AgentState(
            system_prompt=system_prompt,
            model=model or ModelInfo(provider="mock", model_id="mock"),
            tools=tools or [],
            messages=[],
        )

        # 事件监听
        self._listeners: Set[Callable[[AgentEvent], None]] = set()

        # 运行控制
        self._running_task: Optional[asyncio.Task] = None
        self._abort_event: Optional[asyncio.Event] = None

        # 消息队列
        self._steering_queue: List[BaseMessage] = []
        self._follow_up_queue: List[BaseMessage] = []

        # 默认转换函数
        if convert_to_llm:
            self._convert_to_llm = ConvertToLlmCallable(func=convert_to_llm)
        else:
            self._convert_to_llm = ConvertToLlmCallable(func=self._default_convert_to_llm)

        if transform_context:
            self._transform_context = TransformContextCallable(func=transform_context)
        else:
            self._transform_context = None

        # LLM 提供商
        self._llm_provider: Optional[LLMProvider] = None

    # ============================================================================
    # 状态管理
    # ============================================================================

    @property
    def state(self) -> AgentState:
        """获取当前状态"""
        return self._state

    @property
    def messages(self) -> List[BaseMessage]:
        """获取消息历史"""
        return self._state.messages

    @property
    def tools(self) -> List[AgentTool]:
        """获取工具列表"""
        return self._state.tools

    @property
    def is_running(self) -> bool:
        """检查是否正在运行"""
        return self._state.is_streaming

    def set_system_prompt(self, prompt: str):
        """
        设置系统提示词

        Args:
            prompt: 系统提示词
        """
        self._state.system_prompt = prompt

    def get_system_prompt(self) -> str:
        """获取系统提示词"""
        return self._state.system_prompt

    def set_model(self, model: ModelInfo):
        """
        设置模型

        Args:
            model: 模型信息
        """
        self._state.model = model

    def get_model(self) -> Optional[ModelInfo]:
        """获取模型信息"""
        return self._state.model

    def set_llm_provider(self, provider: LLMProvider):
        """
        设置 LLM 提供商

        Args:
            provider: LLM 提供商实例（如 DeepSeekProvider）
        """
        self._llm_provider = provider

    def get_llm_provider(self) -> Optional[LLMProvider]:
        """获取 LLM 提供商"""
        return self._llm_provider

    def set_tools(self, tools: List[AgentTool]):
        """
        设置可用工具

        Args:
            tools: 工具列表
        """
        self._state.tools = tools

    def add_tool(self, tool: AgentTool):
        """
        添加工具

        Args:
            tool: 要添加的工具
        """
        self._state.tools.append(tool)

    def remove_tool(self, name: str) -> bool:
        """
        移除工具

        Args:
            name: 工具名称

        Returns:
            是否成功移除
        """
        for i, tool in enumerate(self._state.tools):
            if tool.name == name:
                self._state.tools.pop(i)
                return True
        return False

    def clear_tools(self):
        """清空所有工具"""
        self._state.tools = []

    def replace_messages(self, messages: List[BaseMessage]):
        """
        替换消息历史

        Args:
            messages: 新的消息列表
        """
        self._state.messages = list(messages)

    def append_message(self, message: BaseMessage):
        """
        添加消息到历史

        Args:
            message: 要添加的消息
        """
        self._state.messages.append(message)

    def clear_messages(self):
        """清空消息历史"""
        self._state.messages = []

    # ============================================================================
    # 消息队列管理
    # ============================================================================

    def steer(self, message: BaseMessage):
        """
        添加 steering 消息

        Steering 消息会打断当前工具执行，立即注入到对话中。
        用户按下 Enter 键时调用此方法。

        工作流程：
            1. 用户按下 Enter
            2. 当前工具执行完成
            3. 剩余工具被跳过
            4. Steering 消息被添加到对话
            5. LLM 立即响应新消息

        Args:
            message: Steering 消息
        """
        self._steering_queue.append(message)

    def follow_up(self, message: BaseMessage):
        """
        添加 follow-up 消息

        Follow-up 消息会在 Agent 完全停止后处理。
        用户按下 Alt+Enter 键时调用此方法。

        工作流程：
            1. 用户按下 Alt+Enter
            2. Agent 完成当前所有工作
            3. Follow-up 消息被添加到队列
            4. Agent 继续处理队列中的消息

        Args:
            message: Follow-up 消息
        """
        self._follow_up_queue.append(message)

    def clear_steering_queue(self):
        """清空 steering 队列"""
        self._steering_queue = []

    def clear_follow_up_queue(self):
        """清空 follow-up 队列"""
        self._follow_up_queue = []

    def clear_all_queues(self):
        """清空所有队列"""
        self._steering_queue = []
        self._follow_up_queue = []

    def get_steering_queue(self) -> List[BaseMessage]:
        """获取 steering 队列副本"""
        return list(self._steering_queue)

    def get_follow_up_queue(self) -> List[BaseMessage]:
        """获取 follow-up 队列副本"""
        return list(self._follow_up_queue)

    def has_queued_messages(self) -> bool:
        """检查是否有待处理的消息"""
        return len(self._steering_queue) > 0 or len(self._follow_up_queue) > 0

    async def _dequeue_steering(self) -> List[BaseMessage]:
        """
        取出 steering 消息

        根据 steering_mode 决定是一次取一条还是全部取走。

        Returns:
            Steering 消息列表
        """
        # 默认使用 "one-at-a-time" 模式
        if self._steering_queue:
            msg = self._steering_queue[0]
            self._steering_queue = self._steering_queue[1:]
            return [msg]
        return []

    async def _dequeue_follow_up(self) -> List[BaseMessage]:
        """
        取出 follow-up 消息

        根据 follow_up_mode 决定是一次取一条还是全部取走。

        Returns:
            Follow-up 消息列表
        """
        if self._follow_up_queue:
            msg = self._follow_up_queue[0]
            self._follow_up_queue = self._follow_up_queue[1:]
            return [msg]
        return []

    # ============================================================================
    # 事件系统
    # ============================================================================

    def subscribe(self, callback: Callable[[AgentEvent], None]) -> Callable[[], None]:
        """
        订阅 Agent 事件

        Args:
            callback: 事件回调函数

        Returns:
            取消订阅的函数
        """
        self._listeners.add(callback)

        def unsubscribe():
            self._listeners.discard(callback)

        return unsubscribe

    def emit(self, event: AgentEvent):
        """
        发送事件给所有监听器

        Args:
            event: 要发送的事件
        """
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception:
                pass  # 忽略监听器中的错误

    # ============================================================================
    # 核心 API
    # ============================================================================

    def abort(self):
        """
        取消当前运行

        如果 Agent 正在处理消息，会停止当前循环。
        """
        if self._abort_event:
            self._abort_event.set()
        self._state.is_streaming = False

    def reset(self):
        """
        重置 Agent 状态

        清空消息历史、队列、错误状态等。
        """
        self._state.messages = []
        self._state.is_streaming = False
        self._state.stream_message = None
        self._state.pending_tool_calls = []
        self._state.error = None
        self._steering_queue = []
        self._follow_up_queue = []

    async def wait_for_idle(self):
        """
        等待当前运行完成

        如果 Agent 正在处理消息，会阻塞直到完成。
        """
        if self._running_task:
            await self._running_task

    async def prompt(
        self,
        message: Union[str, BaseMessage, List[BaseMessage]],
        images: Optional[List[str]] = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """
        发送消息给 Agent

        这是 Agent 的主要交互方法。

        Args:
            message: 消息内容（字符串或消息对象）
            images: 可选的图片 URL 列表

        Yields:
            AgentEvent: 运行过程中产生的事件

        Raises:
            RuntimeError: 如果 Agent 正在运行

        Example:
            ```python
            # 发送字符串消息
            async for event in agent.prompt("帮我写个函数"):
                print(event.type)

            # 发送消息对象
            async for event in agent.prompt(UserMessage(content=[...])):
                print(event.type)
            ```
        """
        # 检查是否正在运行
        if self._state.is_streaming:
            raise RuntimeError(
                "Agent is already processing. "
                "Use steer() or follow_up() to queue messages, "
                "or wait for completion."
            )

        # =========================================================================
        # 构建消息
        # =========================================================================
        if isinstance(message, str):
            # 字符串 -> UserMessage
            content = [TextContent(text=message)]
            if images:
                content.extend([ImageContent(url=img) for img in images])

            prompts = [UserMessage(
                role=Role.USER,
                content=content,
                timestamp=int(__import__("time").time() * 1000),
            )]
        elif isinstance(message, list):
            # 消息列表
            prompts = message
        else:
            # 单个消息对象
            prompts = [message]

        # =========================================================================
        # 构建上下文
        # =========================================================================
        context = AgentContext(
            system_prompt=self._state.system_prompt,
            messages=list(self._state.messages),
            tools=self._state.tools,
        )

        # =========================================================================
        # 构建配置
        # =========================================================================
        config = AgentLoopConfig(
            model=self._state.model,
            convert_to_llm=self._convert_to_llm,
            transform_context=self._transform_context,
            get_steering_messages=self._dequeue_steering,
            get_follow_up_messages=self._dequeue_follow_up,
        )

        # =========================================================================
        # 更新状态
        # =========================================================================
        self._abort_event = asyncio.Event()
        self._state.is_streaming = True
        self._state.error = None

        # =========================================================================
        # 启动循环 - 直接 yield 事件
        # =========================================================================
        # 使用 yield from 来真正创建一个异步生成器
        # 这样 async for agent.prompt(...) 才能正常工作
        try:
            async for event in agent_loop(
                prompts=prompts,
                context=context,
                config=config,
                llm_provider=self._llm_provider,
            ):
                # 更新内部状态
                self._update_state(event)
                # 发送事件给监听器
                self.emit(event)
                # Yield 事件给调用者
                yield event

        except asyncio.CancelledError:
            self._state.is_streaming = False
            self._running_task = None
            raise

        # 循环结束
        self._state.is_streaming = False
        self._running_task = None

    async def continue_(self) -> AsyncGenerator[AgentEvent, None]:
        """
        继续 Agent 运行

        用于：
        - 重试失败的请求
        - 处理队列中的 steering/follow-up 消息

        Raises:
            RuntimeError: 如果 Agent 正在运行
            ValueError: 如果没有可继续的消息

        Example:
            ```python
            # Agent 出错后重试
            try:
                async for event in agent.prompt("..."):
                    print(event.type)
            except Exception:
                pass

            # 继续处理
            async for event in agent.continue_():
                print(event.type)
            ```
        """
        if self._state.is_streaming:
            raise RuntimeError(
                "Agent is already processing. Wait for completion before continuing."
            )

        if not self._state.messages:
            raise ValueError("No messages to continue from")

        # 检查最后一条消息
        last_message = self._state.messages[-1]

        if last_message.role == Role.ASSISTANT:
            # 尝试处理队列
            steering = await self._dequeue_steering()
            if steering:
                async for event in agent_loop(
                    prompts=steering,
                    context=AgentContext(
                        system_prompt=self._state.system_prompt,
                        messages=list(self._state.messages),
                        tools=self._state.tools,
                    ),
                    config=AgentLoopConfig(
                        model=self._state.model,
                        convert_to_llm=self._convert_to_llm,
                        transform_context=self._transform_context,
                        get_steering_messages=None,  # 跳过 steering
                        get_follow_up_messages=self._dequeue_follow_up,
                    ),
                    llm_provider=self._llm_provider,
                ):
                    self._update_state(event)
                    self.emit(event)
                    yield event
                return

            follow_up = await self._dequeue_follow_up()
            if follow_up:
                async for event in agent_loop(
                    prompts=follow_up,
                    context=AgentContext(
                        system_prompt=self._state.system_prompt,
                        messages=list(self._state.messages),
                        tools=self._state.tools,
                    ),
                    config=AgentLoopConfig(
                        model=self._state.model,
                        convert_to_llm=self._convert_to_llm,
                        transform_context=self._transform_context,
                        get_steering_messages=self._dequeue_steering,
                        get_follow_up_messages=self._dequeue_follow_up,
                    ),
                    llm_provider=self._llm_provider,
                ):
                    self._update_state(event)
                    self.emit(event)
                    yield event
                return

            raise ValueError("Cannot continue from assistant message")

        # 继续当前上下文
        async for event in agent_loop_continue(
            context=AgentContext(
                system_prompt=self._state.system_prompt,
                messages=list(self._state.messages),
                tools=self._state.tools,
            ),
            config=AgentLoopConfig(
                model=self._state.model,
                convert_to_llm=self._convert_to_llm,
                transform_context=self._transform_context,
                get_steering_messages=self._dequeue_steering,
                get_follow_up_messages=self._dequeue_follow_up,
            ),
            llm_provider=self._llm_provider,
        ):
            self._update_state(event)
            self.emit(event)
            yield event

    def _update_state(self, event: AgentEvent):
        """
        根据事件更新内部状态

        Args:
            event: 发生的事件
        """
        event_type = event.type

        if event_type == AgentEventType.MESSAGE_START:
            self._state.stream_message = event.message

        elif event_type == AgentEventType.MESSAGE_END:
            self._state.stream_message = None
            if event.message:
                self._state.messages.append(event.message)

        elif event_type == AgentEventType.TOOL_EXECUTION_START:
            if event.tool_call_id not in self._state.pending_tool_calls:
                self._state.pending_tool_calls.append(event.tool_call_id)

        elif event_type == AgentEventType.TOOL_EXECUTION_END:
            if event.tool_call_id in self._state.pending_tool_calls:
                self._state.pending_tool_calls.remove(event.tool_call_id)

        elif event_type == AgentEventType.AGENT_END:
            self._state.is_streaming = False
            self._state.stream_message = None
            if event.messages:
                self._state.messages = event.messages

        elif event_type == AgentEventType.TURN_END:
            if event.message and hasattr(event.message, "stop_reason"):
                stop_reason = event.message.stop_reason
                if stop_reason in ("error", "aborted"):
                    self._state.error = getattr(event.message, "error_message", None)

    # ============================================================================
    # 默认转换函数
    # ============================================================================

    def _default_convert_to_llm(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """
        默认 convertToLlm 函数

        只保留 LLM 能理解的标准消息类型：
        - user
        - assistant
        - toolResult

        自定义消息类型（如 artifact、notification）会被过滤掉。

        Args:
            messages: 原始消息列表

        Returns:
            过滤后的消息列表
        """
        result = []
        for msg in messages:
            role = msg.role
            if role in (Role.USER, Role.ASSISTANT, Role.TOOL_RESULT):
                result.append(msg)
        return result
