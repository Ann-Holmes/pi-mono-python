"""
================================================================================
事件流（Event Stream）
================================================================================

本模块实现了事件流系统，用于在 Agent 运行过程中发布和订阅事件。

设计理念：
- Agent 不直接调用 UI，而是发出事件
- UI 订阅事件来更新界面
- 这种解耦使得同一个 Agent 可以适配不同的 UI（终端、IDE、Web）

核心组件：
1. EventIterator: 异步迭代器，遍历事件流
2. EventBuffer: 事件缓冲区，支持多订阅者
================================================================================
"""

from __future__ import annotations

from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    Generic,
    List,
    Optional,
    Set,
    TypeVar,
)
from dataclasses import dataclass, field
import asyncio
import threading

from .types import AgentEvent, AgentEventType


_T = TypeVar("_T")


class EventIterator(Generic[_T]):
    """
    异步事件迭代器

    用于异步遍历事件流，支持取消和超时。

    Attributes:
        buffer: 事件缓冲区
        event_type: 终止事件类型（达到此事件时停止迭代）
        finished: 是否已结束
    """

    def __init__(
        self,
        buffer: "EventBuffer",
        terminate_on: Optional[AgentEventType] = None,
    ):
        self._buffer = buffer
        self._terminate_on = terminate_on
        self._finished = False
        self._index = 0
        self._queue: asyncio.Queue = asyncio.Queue()

    def __aiter__(self) -> "EventIterator[_T]":
        """返回自身作为异步迭代器"""
        return self

    async def __anext__(self) -> AgentEvent:
        """
        获取下一个事件

        Returns:
            下一个事件

        Raises:
            StopAsyncIteration: 事件流已结束且没有更多事件
        """
        # 使用循环而不是递归
        while True:
            try:
                event = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=0.1  # 短暂超时检查是否结束
                )

                # 检查是否应该终止
                if self._terminate_on and event.type == self._terminate_on:
                    self._finished = True
                    raise StopAsyncIteration

                return event

            except asyncio.TimeoutError:
                # 超时后检查是否已结束且队列为空
                if self._finished:
                    raise StopAsyncIteration
                # 继续循环，等待下一个事件

    def _push(self, event: AgentEvent):
        """推送事件到迭代器"""
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            pass  # 忽略队列满的情况


class EventBuffer:
    """
    事件缓冲区

    管理事件存储和多订阅者分发。

    特点：
    - 支持多个并发订阅者
    - 每个订阅者独立获取事件
    - 支持事件终止条件
    - 线程安全
    """

    def __init__(self, terminate_on: Optional[AgentEventType] = None):
        """
        初始化事件缓冲区

        Args:
            terminate_on: 达到此事件类型时通知订阅者
        """
        self._events: List[AgentEvent] = []
        self._subscribers: Set[EventIterator] = set()
        self._terminate_on = terminate_on
        self._finished = False
        self._lock = threading.Lock()

    def subscribe(
        self,
        callback: Optional[Callable[[AgentEvent], None]] = None,
        terminate_on: Optional[AgentEventType] = None,
    ) -> EventIterator:
        """
        订阅事件

        Args:
            callback: 回调函数（可选）
            terminate_on: 终止事件类型

        Returns:
            EventIterator: 用于遍历事件的迭代器
        """
        iterator = EventIterator(self, terminate_on or self._terminate_on)

        # 将已存在的事件添加到迭代器队列
        with self._lock:
            for event in self._events:
                iterator._push(event)
            # 如果已经结束，标记迭代器
            if self._finished:
                iterator._finished = True

            # 添加迭代器到订阅者列表，以便接收新事件
            self._subscribers.add(iterator)

        if callback:
            # 注册回调
            self._subscribers.add(callback)
            # 返回包装的迭代器
            class CallbackIterator:
                def __init__(self, it, cb):
                    self._it = it
                    self._cb = cb

                def __aiter__(self):
                    return self

                async def __anext__(self):
                    event = await self._it.__anext__()
                    self._cb(event)
                    return event

            return CallbackIterator(iterator, callback)

        return iterator

    def push(self, event: AgentEvent):
        """
        推送事件到缓冲区

        Args:
            event: 要推送的事件
        """
        with self._lock:
            if self._finished:
                return

            self._events.append(event)

            # 通知所有订阅者
            for subscriber in list(self._subscribers):
                if isinstance(subscriber, EventIterator):
                    subscriber._push(event)

    def end(self):
        """结束事件流"""
        with self._lock:
            self._finished = True

            # 通知所有迭代器
            for subscriber in list(self._subscribers):
                if isinstance(subscriber, EventIterator):
                    subscriber._finished = True

    def get_all(self) -> List[AgentEvent]:
        """获取所有事件"""
        with self._lock:
            return list(self._events)

    def is_finished(self) -> bool:
        """检查是否已结束"""
        with self._lock:
            return self._finished

    def clear(self):
        """清空缓冲区"""
        with self._lock:
            self._events = []
            self._finished = False


class EventStream:
    """
    事件流管理器

    对外提供简洁的 API，内部管理 EventBuffer。

    用法示例：
        ```python
        stream = EventStream()

        # 订阅事件
        async for event in stream:
            print(event.type)

        # 推送事件
        stream.push(AgentEvent(type=AgentEventType.MESSAGE_START, ...))
        ```

    Attributes:
        _buffer: 内部事件缓冲区
    """

    def __init__(
        self,
        terminate_on: Optional[AgentEventType] = None,
    ):
        """
        初始化事件流

        Args:
            terminate_on: 达到此事件时终止迭代
        """
        self._buffer = EventBuffer(terminate_on)

    def __aiter__(self) -> AsyncGenerator[AgentEvent, None]:
        """
        异步迭代器入口

        Returns:
            异步生成器，产生 AgentEvent
        """
        return self._buffer.subscribe()

    def push(self, event: AgentEvent):
        """
        推送事件

        Args:
            event: 要推送的事件
        """
        self._buffer.push(event)

    def end(self):
        """结束事件流"""
        self._buffer.end()

    def get_all(self) -> List[AgentEvent]:
        """获取所有已发送的事件"""
        return self._buffer.get_all()

    def is_finished(self) -> bool:
        """检查是否已结束"""
        return self._buffer.is_finished()

    def subscribe(
        self,
        callback: Callable[[AgentEvent], None],
        terminate_on: Optional[AgentEventType] = None,
    ) -> Callable[[], None]:
        """
        使用回调函数订阅事件

        Args:
            callback: 事件回调函数
            terminate_on: 终止事件类型

        Returns:
            取消订阅的函数
        """
        iterator = self._buffer.subscribe(callback, terminate_on)

        def unsubscribe():
            if iterator in self._buffer._subscribers:
                self._buffer._subscribers.remove(iterator)

        return unsubscribe


# ═══════════════════════════════════════════════════════════════════════════
# 事件创建辅助函数
# ═══════════════════════════════════════════════════════════════════════════


def agent_start_event() -> AgentEvent:
    """创建 agent_start 事件"""
    return AgentEvent(type=AgentEventType.AGENT_START)


def agent_end_event(messages: List[Any]) -> AgentEvent:
    """创建 agent_end 事件"""
    return AgentEvent(type=AgentEventType.AGENT_END, messages=messages)


def turn_start_event() -> AgentEvent:
    """创建 turn_start 事件"""
    return AgentEvent(type=AgentEventType.TURN_START)


def turn_end_event(message: Any, tool_results: List[Any]) -> AgentEvent:
    """创建 turn_end 事件"""
    return AgentEvent(
        type=AgentEventType.TURN_END,
        message=message,
        tool_results=tool_results,
    )


def message_start_event(message: Any) -> AgentEvent:
    """创建 message_start 事件"""
    return AgentEvent(type=AgentEventType.MESSAGE_START, message=message)


def message_end_event(message: Any) -> AgentEvent:
    """创建 message_end 事件"""
    return AgentEvent(type=AgentEventType.MESSAGE_END, message=message)


def message_update_event(message: Any, assistant_event: Dict[str, Any]) -> AgentEvent:
    """创建 message_update 事件"""
    return AgentEvent(
        type=AgentEventType.MESSAGE_UPDATE,
        message=message,
    )


def tool_execution_start_event(tool_call_id: str, tool_name: str, args: Dict[str, Any]) -> AgentEvent:
    """创建 tool_execution_start 事件"""
    return AgentEvent(
        type=AgentEventType.TOOL_EXECUTION_START,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        args=args,
    )


def tool_execution_end_event(
    tool_call_id: str,
    tool_name: str,
    result: Dict[str, Any],
    is_error: bool,
) -> AgentEvent:
    """创建 tool_execution_end 事件"""
    return AgentEvent(
        type=AgentEventType.TOOL_EXECUTION_END,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        result=result,
        is_error=is_error,
    )


def tool_execution_update_event(
    tool_call_id: str,
    tool_name: str,
    args: Dict[str, Any],
    partial_result: Dict[str, Any],
) -> AgentEvent:
    """创建 tool_execution_update 事件"""
    return AgentEvent(
        type=AgentEventType.TOOL_EXECUTION_UPDATE,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        args=args,
        partial_result=partial_result,
    )
