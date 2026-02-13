"""
================================================================================
DeepSeek LLM Provider
================================================================================

本模块提供了 DeepSeek 的 LLM Provider 实现。

使用示例：
```python
from pimono.providers.deepseek import DeepSeekProvider

provider = DeepSeekProvider(
    api_key="your-api-key",
    model="deepseek-chat",
)

async for event in provider.stream(
    model=ModelInfo(provider="deepseek", model_id="deepseek-chat"),
    system_prompt="You are a helpful assistant.",
    messages=[...],
    tools=[...],
):
    print(event)
```

支持的模型：
- deepseek-chat
- deepseek-reasoner
================================================================================
"""

from __future__ import annotations

import asyncio
import json
from typing import (
    Any,
    AsyncGenerator,
    Dict,
    List,
    Optional,
)
from typing_extensions import TypedDict

from ..types import (
    Role,
    StopReason,
    ContentBlock,
    TextContent,
    ToolCallContent,
    ToolResultContent,
    BaseMessage,
    AssistantMessage,
    AgentTool,
    ModelInfo,
)
from ..agent_loop import LLMProvider


# ============================================================================
# DeepSeek API 类型定义
# ============================================================================


class DeepSeekMessage(TypedDict):
    """DeepSeek API 消息格式"""
    role: str
    content: str
    tool_calls: Optional[List[Dict[str, Any]]]


class DeepSeekChoice(TypedDict):
    """DeepSeek API 选择格式"""
    finish_reason: Optional[str]
    delta: Dict[str, Any]  # 注意：DeepSeek 使用 delta 而不是 message


class DeepSeekUsage(TypedDict):
    """DeepSeek API 使用统计"""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class DeepSeekResponse(TypedDict):
    """DeepSeek API 响应格式"""
    id: str
    object: str
    created: int
    model: str
    choices: List[DeepSeekChoice]
    usage: DeepSeekUsage
    system_fingerprint: str


# ============================================================================
# DeepSeek Provider
# ============================================================================


class DeepSeekProvider(LLMProvider):
    """
    DeepSeek LLM Provider

    实现了与 DeepSeek API 的集成。

    特点：
    - 支持流式响应
    - 支持工具调用
    - 自动处理速率限制
    - 错误重试机制

    环境变量：
    - DEEPSEEK_API_KEY: DeepSeek API 密钥
    """

    BASE_URL = "https://api.deepseek.com"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "deepseek-chat",
        base_url: Optional[str] = None,
        max_retries: int = 3,
        timeout: float = 60.0,
    ):
        """
        初始化 DeepSeek Provider

        Args:
            api_key: DeepSeek API 密钥（默认从环境变量读取）
            model: 模型名称
            base_url: API 基础 URL（用于代理或私有部署）
            max_retries: 最大重试次数
            timeout: 请求超时时间（秒）
        """
        import os
        import httpx

        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError(
                "DeepSeek API key is required. "
                "Set DEEPSEEK_API_KEY environment variable or pass api_key parameter."
            )

        self.model = model
        self.base_url = base_url or self.BASE_URL
        self.max_retries = max_retries
        self.timeout = timeout

        # 累积内容（用于流式响应）
        self._accumulated_content = ""

        # HTTP 客户端
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        """获取或创建 HTTP 客户端"""
        if self._client is None:
            import httpx
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    async def close(self):
        """关闭 HTTP 客户端"""
        if self._client:
            await self._client.aclose()
            self._client = None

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

        Args:
            model: 模型信息
            system_prompt: 系统提示词
            messages: 消息历史
            tools: 可用工具列表
            api_key: API 密钥（覆盖初始化时的密钥）
            reasoning: 思考配置（DeepSeek 特有）

        Yields:
            事件字典，包含：
            - type: 事件类型（"start", "done"）
            - partial: 部分消息（用于流式更新）
        """
        import httpx

        # 重置累积内容
        self._accumulated_content = ""

        # 转换消息格式
        llm_messages = self._convert_messages(messages, system_prompt)

        # 构建请求体
        body = {
            "model": model.model_id or self.model,
            "messages": llm_messages,
            "stream": True,
        }

        # 如果有工具，添加工具定义
        if tools:
            body["tools"] = self._convert_tools(tools)

        client = self._get_client()

        # 重试逻辑
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=body,
                ) as response:
                    if not response.is_success:
                        error_text = await response.text()
                        raise httpx.HTTPStatusError(
                            f"DeepSeek API error: {response.status_code}",
                            request=response.request,
                            response=response,
                        )

                    # 处理流式响应
                    async for line in response.aiter_lines():
                        if not line or line == "data: ":
                            continue

                        # 移除 "data: " 前缀
                        if line.startswith("data: "):
                            data = line[6:]
                        else:
                            data = line

                        # 跳过心跳
                        if data == "[DONE]":
                            # 发送最后的完成事件
                            if self._accumulated_content:
                                final_msg = AssistantMessage(
                                    role=Role.ASSISTANT,
                                    content=[TextContent(text=self._accumulated_content)],
                                    stop_reason=StopReason.STOP,
                                )
                                yield {"type": "done", "result": final_msg.model_dump()}
                            break

                        try:
                            chunk: DeepSeekResponse = json.loads(data)
                            event = self._parse_chunk(chunk)
                            if event:
                                yield event
                        except json.JSONDecodeError:
                            continue

                # 发送完成事件
                if self._accumulated_content:
                    final_msg = AssistantMessage(
                        role=Role.ASSISTANT,
                        content=[TextContent(text=self._accumulated_content)],
                        stop_reason=StopReason.STOP,
                    )
                    yield {"type": "done", "result": final_msg.model_dump()}

                return

            except (httpx.RequestError, httpx.HTTPStatusError) as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait_time = (attempt + 1) * 2  # 指数退避
                    await asyncio.sleep(wait_time)
                    continue
                raise

        if last_error:
            raise last_error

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
            响应结果字典
        """
        import httpx

        # 转换消息格式
        llm_messages = self._convert_messages(messages, system_prompt)

        # 构建请求体
        body = {
            "model": model.model_id or self.model,
            "messages": llm_messages,
        }

        # 如果有工具，添加工具定义
        if tools:
            body["tools"] = self._convert_tools(tools)

        client = self._get_client()

        try:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                json=body,
            )
            response.raise_for_status()
            return response.json()
        except httpx.RequestError as e:
            raise RuntimeError(f"DeepSeek API error: {e}")

    # ============================================================================
    # 消息转换
    # ============================================================================

    def _convert_messages(
        self,
        messages: List[BaseMessage],
        system_prompt: str,
    ) -> List[Dict[str, Any]]:
        """
        将 pi-mono 消息转换为 DeepSeek API 格式

        Args:
            messages: pi-mono 消息列表
            system_prompt: 系统提示词

        Returns:
            DeepSeek API 消息列表
        """
        result: List[Dict[str, Any]] = []

        # 添加系统提示词
        if system_prompt:
            result.append({
                "role": "system",
                "content": system_prompt,
            })

        # 转换消息
        for msg in messages:
            if msg.role == Role.USER:
                # 用户消息
                content = self._extract_text_content(msg.content)
                result.append({
                    "role": "user",
                    "content": content,
                })

            elif msg.role == Role.ASSISTANT:
                # 助手消息
                item: Dict[str, Any] = {
                    "role": "assistant",
                    "content": self._extract_text_content(msg.content),
                }

                # 添加工具调用
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ]

                result.append(item)

            elif msg.role == Role.TOOL_RESULT:
                # 工具结果消息
                result.append({
                    "role": "tool",
                    "content": self._extract_text_content(msg.content),
                    "tool_call_id": getattr(msg, "tool_call_id", ""),
                })

        return result

    def _extract_text_content(self, content: List[ContentBlock]) -> str:
        """从内容块中提取文本"""
        parts = []
        for block in content:
            if block.type == "text":
                parts.append(block.text)
            elif block.type == "image_url" and hasattr(block, "url"):
                parts.append(f"![image]({block.url})")
        return "\n".join(parts)

    def _convert_tools(self, tools: List[AgentTool]) -> List[Dict[str, Any]]:
        """
        将工具转换为 DeepSeek API 格式

        Args:
            tools: pi-mono 工具列表

        Returns:
            DeepSeek 工具定义列表
        """
        result = []

        for tool in tools:
            # 获取工具参数
            params = {}
            if tool.parameters:
                params = {
                    "type": "object",
                    "properties": {},
                    "required": [],
                }
                for name, prop in tool.parameters.properties.items():
                    params["properties"][name] = {
                        "type": prop.type,
                        "description": prop.description,
                    }
                if tool.parameters.required:
                    params["required"] = tool.parameters.required

            result.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": params,
                },
            })

        return result

    # ============================================================================
    # 响应解析
    # ============================================================================

    def _parse_chunk(self, chunk: DeepSeekResponse) -> Optional[Dict[str, Any]]:
        """
        解析流式响应块

        Args:
            chunk: DeepSeek 响应块

        Returns:
            事件字典，如果应该跳过则返回 None
        """
        choices = chunk.get("choices", [])
        if not choices:
            return None

        choice = choices[0]

        # DeepSeek 使用 delta 而不是 message
        delta = choice.get("delta", {})
        finish_reason = choice.get("finish_reason")

        # 累积内容
        delta_content = delta.get("content", "")
        self._accumulated_content += delta_content

        # 检查是否是角色设置消息（空内容）
        if delta.get("role") == "assistant" and not delta_content:
            return None

        # 构建助手消息
        assistant_msg = AssistantMessage(
            role=Role.ASSISTANT,
            content=[TextContent(text=self._accumulated_content)],
            stop_reason=self._convert_stop_reason(finish_reason),
        )

        # 解析工具调用
        tool_calls = delta.get("tool_calls", [])
        if tool_calls:
            assistant_msg.tool_calls = [
                ToolCallContent(
                    id=tc.get("id", ""),
                    name=tc.get("function", {}).get("name", ""),
                    arguments=json.loads(tc.get("function", {}).get("arguments", "{}")),
                )
                for tc in tool_calls
            ]

        # 如果是最后一个块，发送 done 事件
        if finish_reason is not None:
            self._accumulated_content = ""
            return {
                "type": "done",
                "result": assistant_msg.model_dump(),
            }

        return {
            "type": "start",
            "partial": assistant_msg.model_dump(),
        }

    def _convert_stop_reason(self, reason: Optional[str]) -> StopReason:
        """
        转换停止原因

        Args:
            reason: DeepSeek 停止原因

        Returns:
            pi-mono 停止原因
        """
        if reason is None:
            return StopReason.STOP

        reason_map = {
            "stop": StopReason.STOP,
            "length": StopReason.LENGTH,
            "tool_calls": StopReason.TOOL_CALLS,
            "content_filter": StopReason.CONTENT_FILTER,
        }

        return reason_map.get(reason, StopReason.STOP)


# ============================================================================
# 便捷函数
# ============================================================================


def create_deepseek_provider(
    api_key: Optional[str] = None,
    model: str = "deepseek-chat",
    **kwargs,
) -> DeepSeekProvider:
    """
    创建 DeepSeek Provider 的便捷函数

    Args:
        api_key: API 密钥
        model: 模型名称
        **kwargs: 其他 DeepSeekProvider 参数

    Returns:
        DeepSeekProvider 实例
    """
    return DeepSeekProvider(
        api_key=api_key,
        model=model,
        **kwargs,
    )
