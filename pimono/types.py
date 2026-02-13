"""
================================================================================
核心类型定义
================================================================================

本模块定义了 pi-mono Agent 的核心数据结构。使用 Pydantic 提供：
- 自动字段验证
- 清晰的字段文档
- 易于理解的 API

核心概念：
1. Message（消息）：LLM 通信的基本单位
2. Tool（工具）：Agent 可以调用的外部函数
3. AgentEvent（事件）：Agent 运行过程中发出的状态变化
4. AgentContext（上下文）：Agent 的运行时状态
================================================================================
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Generic,
    List,
    Optional,
    TypeVar,
    Union,
    Awaitable,
    AsyncGenerator,
    Literal,
    get_type_hints,
)
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic.types import DirectoryPath, FilePath


# ═══════════════════════════════════════════════════════════════════════════
# 基础类型
# ═══════════════════════════════════════════════════════════════════════════


class Role(str, Enum):
    """
    消息角色枚举

    对应 LLM API 的标准角色体系：
    - user: 用户发送的消息
    - assistant: AI 的响应（可能包含 tool_calls）
    - tool_result: 工具执行结果
    """
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_RESULT = "toolResult"


class StopReason(str, Enum):
    """
    停止原因枚举

    表示 LLM 停止生成的原因：
    - stop: 正常结束，AI 认为任务完成
    - tool_calls: AI 需要调用工具
    - length: 达到最大 token 限制
    - error: 发生错误
    - aborted: 被用户取消
    - content_filter: 内容过滤
    """
    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    ERROR = "error"
    ABORTED = "aborted"
    CONTENT_FILTER = "content_filter"


class ContentType(str, Enum):
    """
    内容块类型枚举

    消息内容由多种类型的内容块组成：
    - text: 纯文本
    - image: 图片（URL 或 base64）
    - tool_call: 工具调用请求
    - tool_result: 工具执行结果引用
    - thinking: 思考过程（用于 reasoning models）
    """
    TEXT = "text"
    IMAGE = "image"
    TOOL_CALL = "toolCall"
    TOOL_RESULT = "toolResult"
    THINKING = "thinking"


# ═══════════════════════════════════════════════════════════════════════════
# 内容块（Content Blocks）
# ═══════════════════════════════════════════════════════════════════════════


class TextContent(BaseModel):
    """
    文本内容块

    Attributes:
        text: 文本内容
    """
    type: Literal["text"] = "text"
    text: str = ""


class ImageContent(BaseModel):
    """
    图片内容块

    支持两种图片格式：
    - URL: 远程图片链接
    - base64: base64 编码的图片数据

    Attributes:
        url: 图片 URL 或 base64 数据
    """
    type: Literal["image"] = "image"
    url: str = ""


class ToolCallContent(BaseModel):
    """
    工具调用内容块

    当 LLM 需要调用工具时，会返回这个内容块。

    Attributes:
        id: 工具调用 ID，用于关联结果
        name: 工具名称
        arguments: 工具参数（JSON 对象）
    """
    type: Literal["toolCall"] = "toolCall"
    id: str = ""
    name: str = ""
    arguments: Dict[str, Any] = Field(default_factory=dict)


class ToolResultContent(BaseModel):
    """
    工具结果内容块

    引用已执行的工具结果。

    Attributes:
        tool_call_id: 对应的工具调用 ID
        content: 结果内容
    """
    type: Literal["toolResult"] = "toolResult"
    tool_call_id: str = ""
    content: List[Union[TextContent, ImageContent]] = Field(default_factory=list)


class ThinkingContent(BaseModel):
    """
    思考内容块

    用于 reasoning models，显示 AI 的思考过程。

    Attributes:
        thinking: 思考内容
    """
    type: Literal["thinking"] = "thinking"
    thinking: str = ""


# 联合类型：所有可能的内容块
ContentBlock = Union[
    TextContent,
    ImageContent,
    ToolCallContent,
    ToolResultContent,
    ThinkingContent,
]


# ═══════════════════════════════════════════════════════════════════════════
# 消息类型
# ═══════════════════════════════════════════════════════════════════════════


class TokenUsage(BaseModel):
    """
    Token 使用统计

    Attributes:
        input_tokens: 输入 token 数
        output_tokens: 输出 token 数
        cache_read_tokens: 缓存读取 token 数
        cache_write_tokens: 缓存写入 token 数
    """
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class ToolCallResult(BaseModel):
    """
    工具调用结果（用于 assistant 消息中记录已完成的调用）

    Attributes:
        id: 调用 ID
        name: 工具名称
        result: 执行结果
    """
    id: str = ""
    name: str = ""
    result: str = ""


class BaseMessage(BaseModel):
    """
    基础消息模型

    所有消息类型的基类，包含共同字段。

    Attributes:
        role: 消息角色
        content: 消息内容（内容块列表）
        timestamp: 消息时间戳
    """
    role: Role
    content: List[ContentBlock] = Field(default_factory=list)
    timestamp: Optional[int] = None


class UserMessage(BaseMessage):
    """
    用户消息

    Attributes:
        role: 固定为 "user"
        content: 用户输入的内容
        attachments: 附件列表（图片等）
    """
    role: Role = Role.USER
    attachments: List[ImageContent] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def build_content(cls, values):
        """自动将 attachments 添加到 content"""
        content = values.get("content", [])
        attachments = values.get("attachments", [])

        # 合并 content 和 attachments
        if attachments:
            content = list(content) + attachments
            values["content"] = content

        return values


class AssistantMessage(BaseMessage):
    """
    AI 助手消息

    Attributes:
        role: 固定为 "assistant"
        content: AI 响应的内容（可能包含 tool_calls）
        stop_reason: 停止原因
        tool_calls: 待执行的工具调用列表
        tool_results: 已完成的工具调用结果
        usage: token 使用统计
    """
    role: Role = Role.ASSISTANT
    stop_reason: Optional[StopReason] = None
    tool_calls: List[ToolCallContent] = Field(default_factory=list)
    tool_results: List[ToolCallResult] = Field(default_factory=list)
    usage: Optional[TokenUsage] = None

    @property
    def has_tool_calls(self) -> bool:
        """检查是否有待执行的工具调用"""
        return len(self.tool_calls) > 0


class ToolResultMessage(BaseMessage):
    """
    工具执行结果消息

    Attributes:
        role: 固定为 "toolResult"
        tool_call_id: 对应的工具调用 ID
        tool_name: 工具名称
        content: 执行结果内容
        is_error: 是否执行出错
    """
    role: Role = Role.TOOL_RESULT
    tool_call_id: str = ""
    tool_name: str = ""
    is_error: bool = False

    @model_validator(mode="before")
    @classmethod
    def build_content(cls, values):
        """从 result 或 content 字段构建 content"""
        content = values.get("content", [])
        result = values.get("result", "")

        if result and not content:
            values["content"] = [TextContent(text=str(result))]
        elif isinstance(result, str) and result:
            values["content"] = [TextContent(text=result)]

        return values


# 联合类型：所有标准消息
StandardMessage = Union[UserMessage, AssistantMessage, ToolResultMessage]


# ═══════════════════════════════════════════════════════════════════════════
# 自定义消息类型（扩展点）
# ═══════════════════════════════════════════════════════════════════════════


class BashExecutionMessage(BaseMessage):
    """
    Bash 命令执行消息

    用于记录用户执行的 bash 命令及其输出。
    在 LLM 视角中，这被视为用户消息（user role）。

    Attributes:
        command: 执行的命令
        output: 命令输出
    """
    role: Role = Role.USER
    command: str = ""
    output: str = ""

    @model_validator(mode="before")
    @classmethod
    def build_content(cls, values):
        """构建显示内容"""
        command = values.get("command", "")
        output = values.get("output", "")
        values["content"] = [TextContent(text=f"$ {command}\n\n{output}")]
        return values


class CustomMessage(BaseMessage):
    """
    自定义消息基类

    应用可以通过继承此类定义自己的消息类型。
    例如：artifact（UI 工件）、notification（通知）等。

    Attributes:
        custom_type: 自定义类型标识符
        details: 额外详情
    """
    role: Role = Role.USER
    custom_type: str = ""
    details: Dict[str, Any] = Field(default_factory=dict)


class BranchSummaryMessage(BaseMessage):
    """
    分支摘要消息

    当会话分支时，生成摘要消息记录分支点信息。

    Attributes:
        from_id: 来源会话 ID
        summary: 分支摘要内容
    """
    role: Role = Role.USER
    from_id: str = ""
    summary: str = ""

    @model_validator(mode="before")
    @classmethod
    def build_content(cls, values):
        """构建显示内容"""
        summary = values.get("summary", "")
        values["content"] = [TextContent(text=summary)]
        return values


class CompactionSummaryMessage(BaseMessage):
    """
    上下文压缩摘要消息

    当会话过长触发压缩时，生成摘要消息记录历史概要。

    Attributes:
        tokens_before: 压缩前的 token 数
        summary: 历史摘要内容
    """
    role: Role = Role.USER
    tokens_before: int = 0
    summary: str = ""

    @model_validator(mode="before")
    @classmethod
    def build_content(cls, values):
        """构建显示内容"""
        summary = values.get("summary", "")
        tokens_before = values.get("tokens_before", 0)
        text = f"[Compacted {tokens_before} tokens]\n\n{summary}"
        values["content"] = [TextContent(text=text)]
        return values


# ═══════════════════════════════════════════════════════════════════════════
# 工具相关类型
# ═══════════════════════════════════════════════════════════════════════════


class ToolParameter:
    """
    工具参数定义

    Attributes:
        type: 参数类型（string, number, integer, boolean, array, object）
        description: 参数描述
        enum: 可选枚举值
        properties: 对象类型的子属性
        required: 是否必填
    """
    def __init__(
        self,
        type: str = "string",
        description: str = "",
        enum: Optional[List[str]] = None,
        properties: Optional[Dict[str, "ToolParameter"]] = None,
        required: Optional[List[str]] = None,
    ):
        self.type = type
        self.description = description
        self.enum = enum
        self.properties = properties
        self.required = required


class ToolParameters:
    """
    工具参数模式

    使用 JSON Schema 风格的参数定义。

    Attributes:
        type: 固定为 "object"
        properties: 参数属性映射
        required: 必填参数列表
    """
    def __init__(
        self,
        type: str = "object",
        properties: Optional[Dict[str, ToolParameter]] = None,
        required: Optional[List[str]] = None,
    ):
        self.type = type
        self.properties = properties or {}
        self.required = required


class Tool:
    """
    工具定义基类

    所有工具的基类。工具是 Agent 与外部世界交互的桥梁。

    Attributes:
        name: 工具名称（唯一标识符）
        description: 工具功能描述（LLM 通过此了解工具用途）
        parameters: 参数模式定义
    """
    def __init__(
        self,
        name: str,
        description: str = "",
        parameters: Optional[ToolParameters] = None,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters

    @property
    def has_parameters(self) -> bool:
        """检查是否有参数定义"""
        return self.parameters is not None and bool(self.parameters.properties)

    def get_parameter_names(self) -> List[str]:
        """获取所有参数名称"""
        if self.parameters and self.parameters.properties:
            return list(self.parameters.properties.keys())
        return []

    def get_required_parameters(self) -> List[str]:
        """获取必填参数名称"""
        if self.parameters and self.parameters.required:
            return self.parameters.required
        return []

    def _validate_arguments(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """验证和清理参数"""
        if not self.parameters:
            return arguments

        validated = {}
        properties = self.parameters.properties or {}
        required = self.parameters.required or []

        for param_name in required:
            if param_name not in arguments:
                raise ValueError(f"Missing required parameter: {param_name}")
            validated[param_name] = arguments.get(param_name)

        for key, value in arguments.items():
            if key in properties:
                param = properties[key]
                validated[key] = self._validate_value(value, param)
            else:
                validated[key] = value

        return validated

    def _validate_value(self, value: Any, param: ToolParameter) -> Any:
        """验证单个参数值"""
        expected_type = param.type

        if expected_type == "string" and not isinstance(value, str):
            return str(value) if value is not None else ""
        elif expected_type == "number":
            return float(value) if value is not None else 0
        elif expected_type == "integer":
            return int(value) if value is not None else 0
        elif expected_type == "boolean":
            return bool(value)
        elif expected_type == "array":
            return list(value) if value is not None else []
        elif expected_type == "object":
            return dict(value) if value is not None else {}

        return value


class AgentToolResult(BaseModel):
    """
    工具执行结果

    Attributes:
        content: 返回的内容块列表
        details: 额外详情（用于 UI 显示或日志）
        is_error: 是否执行出错
    """
    content: List[ContentBlock] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False

    def __init__(self, content=None, details=None, is_error=False):
        super().__init__(
            content=content or [],
            details=details or {},
            is_error=is_error,
        )


class AgentTool(Tool):
    """
    Agent 可用工具

    扩展了基础 Tool，增加了执行能力。

    Attributes:
        label: UI 显示标签（可不同于 name）
        strict_parameters: 是否严格验证参数
    """
    def __init__(
        self,
        name: str,
        description: str = "",
        parameters: Optional[ToolParameters] = None,
        label: str = "",
        strict_parameters: bool = True,
    ):
        super().__init__(name, description, parameters)
        self.label = label or name
        self.strict_parameters = strict_parameters

    @property
    def display_name(self) -> str:
        """获取显示名称"""
        return self.label

    async def execute(
        self,
        tool_call_id: str,
        arguments: Dict[str, Any],
        signal: Optional[Any] = None,
        on_update: Optional[Callable] = None,
    ) -> AgentToolResult:
        """
        执行工具

        子类必须重写此方法实现具体功能。

        Args:
            tool_call_id: 工具调用 ID
            arguments: 工具参数
            signal: 取消信号
            on_update: 进度回调

        Returns:
            AgentToolResult: 执行结果
        """
        raise NotImplementedError(f"Tool {self.name} must implement execute()")


# ═══════════════════════════════════════════════════════════════════════════
# 事件系统
# ═══════════════════════════════════════════════════════════════════════════


class AgentEventType(str, Enum):
    """
    Agent 事件类型枚举

    事件表示 Agent 运行过程中的状态变化。
    UI 可以订阅这些事件来实时展示 Agent 状态。
    """
    AGENT_START = "agent_start"           # Agent 开始运行
    AGENT_END = "agent_end"               # Agent 结束运行
    TURN_START = "turn_start"             # 一轮开始（LLM 响应 + 工具调用）
    TURN_END = "turn_end"                 # 一轮结束
    MESSAGE_START = "message_start"       # 消息开始
    MESSAGE_UPDATE = "message_update"     # 消息更新（流式）
    MESSAGE_END = "message_end"           # 消息结束
    TOOL_EXECUTION_START = "tool_execution_start"  # 工具执行开始
    TOOL_EXECUTION_UPDATE = "tool_execution_update"  # 工具执行进度
    TOOL_EXECUTION_END = "tool_execution_end"  # 工具执行结束


class AgentEvent(BaseModel):
    """
    Agent 事件

    Attributes:
        type: 事件类型
        message: 相关消息（消息开始/更新/结束时）
        tool_call_id: 工具调用 ID（工具事件时）
        tool_name: 工具名称
        args: 工具参数
        partial_result: 部分结果（流式）
        result: 最终结果
        is_error: 是否错误
        tool_results: 工具结果列表（turn_end 时）
        messages: 所有消息列表（agent_end 时）
    """
    type: AgentEventType
    message: Optional[BaseMessage] = None
    tool_call_id: str = ""
    tool_name: str = ""
    args: Dict[str, Any] = Field(default_factory=dict)
    partial_result: Optional[AgentToolResult] = None
    result: Optional[AgentToolResult] = None
    is_error: bool = False
    tool_results: List[ToolResultMessage] = Field(default_factory=list)
    messages: List[BaseMessage] = Field(default_factory=list)


# ═══════════════════════════════════════════════════════════════════════════
# Agent 配置和状态
# ═══════════════════════════════════════════════════════════════════════════


class ModelInfo(BaseModel):
    """
    模型信息

    Attributes:
        provider: 模型提供商（openai, anthropic, google 等）
        model_id: 模型 ID（如 gpt-4, claude-3-opus 等）
        context_window: 上下文窗口大小
    """
    provider: str = ""
    model_id: str = ""
    context_window: int = 128_000
    max_output_tokens: Optional[int] = None


class AgentState(BaseModel):
    """
    Agent 运行状态

    Attributes:
        system_prompt: 系统提示词
        model: 当前使用的模型
        tools: 已注册的工具列表
        messages: 消息历史
        is_streaming: 是否正在流式响应
        stream_message: 当前流式消息
        pending_tool_calls: 待完成的工具调用 ID 集合
        error: 错误信息
    """
    system_prompt: str = ""
    model: Optional[ModelInfo] = None
    tools: List[Any] = Field(default_factory=list)  # AgentTool 会导致循环依赖
    messages: List[BaseMessage] = Field(default_factory=list)
    is_streaming: bool = False
    stream_message: Optional[BaseMessage] = None
    pending_tool_calls: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class AgentContext(BaseModel):
    """
    Agent 上下文

    传递给 Agent Loop 的运行时上下文。

    Attributes:
        system_prompt: 系统提示词
        messages: 消息历史
        tools: 可用工具列表
    """
    system_prompt: str = ""
    messages: List[BaseMessage] = Field(default_factory=list)
    tools: List[Any] = Field(default_factory=list)  # AgentTool 会导致循环依赖


class ConvertToLlmCallable(BaseModel):
    """
    convertToLlm 函数类型

    将 AgentMessage[] 转换为 LLM API 兼容的 Message[]。
    这是 Agent 与 LLM 之间的"边界"——AgentMessage 可以包含自定义类型，
    但 LLM API 只理解标准的 user/assistant/toolResult。
    """
    func: Callable = Field(exclude=True)

    async def __call__(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        """执行转换"""
        return self.func(messages)


class TransformContextCallable(BaseModel):
    """
    transformContext 函数类型

    可选的上下文转换函数。
    用于上下文压缩、注入外部信息等。
    """
    func: Optional[Callable] = Field(exclude=True, default=None)

    async def __call__(self, messages: List[BaseMessage], signal: Optional[Any] = None) -> List[BaseMessage]:
        """执行转换"""
        if self.func:
            return await self.func(messages, signal)
        return messages


class AgentLoopConfig(BaseModel):
    """
    Agent Loop 配置

    Attributes:
        model: LLM 模型信息
        convert_to_llm: 消息转换函数（必需）
        transform_context: 上下文转换函数（可选）
        get_steering_messages: 获取 steering 消息的回调
        get_follow_up_messages: 获取 follow-up 消息的回调
        api_key: API 密钥
        reasoning: 思考级别（用于 reasoning models）
    """
    model: ModelInfo
    convert_to_llm: ConvertToLlmCallable
    transform_context: Optional[TransformContextCallable] = None
    get_steering_messages: Optional[Callable[[], Awaitable[List[BaseMessage]]]] = None
    get_follow_up_messages: Optional[Callable[[], Awaitable[List[BaseMessage]]]] = None
    api_key: Optional[str] = None
    reasoning: Optional[str] = None

    @model_validator(mode='before')
    @classmethod
    def validate_convert_to_llm(cls, data):
        """将原始可调用对象转换为 ConvertToLlmCallable"""
        if isinstance(data, dict):
            if 'convert_to_llm' in data:
                conv = data['convert_to_llm']
                if callable(conv) and not isinstance(conv, ConvertToLlmCallable):
                    data['convert_to_llm'] = ConvertToLlmCallable(func=conv)
            if 'transform_context' in data:
                ctx = data['transform_context']
                if callable(ctx) and not isinstance(ctx, TransformContextCallable):
                    data['transform_context'] = TransformContextCallable(func=ctx)
        return data


class ThinkingLevel(str, Enum):
    """
    思考级别

    用于支持思考能力的模型（如 OpenAI o1/o3 系列）。

    Attributes:
        off: 不使用思考
        minimal: 最少思考
        low: 低思考
        medium: 中等思考
        high: 高思考
        xhigh: 最高思考（仅部分模型支持）
    """
    OFF = "off"
    MINIMAL = "minimal"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"


class SteeringMode(str, Enum):
    """
    Steering 模式

    控制 steering 消息如何注入：
    - one_at_a_time: 每次处理一条
    - all: 一次性处理所有
    """
    ONE_AT_A_TIME = "one-at-a-time"
    ALL = "all"


class FollowUpMode(str, Enum):
    """
    Follow-up 模式

    控制 follow-up 消息如何处理：
    - one_at_a_time: 每次处理一条
    - all: 一次性处理所有
    """
    ONE_AT_A_TIME = "one-at-a-time"
    ALL = "all"


# ═══════════════════════════════════════════════════════════════════════════
# 工具结果类型
# ═══════════════════════════════════════════════════════════════════════════


class BashResult(BaseModel):
    """
    Bash 命令执行结果

    Attributes:
        command: 执行的命令
        exit_code: 退出码
        stdout: 标准输出
        stderr: 标准错误
        duration_ms: 执行耗时（毫秒）
    """
    command: str = ""
    exit_code: int = 0
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0


class ReadFileResult(BaseModel):
    """
    读取文件结果

    Attributes:
        path: 文件路径
        content: 文件内容
        size: 文件大小（字节）
        encoding: 编码格式
    """
    path: str = ""
    content: str = ""
    size: int = 0
    encoding: str = "utf-8"


class WriteFileResult(BaseModel):
    """
    写入文件结果

    Attributes:
        path: 文件路径
        bytes_written: 写入字节数
        created: 是否新建文件
    """
    path: str = ""
    bytes_written: int = 0
    created: bool = False


class EditFileResult(BaseModel):
    """
    编辑文件结果

    Attributes:
        path: 文件路径
        bytes_changed: 改变的字节数
        lines_changed: 改变的行数
    """
    path: str = ""
    bytes_changed: int = 0
    lines_changed: int = 0


class GlobResult(BaseModel):
    """
    文件搜索结果

    Attributes:
        pattern: 搜索模式
        paths: 匹配的文件路径列表
        count: 匹配数量
    """
    pattern: str = ""
    paths: List[str] = Field(default_factory=list)
    count: int = 0


class GrepResult(BaseModel):
    """
    文本搜索结果

    Attributes:
        pattern: 搜索模式
        paths: 包含匹配的文件路径列表
        matches: 匹配详情列表
        total_matches: 总匹配数
    """
    pattern: str = ""
    paths: List[str] = Field(default_factory=list)
    matches: List[Dict[str, Any]] = Field(default_factory=list)
    total_matches: int = 0
