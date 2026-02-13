# pi-mono-python

<p align="center">
  <strong>一个 Python 实现的 pi-mono Agent 框架</strong>
</p>

<p align="center">
  <a href="#快速开始">快速开始</a> •
  <a href="#核心概念">核心概念</a> •
  <a href="#示例">示例</a> •
  <a href="#文档">文档</a>
</p>

---

## 简介

pi-mono-python 是 [pi-mono](https://github.com/mariozechner/pi-mono) 的 Python 实现，专注于提供一个**最小化但可扩展**的 Agent 框架。

### 设计哲学

```
"Adapt pi to your workflows, not the other way around"
```

- **最小核心**：只提供基础功能
- **可扩展性**：通过工具、扩展、技能来定制
- **事件驱动**：Agent 与 UI 解耦
- **清晰边界**：`convertToLlm()` 作为消息转换边界

### 与其他框架的区别

| 特性 | pi-mono-python | 其他框架 |
|------|----------------|----------|
| 内置 MCP | ❌ 不内置 | 各种实现 |
| 内置 Sub-agents | ❌ 不内置 | 各种实现 |
| 权限弹窗 | ❌ 不内置 | 各种实现 |
| Plan mode | ❌ 不内置 | 各种实现 |
| 内置 To-dos | ❌ 不内置（会混淆模型） | 各种实现 |

我们相信**用户应该选择自己的工作流**，而不是被框架强制。

---

## 快速开始

### 安装

```bash
git clone https://github.com/yourusername/pi-mono-python
cd pi-mono-python
pip install -e .
```

### 基本使用

```python
import asyncio
from src import Agent, ReadTool, WriteTool

async def main():
    # 1. 创建 Agent
    agent = Agent()

    # 2. 配置系统提示词
    agent.set_system_prompt("You are a helpful coding assistant.")

    # 3. 注册工具
    agent.set_tools([
        ReadTool(),
        WriteTool(),
    ])

    # 4. 订阅事件
    agent.subscribe(lambda e: print(f"{e.type}: {e.message}"))

    # 5. 发送消息
    async for event in agent.prompt("Read the README.md file"):
        print(event.type)

asyncio.run(main())
```

---

## 核心概念

### 1. Agent Loop（代理循环）

Agent 的核心是一个**思考-行动-观察**循环：

```
用户消息 → LLM 调用 → [有工具调用？]
                     ├── 是 → 执行工具 → 工具结果 → 回到 LLM
                     └── 否 → 结束
```

### 2. 消息类型

```
AgentMessage[]
    │
    ├── UserMessage       # 用户消息
    ├── AssistantMessage  # AI 响应
    ├── ToolResultMessage # 工具结果
    └── CustomMessage     # 自定义消息
```

### 3. 工具系统

工具是 Agent 与外部世界交互的桥梁：

```python
from src import AgentTool, AgentToolResult, TextContent

class MyTool(AgentTool):
    def __init__(self):
        super().__init__(
            name="my_tool",
            description="Do something useful",
        )

    async def execute(self, tool_call_id, arguments, signal, on_update):
        # 执行工具逻辑
        return AgentToolResult(
            content=[TextContent(text="Result")],
            details={},
        )
```

### 4. 事件系统

Agent 通过事件与 UI 交互：

```python
AgentEvent
    ├── agent_start / agent_end      # Agent 生命周期
    ├── turn_start / turn_end        # 轮次
    ├── message_start / message_end  # 消息
    └── tool_execution_*            # 工具执行
```

### 5. 用户干预

**Steering**（按 Enter）：打断当前执行，立即注入新消息

**Follow-up**（按 Alt+Enter）：排队等待，Agent 完成后处理

---

## 示例

### 基础示例

```bash
python examples/basic.py
```

### 工具和 Steering 示例

```bash
python examples/steering_demo.py
```

### 创建自定义工具

```python
from src import AgentTool, AgentToolResult, TextContent

class WebSearchTool(AgentTool):
    """网络搜索工具"""

    def __init__(self):
        super().__init__(
            name="web_search",
            description="Search the web for information",
        )
        self.parameters = {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "max_results": {"type": "integer", "description": "Max results"},
            },
            "required": ["query"],
        }

    async def execute(self, tool_call_id, arguments, signal, on_update):
        # 实现搜索逻辑
        results = await self._search(arguments["query"])
        return AgentToolResult(
            content=[TextContent(text=results)],
            details={"count": len(results)},
        )
```

---

## 项目结构

```
pi-mono-python/
├── src/
│   ├── __init__.py          # 导出公共 API
│   ├── types.py             # 核心类型定义
│   ├── agent.py             # Agent 类
│   ├── agent_loop.py        # Agent 循环逻辑
│   ├── event_stream.py      # 事件流
│   ├── compaction.py        # 上下文压缩
│   └── tools/               # 内置工具
│       ├── __init__.py
│       ├── read.py          # 读取文件
│       ├── write.py         # 写入文件
│       ├── edit.py          # 编辑文件
│       ├── bash.py          # 执行命令
│       ├── glob.py          # 文件搜索
│       └── grep.py          # 文本搜索
├── examples/
│   ├── basic.py             # 基础示例
│   └── steering_demo.py     # 工具和 Steering 示例
├── tests/
├── README.md
├── requirements.txt
└── setup.py
```

---

## 文档

### Agent 类

```python
agent = Agent(
    system_prompt="You are a helpful assistant.",
    model=ModelInfo(provider="openai", model_id="gpt-4"),
    tools=[...],
    convert_to_llm=custom_convert_fn,
    transform_context=custom_transform_fn,
)

# 发送消息
async for event in agent.prompt("Hello"):
    print(event.type)

# 用户干预
agent.steer(message)       # 打断
agent.follow_up(message)  # 排队

# 控制
agent.abort()             # 取消
agent.reset()            # 重置
await agent.wait_for_idle()  # 等待完成
```

### 工具创建

```python
class MyTool(AgentTool):
    def __init__(self):
        super().__init__(
            name="my_tool",
            description="What this tool does",
            parameters={...},  # JSON Schema
        )

    async def execute(self, tool_call_id, arguments, signal, on_update):
        # 实现
        return AgentToolResult(content=[...], details={})
```

---

## 依赖

- Python 3.10+
- pydantic

---

## License

MIT License - see LICENSE 文件。

---

## 参考

- [pi-mono](https://github.com/mariozechner/pi-mono) - 原始项目
- [LangChain](https://python.langchain.com/) - Python AI 框架
- [OpenAI Assistants](https://platform.openai.com/docs/assistants) - OpenAI Assistant API
