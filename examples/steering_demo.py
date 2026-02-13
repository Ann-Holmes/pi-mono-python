"""
================================================================================
工具和 Steering 示例
================================================================================

本示例展示了：
1. 工具的定义和使用
2. Steering（用户打断）机制
3. Follow-up（排队消息）机制
4. 事件处理
================================================================================
"""

import asyncio
import sys
import threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pimono import (
    Agent,
    AgentEvent,
    AgentEventType,
    UserMessage,
    TextContent,
    AgentTool,
    AgentToolResult,
)


# ═══════════════════════════════════════════════════════════════════════════
# 自定义工具示例
# ═══════════════════════════════════════════════════════════════════════════


class CalculatorTool(AgentTool):
    """
    计算器工具

    演示如何创建自定义工具。
    """

    def __init__(self):
        super().__init__(
            name="calculate",
            description="Perform mathematical calculations",
            label="Calculator",
        )
        self.parameters = None  # 无参数

    async def execute(
        self,
        tool_call_id: str,
        arguments: dict,
        signal: None = None,
        on_update=None,
    ) -> AgentToolResult:
        """
        执行计算

        这里是一个简单的示例，实际中可以从 arguments 获取表达式。
        """
        # 模拟计算
        return AgentToolResult(
            content=[TextContent(text="Calculator ready. Use 'calculate <expression>' to compute.")],
            details={"status": "ready"},
        )


class RandomNumberTool(AgentTool):
    """
    随机数工具

    演示如何创建带参数的工具。
    """

    def __init__(self):
        super().__init__(
            name="random",
            description="Generate a random number",
            label="Random Number",
        )
        self.parameters = {
            "type": "object",
            "properties": {
                "min": {
                    "type": "integer",
                    "description": "Minimum value (default: 1)",
                },
                "max": {
                    "type": "integer",
                    "description": "Maximum value (default: 100)",
                },
            },
        }

    async def execute(
        self,
        tool_call_id: str,
        arguments: dict,
        signal=None,
        on_update=None,
    ) -> AgentToolResult:
        """
        生成随机数
        """
        import random

        min_val = arguments.get("min", 1)
        max_val = arguments.get("max", 100)

        if min_val > max_val:
            return AgentToolResult(
                content=[TextContent(text=f"Error: min ({min_val}) > max ({max_val})")],
                details={"error": "Invalid range"},
                is_error=True,
            )

        result = random.randint(min_val, max_val)

        return AgentToolResult(
            content=[TextContent(text=f"Random number: {result}")],
            details={"result": result, "range": f"{min_val}-{max_val}"},
        )


# ═══════════════════════════════════════════════════════════════════════════
# 事件处理器
# ═══════════════════════════════════════════════════════════════════════════


class EventPrinter:
    """
    事件打印器

    用于美化输出事件。
    """

    def __init__(self):
        self.indent = 0

    def print(self, event: AgentEvent):
        """打印事件"""
        emoji = self._get_emoji(event.type)
        indent = "  " * self.indent

        print(f"{indent}{emoji} {event.type.value}")

        # 打印消息内容
        if event.message:
            for block in event.message.content:
                if hasattr(block, "text") and block.text.strip():
                    lines = block.text.strip().split("\n")
                    for line in lines[:5]:  # 限制显示行数
                        print(f"{indent}  {line}")
                    if len(lines) > 5:
                        print(f"{indent}  ...")

        # 打印工具调用信息
        if event.type == AgentEventType.TOOL_EXECUTION_START:
            print(f"{indent}  🔧 Tool: {event.tool_name}")
            if event.args:
                print(f"{indent}  📋 Args: {event.args}")

        # 打印工具结果
        if event.type == AgentEventType.TOOL_EXECUTION_END:
            if event.is_error:
                print(f"{indent}  ❌ Error: {event.result}")
            else:
                print(f"{indent}  ✅ Success")

    def _get_emoji(self, event_type: AgentEventType) -> str:
        """获取事件对应的 emoji"""
        mapping = {
            AgentEventType.AGENT_START: "🤖",
            AgentEventType.AGENT_END: "✅",
            AgentEventType.TURN_START: "🔄",
            AgentEventType.TURN_END: "🔚",
            AgentEventType.MESSAGE_START: "📝",
            AgentEventType.MESSAGE_END: "📄",
            AgentEventType.MESSAGE_UPDATE: "📝",
            AgentEventType.TOOL_EXECUTION_START: "🔧",
            AgentEventType.TOOL_EXECUTION_END: "🔨",
            AgentEventType.TOOL_EXECUTION_UPDATE: "⏳",
        }
        return mapping.get(event_type, "📌")


# ═══════════════════════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════════════════════


async def demo_basic_usage():
    """演示基本用法"""
    print("=" * 60)
    print("pi-mono-python 工具示例")
    print("=" * 60)
    print()

    # 创建 Agent
    agent = Agent()
    agent.set_system_prompt("You are a helpful assistant with access to tools.")
    agent.set_tools([
        CalculatorTool(),
        RandomNumberTool(),
    ])

    printer = EventPrinter()
    agent.subscribe(printer.print)

    # 基本使用
    print(">>> 发送消息: 'Generate a random number between 1 and 50'")
    print()
    async for event in agent.prompt("Generate a random number between 1 and 50"):
        pass

    print()
    print("-" * 60)
    print()


async def demo_steering():
    """演示 Steering 机制"""
    print("=" * 60)
    print("pi-mono-python Steering 示例")
    print("=" * 60)
    print()
    print("Steering 机制：")
    print("- 用户可以随时打断 Agent 的执行")
    print("- 按 Enter 键添加 steering 消息")
    print("- 当前工具执行完后，剩余工具被跳过")
    print("- Agent 立即响应新的 steering 消息")
    print()

    # 创建 Agent
    agent = Agent()
    agent.set_system_prompt("You are a coding assistant.")
    agent.set_tools([RandomNumberTool()])

    printer = EventPrinter()
    agent.subscribe(printer.print)

    # 模拟用户交互 - 第一个请求
    print(">>> 发送消息: 'Generate 5 random numbers'")
    print()

    # 注意：由于 prompt() 是异步生成器，不能用 create_task()
    # 在实际应用中，需要在一个单独的协程中迭代生成器
    # 这里演示基本流程

    async def run_with_steering():
        """运行请求，可以被 steering 打断"""
        task = asyncio.create_task(_iterate_prompt(agent, "Generate 5 random numbers between 1 and 10"))

        # 等待一段时间后，打断
        await asyncio.sleep(0.5)

        print()
        print(">>> [用户打断] 添加 steering 消息")
        print()

        # 添加 steering 消息
        agent.steer(UserMessage(
            content=[TextContent(text="Actually, just generate one number between 1 and 1000.")],
        ))

        await task

    async def _iterate_prompt(agent, message):
        """迭代 prompt 生成器"""
        async for event in agent.prompt(message):
            pass

    await run_with_steering()

    print()
    print("-" * 60)
    print()


async def demo_follow_up():
    """演示 Follow-up 机制"""
    print("=" * 60)
    print("pi-mono-python Follow-up 示例")
    print("=" * 60)
    print()
    print("Follow-up 机制：")
    print("- 用户可以添加排队消息")
    print("- 按 Alt+Enter 添加 follow-up 消息")
    print("- Agent 完全停止后，才会处理 follow-up 消息")
    print()

    # 创建 Agent
    agent = Agent()
    agent.set_system_prompt("You are a helpful assistant.")
    agent.set_tools([RandomNumberTool()])

    printer = EventPrinter()
    agent.subscribe(printer.print)

    # 发送初始消息
    print(">>> 发送消息: 'Generate a random number'")
    print()

    async for event in agent.prompt("Generate a random number"):
        pass

    print()
    print(">>> [用户排队] 添加 follow-up 消息")
    print()

    # 添加 follow-up 消息
    agent.follow_up(UserMessage(
        content=[TextContent(text="Now generate another number between 500 and 600.")],
    ))

    # 继续处理 follow-up
    print(">>> 继续处理...")
    print()

    async for event in agent.continue_():
        pass

    print()
    print("-" * 60)
    print()


async def main():
    """主函数"""
    # 基本用法
    await demo_basic_usage()

    # Steering
    await demo_steering()

    # Follow-up
    await demo_follow_up()

    print()
    print("=" * 60)
    print("示例完成！")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
