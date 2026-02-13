"""
================================================================================
基础示例
================================================================================

本示例展示了 pi-mono-python 的基本用法：
1. 创建 Agent
2. 配置系统提示词
3. 注册工具
4. 发送消息
5. 处理事件
================================================================================
"""

import asyncio
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pimono import (
    Agent,
    AgentEventType,
    UserMessage,
    TextContent,
    ReadTool,
    WriteTool,
    BashTool,
)


async def main():
    """
    主函数
    """
    print("=" * 60)
    print("pi-mono-python 基础示例")
    print("=" * 60)
    print()

    # ═══════════════════════════════════════════════════════════════
    # 步骤 1: 创建 Agent
    # ═══════════════════════════════════════════════════════════════
    agent = Agent()

    # ═══════════════════════════════════════════════════════════════
    # 步骤 2: 配置系统提示词
    # ═══════════════════════════════════════════════════════════════
    agent.set_system_prompt("""
You are a helpful coding assistant operating inside a terminal.

Your capabilities:
- Read files using the read tool
- Write files using the write tool
- Execute bash commands using the bash tool

Guidelines:
- Be concise in your responses
- Show file paths clearly when working with files
- Use read before edit to understand the context
    """.strip())

    # ═══════════════════════════════════════════════════════════════
    # 步骤 3: 注册工具
    # ═══════════════════════════════════════════════════════════════
    agent.set_tools([
        ReadTool(),
        WriteTool(),
        BashTool(),
    ])

    # ═══════════════════════════════════════════════════════════════
    # 步骤 4: 订阅事件（打印到控制台）
    # ═══════════════════════════════════════════════════════════════
    def print_event(event):
        """事件处理函数"""
        prefix = ""

        if event.type == AgentEventType.AGENT_START:
            prefix = "🤖"
        elif event.type == AgentEventType.AGENT_END:
            prefix = "✅"
        elif event.type == AgentEventType.TURN_START:
            prefix = "🔄"
        elif event.type == AgentEventType.TURN_END:
            prefix = "🔚"
        elif event.type == AgentEventType.MESSAGE_START:
            prefix = "📝"
        elif event.type == AgentEventType.MESSAGE_END:
            prefix = "📄"
        elif event.type == AgentEventType.MESSAGE_UPDATE:
            prefix = "📝"
        elif event.type == AgentEventType.TOOL_EXECUTION_START:
            prefix = "🔧"
        elif event.type == AgentEventType.TOOL_EXECUTION_END:
            prefix = "🔨"
        elif event.type == AgentEventType.TOOL_EXECUTION_UPDATE:
            prefix = "⏳"

        print(f"{prefix} {event.type.value}")

        # 打印消息内容
        if event.message:
            for block in event.message.content:
                if hasattr(block, "text") and block.text:
                    print(f"    {block.text[:100]}...")

    agent.subscribe(print_event)

    # ═══════════════════════════════════════════════════════════════
    # 步骤 5: 发送消息
    # ═══════════════════════════════════════════════════════════════
    print(">>> 发送消息: 'Hello, what can you do?'")
    print()

    async for event in agent.prompt("Hello, what can you do?"):
        pass

    print()
    print("-" * 60)
    print()

    # ═══════════════════════════════════════════════════════════════
    # 步骤 6: 演示工具调用
    # ═══════════════════════════════════════════════════════════════
    print(">>> 发送消息: 'Read the example file'")
    print()

    async for event in agent.prompt("Read this file (examples/basic.py)"):
        pass

    print()
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
