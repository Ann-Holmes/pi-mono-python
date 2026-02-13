"""
================================================================================
DeepSeek Provider 测试示例
================================================================================

本示例展示了如何使用 DeepSeek Provider。

使用前请设置环境变量：
export DEEPSEEK_API_KEY="your-api-key"

运行方式：
    DEEPSEEK_API_KEY="your-api-key" python examples/deepseek_demo.py
================================================================================
"""

import asyncio
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from pimono import Agent, UserMessage, TextContent
from pimono.types import ModelInfo, Role
from pimono.providers.deepseek import DeepSeekProvider


async def demo_basic_usage():
    """演示基本用法"""
    print("=" * 60)
    print("DeepSeek Provider 基础示例")
    print("=" * 60)
    print()

    # 检查 API Key
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("警告: 未设置 DEEPSEEK_API_KEY 环境变量")
        print("请运行: export DEEPSEEK_API_KEY='your-api-key'")
        return False

    # 创建 Provider
    provider = DeepSeekProvider(
        api_key=api_key,
        model="deepseek-chat",
    )

    # 创建 Agent
    agent = Agent()
    agent.set_model(ModelInfo(provider="deepseek", model_id="deepseek-chat"))
    agent.set_llm_provider(provider)  # 设置 LLM Provider
    agent.set_system_prompt("你是一个乐于助人的 AI 助手。")

    print("配置完成！")
    print("- Provider: DeepSeek")
    print("- Model: deepseek-chat")
    print()

    return True


async def demo_simple_chat():
    """演示简单对话"""
    print("=" * 60)
    print("DeepSeek - 简单对话")
    print("=" * 60)
    print()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("警告: 未设置 DEEPSEEK_API_KEY")
        return

    provider = DeepSeekProvider(api_key=api_key)
    agent = Agent()
    agent.set_model(ModelInfo(provider="deepseek", model_id="deepseek-chat"))
    agent.set_llm_provider(provider)
    agent.set_system_prompt("你是一个乐于助人的 AI 助手。")

    print(">>> 你好，请介绍一下你自己")
    print()

    async for event in agent.prompt("你好，请介绍一下你自己"):
        if event.type.value.startswith("message"):
            if event.message and event.message.role.value == "assistant":
                for block in event.message.content:
                    if hasattr(block, "text") and block.text:
                        print(block.text)

    print()


async def demo_continuation():
    """演示多轮对话"""
    print("=" * 60)
    print("DeepSeek - 多轮对话")
    print("=" * 60)
    print()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("警告: 未设置 DEEPSEEK_API_KEY")
        return

    provider = DeepSeekProvider(api_key=api_key)
    agent = Agent()
    agent.set_model(ModelInfo(provider="deepseek", model_id="deepseek-chat"))
    agent.set_llm_provider(provider)
    agent.set_system_prompt("你是一个乐于助人的 AI 助手。")

    # 第一轮
    print(">>> 第一轮: 你好，我叫张三")
    print()

    async for event in agent.prompt("你好，我叫张三"):
        if event.type.value.startswith("message"):
            if event.message and event.message.role.value == "assistant":
                for block in event.message.content:
                    if hasattr(block, "text") and block.text:
                        print(f"助手: {block.text}")

    print()

    # 第二轮
    print(">>> 第二轮: 你还记得我叫什么名字吗？")
    print()

    async for event in agent.prompt("你还记得我叫什么名字吗？"):
        if event.type.value.startswith("message"):
            if event.message and event.message.role.value == "assistant":
                for block in event.message.content:
                    if hasattr(block, "text") and block.text:
                        print(f"助手: {block.text}")

    print()


async def demo_writing():
    """演示写作助手"""
    print("=" * 60)
    print("DeepSeek - 写作助手")
    print("=" * 60)
    print()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("警告: 未设置 DEEPSEEK_API_KEY")
        return

    provider = DeepSeekProvider(api_key=api_key)
    agent = Agent()
    agent.set_model(ModelInfo(provider="deepseek", model_id="deepseek-chat"))
    agent.set_llm_provider(provider)
    agent.set_system_prompt("你是一个专业作家。")

    print(">>> 请写一首关于春天的诗")
    print()

    async for event in agent.prompt("请写一首关于春天的诗"):
        if event.type.value.startswith("message"):
            if event.message and event.message.role.value == "assistant":
                for block in event.message.content:
                    if hasattr(block, "text") and block.text:
                        print(block.text)

    print()


async def demo_coding():
    """演示编程助手"""
    print("=" * 60)
    print("DeepSeek - 编程助手")
    print("=" * 60)
    print()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("警告: 未设置 DEEPSEEK_API_KEY")
        return

    from pimono.tools import ReadTool, WriteTool, BashTool

    provider = DeepSeekProvider(api_key=api_key)
    agent = Agent()
    agent.set_model(ModelInfo(provider="deepseek", model_id="deepseek-chat"))
    agent.set_llm_provider(provider)
    agent.set_system_prompt("你是一个专业程序员。")
    agent.set_tools([ReadTool(), WriteTool(), BashTool()])

    print(">>> 请用 Python 写一个快速排序算法")
    print()

    async for event in agent.prompt("请用 Python 写一个快速排序算法"):
        if event.type.value.startswith("tool"):
            print(f"[工具] {event.type.value}")
        elif event.type.value.startswith("message"):
            if event.message and event.message.role.value == "assistant":
                for block in event.message.content:
                    if hasattr(block, "text") and block.text:
                        print(f"助手: {block.text}")

    print()


async def demo_reasoning():
    """演示推理能力"""
    print("=" * 60)
    print("DeepSeek - 推理能力 (使用 deepseek-reasoner)")
    print("=" * 60)
    print()

    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("警告: 未设置 DEEPSEEK_API_KEY")
        return

    provider = DeepSeekProvider(api_key=api_key, model="deepseek-reasoner")
    agent = Agent()
    agent.set_model(ModelInfo(provider="deepseek", model_id="deepseek-reasoner"))
    agent.set_llm_provider(provider)
    agent.set_system_prompt("你是一个逻辑推理专家。")

    print(">>> 如果 A > B 且 B > C，那么 A > C 吗？")
    print()

    async for event in agent.prompt("如果 A > B 且 B > C，那么 A > C 吗？请解释原因"):
        if event.type.value.startswith("message"):
            if event.message and event.message.role.value == "assistant":
                for block in event.message.content:
                    if hasattr(block, "text") and block.text:
                        print(block.text)

    print()


async def demo_configuration():
    """演示配置选项"""
    print("=" * 60)
    print("DeepSeek - 配置选项")
    print("=" * 60)
    print()

    print("支持的模型:")
    print("  - deepseek-chat: 默认聊天模型")
    print("  - deepseek-reasoner: 推理模型（适合复杂推理）")
    print()
    print("其他配置:")
    print("  - base_url: 自定义 API 地址（用于代理）")
    print("  - max_retries: 最大重试次数（默认 3）")
    print("  - timeout: 超时时间（秒，默认 60）")
    print()


async def main():
    """主函数"""
    api_key = os.getenv("DEEPSEEK_API_KEY")

    # 基本用法
    await demo_basic_usage()

    if not api_key:
        print("=" * 60)
        print("设置 DEEPSEEK_API_KEY 后可运行更多示例")
        print("=" * 60)
        return

    # 简单对话
    await demo_simple_chat()

    # 多轮对话
    await demo_continuation()

    # 写作助手
    await demo_writing()

    # 编程助手
    await demo_coding()

    # 推理能力
    await demo_reasoning()

    # 配置选项
    await demo_configuration()

    print("=" * 60)
    print("示例完成！")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
