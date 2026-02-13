"""
================================================================================
LLM Providers
================================================================================

本模块提供了各种 LLM 提供商的实现。

可用 Provider：
- MockLLMProvider: 用于测试的模拟 Provider
- DeepSeekProvider: DeepSeek API

使用示例：
```python
from pimono.providers import DeepSeekProvider

provider = DeepSeekProvider(api_key="your-key")

# 在 Agent 中使用
agent = Agent()
agent.set_model(ModelInfo(provider="deepseek", model_id="deepseek-chat"))
```
================================================================================
"""

from .deepseek import DeepSeekProvider, create_deepseek_provider

__all__ = [
    "DeepSeekProvider",
    "create_deepseek_provider",
]
