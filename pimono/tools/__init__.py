"""
================================================================================
内置工具集
================================================================================

本模块提供了 pi-mono Agent 的内置工具。

工具设计原则：
1. 每个工具是一个独立的类，继承自 AgentTool
2. 工具应该专注于单一职责
3. 工具应该有清晰的错误处理
4. 工具应该支持取消（通过 signal 参数）
5. 工具应该支持进度更新（通过 on_update 回调）

可用工具：
- ReadTool: 读取文件内容
- WriteTool: 创建或覆盖文件
- EditTool: 编辑文件（精确替换）
- BashTool: 执行 bash 命令
- GlobTool: 按模式搜索文件
- GrepTool: 搜索文件内容

使用示例：
```python
from pimono.tools import ReadTool, WriteTool, BashTool

agent = Agent()
agent.set_tools([
    ReadTool(),
    WriteTool(),
    BashTool(),
])
```
================================================================================
"""

from pimono.tools.read import ReadTool
from pimono.tools.write import WriteTool
from pimono.tools.edit import EditTool
from pimono.tools.bash import BashTool
from pimono.tools.glob import GlobTool
from pimono.tools.grep import GrepTool

__all__ = [
    "ReadTool",
    "WriteTool",
    "EditTool",
    "BashTool",
    "GlobTool",
    "GrepTool",
]
