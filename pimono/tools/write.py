"""
================================================================================
Write Tool（写入文件）
================================================================================

本工具用于创建或覆盖文件。

设计特点：
- 自动创建目录
- 原子写入（先写临时文件再重命名）
- 备份支持
- 编码处理
================================================================================
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional
from pathlib import Path

from pimono.types import AgentTool, AgentToolResult, ToolParameters, ToolParameter, TextContent
from pimono.types import WriteFileResult


class WriteTool(AgentTool):
    """
    写入文件工具

    创建新文件或覆盖现有文件。

    参数：
        path: 文件路径（必填）
        content: 文件内容（必填）
        encoding: 文件编码（默认：utf-8）
        create_dirs: 是否自动创建父目录（默认：True）

    返回：
        写入结果

    错误情况：
        - 路径无效
        - 父目录不存在且 create_dirs=False
        - 写入权限错误
        - 磁盘空间不足

    Example:
        ```python
        tool = WriteTool()
        result = await tool.execute(
            tool_call_id="1",
            arguments={
                "path": "/path/to/file.txt",
                "content": "Hello, World!",
            },
        )
        ```
    """

    def __init__(self, default_encoding: str = "utf-8"):
        """
        初始化 WriteTool

        Args:
            default_encoding: 默认编码
        """
        super().__init__(
            name="write",
            description="Create or overwrite files",
            label="Write File",
        )
        self.default_encoding = default_encoding

        # 定义参数模式
        self.parameters = ToolParameters(
            properties={
                "path": ToolParameter(
                    type="string",
                    description="Path to the file to write",
                ),
                "content": ToolParameter(
                    type="string",
                    description="Content to write to the file",
                ),
                "encoding": ToolParameter(
                    type="string",
                    description="File encoding (default: utf-8)",
                ),
                "append": ToolParameter(
                    type="boolean",
                    description="Append to file instead of overwriting (default: False)",
                ),
                "create_dirs": ToolParameter(
                    type="boolean",
                    description="Create parent directories if they don't exist (default: True)",
                ),
            },
            required=["path", "content"],
        )

    async def execute(
        self,
        tool_call_id: str,
        arguments: Dict[str, Any],
        signal: Optional[Any] = None,
        on_update: Optional[Any] = None,
    ) -> AgentToolResult:
        """
        执行文件写入

        Args:
            tool_call_id: 工具调用 ID
            arguments: 参数字典
            signal: 取消信号
            on_update: 进度回调

        Returns:
            AgentToolResult: 包含写入结果
        """
        path_str = arguments.get("path", "")
        content = arguments.get("content", "")
        encoding = arguments.get("encoding", self.default_encoding)
        append = arguments.get("append", False)
        create_dirs = arguments.get("create_dirs", True)

        # ═══════════════════════════════════════════════════════════════
        # 路径验证
        # ═══════════════════════════════════════════════════════════════
        if not path_str:
            return AgentToolResult(
                content=[TextContent(text="Error: path is required")],
                details={"error": "Missing required parameter: path"},
            )

        if content is None:
            return AgentToolResult(
                content=[TextContent(text="Error: content is required")],
                details={"error": "Missing required parameter: content"},
            )

        path = Path(path_str)

        # 解析绝对路径
        if not path.is_absolute():
            path = Path.cwd() / path_str

        # ═══════════════════════════════════════════════════════════════
        # 创建父目录
        # ═══════════════════════════════════════════════════════════════
        parent_dir = path.parent

        if not parent_dir.exists():
            if create_dirs:
                try:
                    parent_dir.mkdir(parents=True, exist_ok=True)
                except PermissionError:
                    return AgentToolResult(
                        content=[TextContent(text=f"Error: Permission denied creating directory: {parent_dir}")],
                        details={"error": "Permission denied", "path": str(parent_dir)},
                    )
            else:
                return AgentToolResult(
                    content=[TextContent(text=f"Error: Directory does not exist: {parent_dir}")],
                    details={"error": "Directory not found", "path": str(parent_dir)},
                )

        # ═══════════════════════════════════════════════════════════════
        # 写入文件
        # ═══════════════════════════════════════════════════════════════
        try:
            mode = "a" if append else "w"

            # 原子写入：先写临时文件，再重命名
            temp_path = path.with_suffix(path.suffix + ".tmp")
            bytes_written = 0

            with open(temp_path, mode, encoding=encoding) as f:
                bytes_written = f.write(content)

            # 重命名完成写入
            if os.name == "nt" and path.exists():
                # Windows 上需要先删除
                os.remove(path)
            os.rename(temp_path, path)

            created = not append and not path.exists()

        except PermissionError:
            return AgentToolResult(
                content=[TextContent(text=f"Error: Permission denied writing: {path}")],
                details={"error": "Permission denied", "path": str(path)},
            )

        except OSError as e:
            return AgentToolResult(
                content=[TextContent(text=f"Error writing file: {str(e)}")],
                details={"error": str(e), "path": str(path)},
            )

        except Exception as e:
            return AgentToolResult(
                content=[TextContent(text=f"Error writing file: {str(e)}")],
                details={"error": str(e), "path": str(path)},
            )

        # ═══════════════════════════════════════════════════════════════
        # 返回结果
        # ═══════════════════════════════════════════════════════════════
        result = WriteFileResult(
            path=str(path),
            bytes_written=bytes_written,
            created=created,
        )

        action = "Appended to" if append else "Wrote"
        message = f"{action} {bytes_written} bytes to {path}"

        return AgentToolResult(
            content=[TextContent(text=message)],
            details=result.model_dump(),
        )
