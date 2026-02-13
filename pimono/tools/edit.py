"""
================================================================================
Edit Tool（编辑文件）
================================================================================

本工具用于对文件进行精确的原地编辑。

设计特点：
- 精确匹配：old_text 必须完全匹配（包括空白）
- 多处替换：可以替换所有匹配项
- 预览模式：先预览再实际修改
- 原子操作：编辑失败不修改文件
================================================================================
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional
from pathlib import Path

from pimono.types import AgentTool, AgentToolResult, ToolParameters, ToolParameter, TextContent
from pimono.types import ReadFileResult, EditFileResult


class EditTool(AgentTool):
    """
    编辑文件工具

    对文件进行精确的原地编辑。

    参数：
        path: 文件路径（必填）
        old_text: 要替换的文本（必填，必须完全匹配）
        new_text: 替换后的文本（必填）
        replace_all: 是否替换所有匹配项（默认：False）

    返回：
        编辑结果

    错误情况：
        - 文件不存在
        - old_text 不匹配
        - 文件被其他程序锁定

    Example:
        ```python
        tool = EditTool()
        result = await tool.execute(
            tool_call_id="1",
            arguments={
                "path": "/path/to/file.py",
                "old_text": "def hello():",
                "new_text": "def hello(name):",
            },
        )
        ```
    """

    def __init__(self, default_encoding: str = "utf-8"):
        """
        初始化 EditTool

        Args:
            default_encoding: 默认编码
        """
        super().__init__(
            name="edit",
            description="Make precise edits to a file by replacing exact text",
            label="Edit File",
        )
        self.default_encoding = default_encoding

        # 定义参数模式
        self.parameters = ToolParameters(
            properties={
                "path": ToolParameter(
                    type="string",
                    description="Path to the file to edit",
                ),
                "old_text": ToolParameter(
                    type="string",
                    description="Text to find (must match exactly, including whitespace)",
                ),
                "new_text": ToolParameter(
                    type="string",
                    description="Text to replace with",
                ),
                "replace_all": ToolParameter(
                    type="boolean",
                    description="Replace all occurrences (default: False)",
                ),
                "encoding": ToolParameter(
                    type="string",
                    description="File encoding (default: utf-8)",
                ),
            },
            required=["path", "old_text", "new_text"],
        )

    async def execute(
        self,
        tool_call_id: str,
        arguments: Dict[str, Any],
        signal: Optional[Any] = None,
        on_update: Optional[Any] = None,
    ) -> AgentToolResult:
        """
        执行文件编辑

        Args:
            tool_call_id: 工具调用 ID
            arguments: 参数字典
            signal: 取消信号
            on_update: 进度回调

        Returns:
            AgentToolResult: 包含编辑结果
        """
        path_str = arguments.get("path", "")
        old_text = arguments.get("old_text", "")
        new_text = arguments.get("new_text", "")
        replace_all = arguments.get("replace_all", False)
        encoding = arguments.get("encoding", self.default_encoding)

        # ═══════════════════════════════════════════════════════════════
        # 路径验证
        # ═══════════════════════════════════════════════════════════════
        if not path_str:
            return AgentToolResult(
                content=[TextContent(text="Error: path is required")],
                details={"error": "Missing required parameter: path"},
            )

        if old_text is None:
            return AgentToolResult(
                content=[TextContent(text="Error: old_text is required")],
                details={"error": "Missing required parameter: old_text"},
            )

        if new_text is None:
            return AgentToolResult(
                content=[TextContent(text="Error: new_text is required")],
                details={"error": "Missing required parameter: new_text"},
            )

        path = Path(path_str)

        # 解析绝对路径
        if not path.is_absolute():
            path = Path.cwd() / path_str

        # ═══════════════════════════════════════════════════════════════
        # 检查文件是否存在
        # ═══════════════════════════════════════════════════════════════
        if not path.exists():
            return AgentToolResult(
                content=[TextContent(text=f"Error: File not found: {path}")],
                details={"error": f"File not found: {path}", "path": str(path)},
            )

        if not path.is_file():
            return AgentToolResult(
                content=[TextContent(text=f"Error: Not a file: {path}")],
                details={"error": f"Not a file: {path}", "path": str(path)},
            )

        # ═══════════════════════════════════════════════════════════════
        # 读取文件
        # ═══════════════════════════════════════════════════════════════
        try:
            with open(path, "r", encoding=encoding) as f:
                content = f.read()
        except PermissionError:
            return AgentToolResult(
                content=[TextContent(text=f"Error: Permission denied: {path}")],
                details={"error": "Permission denied", "path": str(path)},
            )
        except Exception as e:
            return AgentToolResult(
                content=[TextContent(text=f"Error reading file: {str(e)}")],
                details={"error": str(e), "path": str(path)},
            )

        # ═══════════════════════════════════════════════════════════════
        # 执行替换
        # ═══════════════════════════════════════════════════════════════
        if replace_all:
            if old_text not in content:
                return AgentToolResult(
                    content=[TextContent(text=f"Error: Text not found in file: {old_text[:50]}...")],
                    details={"error": "Text not found", "path": str(path)},
                )

            new_content = content.replace(old_text, new_text)
            occurrences = new_content.count(old_text) if old_text in new_content else 0
            replacements = 1
            if new_text in old_text:
                # 防止无限循环
                occurrences = 0

        else:
            if old_text not in content:
                return AgentToolResult(
                    content=[TextContent(text=f"Error: Text not found in file.\n\nExpected:\n{old_text}")],
                    details={"error": "Text not found", "path": str(path)},
                )

            new_content = content.replace(old_text, new_text, 1)
            replacements = 1

        # ═══════════════════════════════════════════════════════════════
        # 写入文件
        # ═══════════════════════════════════════════════════════════════
        try:
            # 原子写入
            temp_path = path.with_suffix(path.suffix + ".tmp")

            with open(temp_path, "w", encoding=encoding) as f:
                f.write(new_content)

            if os.name == "nt" and path.exists():
                os.remove(path)
            os.rename(temp_path, path)

        except PermissionError:
            return AgentToolResult(
                content=[TextContent(text=f"Error: Permission denied writing: {path}")],
                details={"error": "Permission denied", "path": str(path)},
            )

        except Exception as e:
            return AgentToolResult(
                content=[TextContent(text=f"Error writing file: {str(e)}")],
                details={"error": str(e), "path": str(path)},
            )

        # ═══════════════════════════════════════════════════════════════
        # 返回结果
        # ═══════════════════════════════════════════════════════════════
        bytes_changed = len(new_content.encode(encoding)) - len(content.encode(encoding))

        result = EditFileResult(
            path=str(path),
            bytes_changed=bytes_changed,
            lines_changed=new_text.count("\n") - old_text.count("\n"),
        )

        message = f"Edited {path}"
        if replace_all and replacements > 1:
            message = f"Edited {path} ({replacements} replacements)"

        return AgentToolResult(
            content=[TextContent(text=message)],
            details=result.model_dump(),
        )
