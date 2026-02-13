"""
================================================================================
Read Tool（读取文件）
================================================================================

本工具用于读取文件内容。
================================================================================
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional
from pathlib import Path

from pimono.types import AgentTool, AgentToolResult, ToolParameters, ToolParameter, TextContent
from pimono.types import ReadFileResult


class ReadTool(AgentTool):
    """
    读取文件工具
    """

    def __init__(self, default_encoding: str = "utf-8"):
        super().__init__(
            name="read",
            description="Read the contents of a file",
            label="Read File",
        )
        self.default_encoding = default_encoding
        self.parameters = ToolParameters(
            properties={
                "path": ToolParameter(
                    type="string",
                    description="Path to the file to read",
                ),
                "encoding": ToolParameter(
                    type="string",
                    description="File encoding (default: utf-8)",
                ),
                "limit": ToolParameter(
                    type="integer",
                    description="Maximum number of lines to read",
                ),
                "offset": ToolParameter(
                    type="integer",
                    description="Line offset to start reading from",
                ),
            },
            required=["path"],
        )

    async def execute(
        self,
        tool_call_id: str,
        arguments: Dict[str, Any],
        signal: Optional[Any] = None,
        on_update: Optional[Any] = None,
    ) -> AgentToolResult:
        """
        执行文件读取
        """
        path_str = arguments.get("path", "")
        encoding = arguments.get("encoding", self.default_encoding)
        limit = arguments.get("limit")
        offset = arguments.get("offset", 0)

        if not path_str:
            return AgentToolResult(
                content=[TextContent(text="Error: path is required")],
                details={"error": "Missing required parameter: path"},
            )

        path = Path(path_str)

        if not path.is_absolute():
            path = Path.cwd() / path_str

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

        try:
            path.stat()
        except PermissionError:
            return AgentToolResult(
                content=[TextContent(text=f"Error: Permission denied: {path}")],
                details={"error": f"Permission denied: {path}", "path": str(path)},
            )

        try:
            if limit is not None or offset > 0:
                lines = []
                with open(path, "r", encoding=encoding) as f:
                    for _ in range(offset):
                        next(f, None)

                    if limit is not None:
                        for _ in range(limit):
                            line = f.readline()
                            if not line:
                                break
                            lines.append(line)
                        content = "".join(lines)
                    else:
                        content = f.read()
            else:
                with open(path, "r", encoding=encoding) as f:
                    content = f.read()

        except UnicodeDecodeError:
            for try_encoding in ["latin-1", "cp1252", "gbk"]:
                try:
                    with open(path, "r", encoding=try_encoding) as f:
                        content = f.read()
                    encoding = try_encoding
                    break
                except UnicodeDecodeError:
                    continue
            else:
                return AgentToolResult(
                    content=[TextContent(text="Error: Could not decode file")],
                    details={"error": "Encoding error", "path": str(path)},
                )

        except PermissionError:
            return AgentToolResult(
                content=[TextContent(text=f"Error: Permission denied reading: {path}")],
                details={"error": "Permission denied", "path": str(path)},
            )

        except Exception as e:
            return AgentToolResult(
                content=[TextContent(text=f"Error reading file: {str(e)}")],
                details={"error": str(e), "path": str(path)},
            )

        file_size = len(content.encode(encoding))

        display_content = f"File: {path}\n"
        if offset > 0:
            display_content += f"[Lines {offset + 1}-"
            if limit:
                display_content += f"{offset + limit}"
            else:
                display_content += "end"
            display_content += "]\n"
        display_content += f"[{file_size} bytes]\n\n"
        display_content += content

        result = ReadFileResult(
            path=str(path),
            content=content,
            size=file_size,
            encoding=encoding,
        )

        return AgentToolResult(
            content=[TextContent(text=display_content)],
            details=result.model_dump(),
        )
