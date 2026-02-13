"""
================================================================================
Grep Tool（文本搜索）
================================================================================

本工具用于在文件中搜索文本模式。

设计特点：
- 支持正则表达式
- 自动忽略 .gitignore 规则
- 行号和上下文显示
- 统计模式
================================================================================
"""

from __future__ import annotations

import asyncio
import os
import re
from typing import Any, Dict, List, Optional
from pathlib import Path

from pimono.types import AgentTool, AgentToolResult, ToolParameters, ToolParameter, TextContent
from pimono.types import GrepResult


class GrepTool(AgentTool):
    """
    文本搜索工具

    在文件中搜索文本模式。

    参数：
        pattern: 搜索模式（必填，支持正则）
        path: 搜索路径（默认：当前目录）
        recursive: 是否递归搜索（默认：True）
        file_pattern: 文件匹配模式（可选）
        include_hidden: 是否包含隐藏文件（默认：False）
        context: 上下文行数（默认：3）

    返回：
        匹配结果列表

    Example:
        ```python
        tool = GrepTool()
        result = await tool.execute(
            tool_call_id="1",
            arguments={"pattern": "def hello", "context": 5},
        )
        ```
    """

    def __init__(self, default_path: Optional[str] = None):
        """
        初始化 GrepTool

        Args:
            default_path: 默认搜索路径
        """
        super().__init__(
            name="grep",
            description="Search for text patterns in files",
            label="Search Text",
        )
        self.default_path = default_path

        # 定义参数模式
        self.parameters = ToolParameters(
            properties={
                "pattern": ToolParameter(
                    type="string",
                    description="Search pattern (supports regex)",
                ),
                "path": ToolParameter(
                    type="string",
                    description="Root directory to search (default: current directory)",
                ),
                "recursive": ToolParameter(
                    type="boolean",
                    description="Search recursively (default: True)",
                ),
                "file_pattern": ToolParameter(
                    type="string",
                    description="Only search files matching this pattern",
                ),
                "include_hidden": ToolParameter(
                    type="boolean",
                    description="Include hidden files (default: False)",
                ),
                "context": ToolParameter(
                    type="integer",
                    description="Number of context lines (default: 3)",
                ),
                "max_results": ToolParameter(
                    type="integer",
                    description="Maximum number of results",
                ),
                "ignore_case": ToolParameter(
                    type="boolean",
                    description="Case-insensitive search (default: False)",
                ),
            },
            required=["pattern"],
        )

    async def execute(
        self,
        tool_call_id: str,
        arguments: Dict[str, Any],
        signal: Optional[Any] = None,
        on_update: Optional[Any] = None,
    ) -> AgentToolResult:
        """
        执行文本搜索

        Args:
            tool_call_id: 工具调用 ID
            arguments: 参数字典
            signal: 取消信号
            on_update: 进度回调

        Returns:
            AgentToolResult: 包含搜索结果
        """
        pattern = arguments.get("pattern", "")
        path = arguments.get("path", self.default_path or ".")
        recursive = arguments.get("recursive", True)
        file_pattern = arguments.get("file_pattern")
        include_hidden = arguments.get("include_hidden", False)
        context = arguments.get("context", 3)
        max_results = arguments.get("max_results", 100)
        ignore_case = arguments.get("ignore_case", False)

        # ═══════════════════════════════════════════════════════════════
        # 参数验证
        # ═══════════════════════════════════════════════════════════════
        if not pattern:
            return AgentToolResult(
                content=[TextContent(text="Error: pattern is required")],
                details={"error": "Missing required parameter: pattern"},
            )

        # ═══════════════════════════════════════════════════════════════
        # 确定搜索路径
        # ═══════════════════════════════════════════════════════════════
        search_path = Path(path)
        if not search_path.is_absolute():
            search_path = Path.cwd() / path

        if not search_path.exists():
            return AgentToolResult(
                content=[TextContent(text=f"Error: Path not found: {search_path}")],
                details={"error": f"Path not found: {search_path}"},
            )

        # ═══════════════════════════════════════════════════════════════
        # 编译正则表达式
        # ═══════════════════════════════════════════════════════════════
        try:
            flags = re.IGNORECASE if ignore_case else 0
            regex = re.compile(pattern, flags)
        except re.error as e:
            return AgentToolResult(
                content=[TextContent(text=f"Error: Invalid regex pattern: {str(e)}")],
                details={"error": f"Invalid regex: {str(e)}"},
            )

        # ═══════════════════════════════════════════════════════════════
        # 执行搜索
        # ═══════════════════════════════════════════════════════════════
        matches: List[Dict[str, Any]] = []
        paths_searched: set = set()

        async def search_file(file_path: Path):
            """在单个文件中搜索"""
            try:
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
            except Exception:
                return

            file_matches = []
            for i, line in enumerate(lines):
                if regex.search(line):
                    line_num = i + 1
                    match_info = {
                        "line": line_num,
                        "content": line.rstrip("\n"),
                        "match": regex.search(line).group() if regex.search(line) else "",
                    }
                    file_matches.append(match_info)

            if file_matches:
                # 获取上下文
                full_matches = []
                for match in file_matches:
                    start = max(0, match["line"] - context - 1)
                    end = min(len(lines), match["line"] + context)
                    context_lines = []
                    for j in range(start, end):
                        prefix = ">>>" if j + 1 == match["line"] else "   "
                        context_lines.append(f"{prefix}{j + 1}: {lines[j].rstrip()}")

                    full_matches.append({
                        **match,
                        "context": context_lines,
                    })

                matches.append({
                    "path": str(file_path),
                    "matches": full_matches,
                    "count": len(full_matches),
                })

        async def search_directory(dir_path: Path):
            """递归搜索目录"""
            try:
                for entry in dir_path.iterdir():
                    if len(matches) >= max_results:
                        break

                    # 跳过隐藏文件/目录
                    if not include_hidden and entry.name.startswith("."):
                        continue

                    # 检查文件模式
                    if file_pattern and entry.is_file():
                        if not self._match_pattern(entry.name, file_pattern):
                            continue

                    if entry.is_file():
                        await search_file(entry)
                    elif entry.is_dir() and recursive:
                        await search_directory(entry)

            except PermissionError:
                pass

        await search_directory(search_path)

        # ═══════════════════════════════════════════════════════════════
        # 返回结果
        # ═══════════════════════════════════════════════════════════════
        all_paths = [m["path"] for m in matches]
        total_matches = sum(m["count"] for m in matches)

        result = GrepResult(
            pattern=pattern,
            paths=all_paths,
            matches=matches,
            total_matches=total_matches,
        )

        if matches:
            content = f"Found {total_matches} matches in {len(all_paths)} files:\n\n"

            for match_info in matches[:20]:  # 限制显示
                content += f"{match_info['path']}:\n"
                for m in match_info["matches"][:5]:  # 每个文件限制显示
                    content += f"  {m['line']}: {m['content'][:100]}\n"
                    if len(m["content"]) > 100:
                        content += "  ...\n"
                content += "\n"

            if len(matches) > 20:
                content += f"... and {len(matches) - 20} more files"
        else:
            content = f"No matches found for '{pattern}'"

        return AgentToolResult(
            content=[TextContent(text=content)],
            details=result.model_dump(),
        )

    def _match_pattern(self, filename: str, pattern: str) -> bool:
        """检查文件名是否匹配模式"""
        import fnmatch
        return fnmatch.fnmatch(filename, pattern)
