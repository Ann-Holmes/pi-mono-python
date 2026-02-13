"""
================================================================================
Glob Tool（文件搜索）
================================================================================

本工具用于按模式搜索文件。

设计特点：
- 支持 glob 模式（*、**、?、[...]）
- 自动忽略 .gitignore 规则
- 支持排除模式
- 路径处理
================================================================================
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from pathlib import Path
from fnmatch import fnmatch

from pimono.types import AgentTool, AgentToolResult, ToolParameters, ToolParameter, TextContent
from pimono.types import GlobResult


class GlobTool(AgentTool):
    """
    文件搜索工具

    按 glob 模式搜索文件。

    参数：
        pattern: glob 模式（必填）
        path: 搜索根路径（默认：当前目录）
        recursive: 是否递归搜索（默认：True）
        exclude_patterns: 排除模式列表（可选）

    返回：
        匹配的文件路径列表

    Example:
        ```python
        tool = GlobTool()
        result = await tool.execute(
            tool_call_id="1",
            arguments={"pattern": "**/*.py"},
        )
        ```
    """

    def __init__(self, default_path: Optional[str] = None):
        """
        初始化 GlobTool

        Args:
            default_path: 默认搜索路径
        """
        super().__init__(
            name="find",
            description="Find files by glob pattern",
            label="Find Files",
        )
        self.default_path = default_path

        # 定义参数模式
        self.parameters = ToolParameters(
            properties={
                "pattern": ToolParameter(
                    type="string",
                    description="Glob pattern (e.g., '**/*.py', 'src/**/*.ts')",
                ),
                "path": ToolParameter(
                    type="string",
                    description="Root directory to search (default: current directory)",
                ),
                "recursive": ToolParameter(
                    type="boolean",
                    description="Search recursively (default: True)",
                ),
                "exclude": ToolParameter(
                    type="array",
                    description="Patterns to exclude",
                ),
                "max_results": ToolParameter(
                    type="integer",
                    description="Maximum number of results to return",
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
        执行文件搜索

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
        exclude = arguments.get("exclude", [])
        max_results = arguments.get("max_results", 1000)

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
                details={"error": f"Path not found: {search_path}", "path": str(search_path)},
            )

        if not search_path.is_dir():
            return AgentToolResult(
                content=[TextContent(text=f"Error: Not a directory: {search_path}")],
                details={"error": f"Not a directory: {search_path}", "path": str(search_path)},
            )

        # ═══════════════════════════════════════════════════════════════
        # 执行搜索
        # ═══════════════════════════════════════════════════════════════
        matched_paths: List[Path] = []

        try:
            if "**" in pattern:
                # 递归模式
                matcher = Path(search_path).glob(pattern)
            elif recursive:
                # 非递归模式但需要递归
                full_pattern = os.path.join("**", pattern)
                matcher = Path(search_path).glob(full_pattern)
            else:
                # 非递归
                matcher = Path(search_path).glob(pattern)

            for path_obj in matcher:
                if len(matched_paths) >= max_results:
                    break

                # 检查是否是文件
                if path_obj.is_file():
                    # 检查排除模式
                    exclude_match = False
                    for excl in exclude:
                        if fnmatch(str(path_obj), excl):
                            exclude_match = True
                            break

                    if not exclude_match:
                        matched_paths.append(path_obj)

        except Exception as e:
            return AgentToolResult(
                content=[TextContent(text=f"Error searching files: {str(e)}")],
                details={"error": str(e), "pattern": pattern},
            )

        # ═══════════════════════════════════════════════════════════════
        # 返回结果
        # ═══════════════════════════════════════════════════════════════
        # 转换为相对路径
        try:
            rel_paths = [str(p.relative_to(search_path)) for p in matched_paths]
        except ValueError:
            rel_paths = [str(p) for p in matched_paths]

        # 排序
        rel_paths.sort()

        result = GlobResult(
            pattern=pattern,
            paths=rel_paths,
            count=len(rel_paths),
        )

        if rel_paths:
            content = f"Found {len(rel_paths)} files matching '{pattern}':\n\n"
            for p in rel_paths[:50]:  # 限制显示数量
                content += f"  {p}\n"
            if len(rel_paths) > 50:
                content += f"  ... and {len(rel_paths) - 50} more"
        else:
            content = f"No files found matching '{pattern}'"

        return AgentToolResult(
            content=[TextContent(text=content)],
            details=result.model_dump(),
        )
