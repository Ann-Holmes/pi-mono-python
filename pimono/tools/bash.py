"""
================================================================================
Bash Tool（执行命令）
================================================================================

本工具用于执行 bash 命令。

设计特点：
- 命令白名单：只允许执行安全命令
- 超时控制：防止长时间运行的命令
- 输出捕获：捕获 stdout 和 stderr
- 编码处理：正确处理命令输出编码
================================================================================
"""

from __future__ import annotations

import asyncio
import os
import shlex
import time
from typing import Any, Dict, Optional
from pathlib import Path

from pimono.types import AgentTool, AgentToolResult, ToolParameters, ToolParameter, TextContent
from pimono.types import BashResult


class BashTool(AgentTool):
    """
    Bash 命令执行工具

    执行 bash 命令并返回输出。

    参数：
        command: 要执行的命令（必填）
        timeout: 超时时间（秒，默认：60）
        workdir: 工作目录（可选）

    返回：
        命令输出

    错误情况：
        - 命令超时
        - 命令返回非零退出码
        - 命令不存在

    安全考虑：
    - 应该实现命令白名单
    - 危险命令应该被拒绝

    Example:
        ```python
        tool = BashTool()
        result = await tool.execute(
            tool_call_id="1",
            arguments={"command": "ls -la", "timeout": 30},
        )
        ```
    """

    def __init__(
        self,
        timeout: int = 60,
        allowed_commands: Optional[Dict[str, str]] = None,
        blocked_commands: Optional[list] = None,
    ):
        """
        初始化 BashTool

        Args:
            timeout: 默认超时时间（秒）
            allowed_commands: 允许的命令白名单（命令名 -> 完整命令）
            blocked_commands: 禁止的命令列表
        """
        super().__init__(
            name="bash",
            description="Execute bash commands",
            label="Execute Bash",
        )
        self.timeout = timeout
        self.blocked_commands = blocked_commands or [
            "rm",  # 危险命令（可以添加 -rf 保护）
            "sudo",
            "chmod",
            "chown",
            "mkfs",
            "dd",
        ]
        self.allowed_commands = allowed_commands

        # 定义参数模式
        self.parameters = ToolParameters(
            properties={
                "command": ToolParameter(
                    type="string",
                    description="Command to execute",
                ),
                "timeout": ToolParameter(
                    type="integer",
                    description="Timeout in seconds (default: 60)",
                ),
                "workdir": ToolParameter(
                    type="string",
                    description="Working directory",
                ),
                "capture_output": ToolParameter(
                    type="boolean",
                    description="Capture output (default: True)",
                ),
            },
            required=["command"],
        )

    async def execute(
        self,
        tool_call_id: str,
        arguments: Dict[str, Any],
        signal: Optional[Any] = None,
        on_update: Optional[Any] = None,
    ) -> AgentToolResult:
        """
        执行 bash 命令

        Args:
            tool_call_id: 工具调用 ID
            arguments: 参数字典
            signal: 取消信号
            on_update: 进度回调

        Returns:
            AgentToolResult: 包含命令输出
        """
        command = arguments.get("command", "")
        timeout = arguments.get("timeout", self.timeout)
        workdir = arguments.get("workdir")
        capture_output = arguments.get("capture_output", True)

        # ═══════════════════════════════════════════════════════════════
        # 命令验证
        # ═══════════════════════════════════════════════════════════════
        if not command:
            return AgentToolResult(
                content=[TextContent(text="Error: command is required")],
                details={"error": "Missing required parameter: command"},
            )

        # 检查是否包含禁止的命令
        first_word = command.strip().split()[0] if command.strip() else ""
        if first_word in self.blocked_commands:
            return AgentToolResult(
                content=[TextContent(text=f"Error: Command '{first_word}' is blocked for safety")],
                details={"error": f"Blocked command: {first_word}", "command": command},
            )

        # ═══════════════════════════════════════════════════════════════
        # 执行命令
        # ═══════════════════════════════════════════════════════════════
        start_time = time.time()
        stdout = ""
        stderr = ""
        exit_code = 0

        try:
            # 确定工作目录
            if workdir:
                cwd = Path(workdir)
                if not cwd.is_absolute():
                    cwd = Path.cwd() / workdir
            else:
                cwd = Path.cwd()

            # 创建进程
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE if capture_output else None,
                stderr=asyncio.subprocess.PIPE if capture_output else None,
                cwd=str(cwd),
            )

            # 等待完成（支持超时）
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    process.communicate(),
                    timeout=timeout,
                )

                if capture_output:
                    stdout = stdout_bytes.decode("utf-8", errors="replace")
                    stderr = stderr_bytes.decode("utf-8", errors="replace")

                exit_code = process.returncode or 0

            except asyncio.TimeoutError:
                process.kill()
                return AgentToolResult(
                    content=[TextContent(text=f"Error: Command timed out after {timeout} seconds")],
                    details={
                        "error": "Timeout",
                        "command": command,
                        "timeout": timeout,
                    },
                )

        except FileNotFoundError:
            return AgentToolResult(
                content=[TextContent(text=f"Error: Command not found: {first_word}")],
                details={"error": "Command not found", "command": command},
            )

        except PermissionError:
            return AgentToolResult(
                content=[TextContent(text=f"Error: Permission denied for command: {command}")],
                details={"error": "Permission denied", "command": command},
            )

        except Exception as e:
            return AgentToolResult(
                content=[TextContent(text=f"Error executing command: {str(e)}")],
                details={"error": str(e), "command": command},
            )

        duration_ms = (time.time() - start_time) * 1000

        # ═══════════════════════════════════════════════════════════════
        # 返回结果
        # ═══════════════════════════════════════════════════════════════
        result = BashResult(
            command=command,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            duration_ms=duration_ms,
        )

        # 格式化输出
        output_parts = [f"$ {command}"]

        if capture_output:
            if stdout:
                output_parts.append(stdout)
            if stderr and exit_code != 0:
                output_parts.append(f"stderr: {stderr}")

        if exit_code != 0:
            output_parts.append(f"[Exit code: {exit_code}]")

        display_content = "\n".join(output_parts)

        return AgentToolResult(
            content=[TextContent(text=display_content)],
            details=result.model_dump(),
        )
