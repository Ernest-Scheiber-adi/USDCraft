# SPDX-License-Identifier: Apache-2.0

"""Run one authoring task through the Claude Code CLI instead of the Codex CLI.

``run_claude_task`` is the sibling of ``usdcraft.pipeline.codex.run_codex_task``: the same request
and workspace, the same ``CodexRunResult``, the same files under the workspace's run directory.
Only the transport differs:

- The command is ``claude -p`` in restricted mode. User, project and local settings, MCP servers,
  skills and slash commands are not loaded; the file tools are confined to the workspace (plus
  read-only reference directories); the shell runs only the command prefixes the caller allows.
  Nothing prompts: whatever is not allowed is refused.
- Claude Code has no image attachment option for a headless run, so the task gets a short preamble
  telling the Author to open the staged image files itself.
- Claude Code's event stream is translated, line by line, into the Codex event shape that
  ``CodexTraceRecorder`` understands. The translated stream is what is stored as the run's event
  log; every original event is kept inside it under ``claude_event``.
- The schema-checked final answer arrives in the last event (``structured_output``) and is written
  to the same last-message file the Codex CLI writes.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from usdcraft.pipeline.codex import (
    CODEX_FINAL_SCHEMA,
    CodexExecutionError,
    CodexTaskRequest,
    CodexTaskWorkspace,
    CodexUnavailableError,
    ProcessResult,
    ProcessRunner,
    _build_environment,
    _default_process_runner,
    _parse_final_message,
    _run_streaming_process,
    _stream_text,
)
from usdcraft.pipeline.contracts import CodexRunResult
from usdcraft.pipeline.trace import CodexTraceRecorder

CLAUDE_EXECUTABLE_ENV = "USDCRAFT_CLAUDE_BIN"
# The built-in tools the Author gets. No web access, no sub-agents, no notebooks.
CLAUDE_AUTHOR_TOOLS: tuple[str, ...] = ("Bash", "Read", "Write", "Edit", "Glob", "Grep")
CLAUDE_FILE_TOOLS: tuple[str, ...] = ("Read", "Write", "Edit", "Glob", "Grep")
# What `claude --effort` accepts (Claude Code 2.1.352).
CLAUDE_EFFORT_LEVELS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh", "max"})


def claude_executable(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    return str(env.get(CLAUDE_EXECUTABLE_ENV) or "").strip() or "claude"


def resolved_claude_executable(environ: Mapping[str, str] | None = None) -> str:
    """The configured Claude Code executable as an absolute path when it can be found."""

    env = os.environ if environ is None else environ
    configured = claude_executable(env)
    resolved = shutil.which(configured, path=env.get("PATH"))
    if resolved is not None:
        return str(Path(resolved).resolve())
    if "/" in configured or "\\" in configured:
        return str(Path(configured).expanduser().resolve())
    return configured


def build_claude_task_command(
    request: CodexTaskRequest,
    workspace: CodexTaskWorkspace,
    *,
    executable: str = "claude",
    allowed_shell_prefixes: Sequence[str] = (),
    read_only_dirs: Sequence[Path] = (),
) -> tuple[str, ...]:
    """Build the headless, restricted ``claude -p`` command for one authoring task.

    The task itself is not on the command line; it is written to the process's standard input.
    """

    if workspace.repo_root != request.repo_root:
        raise ValueError("Claude workspace and request use different repository roots.")
    if request.model is None:
        raise ValueError("Claude execution requires a resolved model.")
    if request.reasoning_effort not in CLAUDE_EFFORT_LEVELS:
        raise ValueError(
            f"Claude reasoning effort must be one of {sorted(CLAUDE_EFFORT_LEVELS)}, "
            f"not {request.reasoning_effort!r}."
        )
    resolved_read_only = tuple(Path(path).expanduser().resolve() for path in read_only_dirs)

    command = [
        executable,
        "--print",
        "--output-format",
        "stream-json",
        "--verbose",
        "--json-schema",
        json.dumps(CODEX_FINAL_SCHEMA, ensure_ascii=False),
        "--model",
        request.model,
        "--effort",
        request.reasoning_effort,
        "--no-session-persistence",
        # Ignores user/project/local settings and confines the file tools to the working
        # directories. Unlike --bare it keeps the user's normal sign-in.
        "--restricted",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--tools",
        ",".join(CLAUDE_AUTHOR_TOOLS),
        # Nothing may prompt in a headless run: what no rule allows is refused.
        "--permission-mode",
        "dontAsk",
        "--permission-prompts",
        "none",
    ]
    for path in resolved_read_only:
        command.extend(("--add-dir", str(path)))
    command.append("--allowedTools")
    command.extend(CLAUDE_FILE_TOOLS)
    command.extend(f"Bash({prefix}:*)" for prefix in allowed_shell_prefixes)
    if resolved_read_only:
        # --add-dir makes a directory readable and writable; these rules take the writing away.
        command.append("--disallowedTools")
        for path in resolved_read_only:
            # A rule path that starts with "//" is absolute.
            command.extend((f"Write(/{path}/**)", f"Edit(/{path}/**)"))
    return tuple(command)


def claude_task_preamble(
    *,
    attached_images: Sequence[Path],
    workspace_root: Path,
    allowed_shell_prefixes: Sequence[str],
    read_only_dirs: Sequence[Path],
    repo_root: Path | None = None,
) -> str:
    """The notes that adapt a task written for the Codex Author to this harness."""

    lines = ["HARNESS NOTES", "These notes take precedence over the task text below."]
    if attached_images:
        listed = ", ".join(
            f"`{_workspace_relative(path, workspace_root)}`" for path in attached_images
        )
        lines.append(
            "- No image is attached to this conversation. The images the task calls attached are "
            f"files in this workspace, in the same order: {listed}. Open each with the Read tool "
            "before you start, and open every returned image file the same way."
        )
    if allowed_shell_prefixes:
        listed = "; ".join(f"`{prefix} ...`" for prefix in allowed_shell_prefixes)
        lines.append(
            f"- The shell runs only these commands, from this workspace: {listed}. They may be "
            "chained with `&&`. Any other program, free-form Python, pipes and redirection are "
            "refused; do not retry a refused command, and do not treat a refusal as a blocker. "
            "Use Read, Glob and Grep to read files, and Write or Edit for model.py."
        )
    else:
        lines.append(
            "- No shell command is allowed. Use Read, Glob and Grep to read files, and Write or "
            "Edit for model.py."
        )
    if read_only_dirs:
        listed = ", ".join(f"`{Path(path)}`" for path in read_only_dirs)
        lines.append(
            f"- Reference files outside this workspace are readable, not writable, under: {listed}."
            + (
                f" A path the task gives relative to the repository, such as `sdk/...`, is under "
                f"`{repo_root}`."
                if repo_root is not None
                else ""
            )
        )
    lines.append(
        "- Finish with the structured final answer (status `complete` or `blocked`, and your "
        "summary). Write files only inside this workspace."
    )
    return "\n".join(lines) + "\n\n"


def _workspace_relative(path: Path, workspace_root: Path) -> str:
    resolved = Path(path).expanduser().resolve()
    try:
        return resolved.relative_to(Path(workspace_root).resolve()).as_posix()
    except ValueError:
        return str(resolved)


class ClaudeEventTranslator:
    """Translate Claude Code ``stream-json`` lines into Codex-shaped event lines.

    One Claude event becomes one or more Codex-shaped events (a message with two tool calls starts
    two items). The first of them carries the original event under ``claude_event``; an event with
    no Codex counterpart becomes ``claude.<type>`` so that nothing is dropped.
    """

    def __init__(self) -> None:
        self._open_items: dict[str, dict[str, Any]] = {}
        self.init_event: dict[str, Any] | None = None
        self.result_event: dict[str, Any] | None = None

    def translate_line(self, line: str) -> list[str]:
        try:
            event = json.loads(line)
        except (TypeError, ValueError):
            return [line]  # The recorder notes the parse error against the original text.
        if not isinstance(event, dict):
            return [line]
        derived = self._derive(event) or [{"type": f"claude.{event.get('type') or 'unknown'}"}]
        derived[0]["claude_event"] = event
        return [json.dumps(item, ensure_ascii=False) + "\n" for item in derived]

    def _derive(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            self.init_event = dict(event)
            return [{"type": "thread.started", "thread_id": event.get("session_id")}]
        if kind == "result":
            self.result_event = dict(event)
            failed = bool(event.get("is_error"))
            return [
                {"type": "turn.failed" if failed else "turn.completed", "usage": event.get("usage")}
            ]
        message = event.get("message")
        if not isinstance(message, dict):
            return []
        content = message.get("content")
        if not isinstance(content, list):
            return []
        message_id = str(message.get("id") or event.get("uuid") or "message")
        derived: list[dict[str, Any]] = []
        for index, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            block_type = block.get("type")
            if kind == "assistant" and block_type == "text":
                item = {
                    "id": f"{message_id}_text_{index}",
                    "type": "agent_message",
                    "text": str(block.get("text") or ""),
                    "status": "completed",
                }
                derived.append({"type": "item.completed", "item": item})
            elif kind == "assistant" and block_type == "tool_use":
                item = self._item_for_tool_use(block)
                self._open_items[str(item["id"])] = item
                derived.append({"type": "item.started", "item": {**item, "status": "in_progress"}})
            elif kind == "user" and block_type == "tool_result":
                derived.append({"type": "item.completed", "item": self._item_for_result(block)})
        return derived

    @staticmethod
    def _item_for_tool_use(block: Mapping[str, Any]) -> dict[str, Any]:
        item_id = str(block.get("id") or "")
        name = str(block.get("name") or "unknown")
        raw_arguments = block.get("input")
        arguments: dict[str, Any] = raw_arguments if isinstance(raw_arguments, dict) else {}
        if name == "Bash":
            return {
                "id": item_id,
                "type": "command_execution",
                "command": str(arguments.get("command") or ""),
            }
        if name in {"Write", "Edit"}:
            change = {
                "path": str(arguments.get("file_path") or ""),
                "kind": "add" if name == "Write" else "update",
            }
            return {"id": item_id, "type": "file_change", "tool": name, "changes": [change]}
        return {"id": item_id, "type": "tool_call", "tool": name, "arguments": arguments}

    def _item_for_result(self, block: Mapping[str, Any]) -> dict[str, Any]:
        item_id = str(block.get("tool_use_id") or "")
        item = dict(self._open_items.pop(item_id, {"id": item_id, "type": "tool_call"}))
        failed = bool(block.get("is_error"))
        item["status"] = "failed" if failed else "completed"
        output = _tool_result_text(block.get("content"))
        if item["type"] == "command_execution":
            item["aggregated_output"] = output
            # Claude Code reports success or failure, not the exit status.
            item["exit_code"] = None if failed else 0
        elif failed:
            item["error"] = output
        return item


def _tool_result_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "text":
            parts.append(str(part.get("text") or ""))
        elif isinstance(part, dict):
            parts.append(f"[{part.get('type') or 'content'}]")
    return "\n".join(parts)


def claude_run_summary(stdout: str) -> dict[str, Any]:
    """What the stored event log says about the run: model, turns, cost, refusals.

    ``stdout`` is the translated event log of a finished run (``CodexRunResult.stdout``).
    """

    init: Mapping[str, Any] = {}
    result: Mapping[str, Any] = {}
    for line in stdout.splitlines():
        try:
            event = json.loads(line).get("claude_event")
        except (AttributeError, TypeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "system" and event.get("subtype") == "init":
            init = event
        elif event.get("type") == "result":
            result = event
    denials = result.get("permission_denials")
    return {
        "cli_version": init.get("claude_code_version"),
        "model": init.get("model"),
        "num_turns": result.get("num_turns"),
        "total_cost_usd": result.get("total_cost_usd"),
        "usage": result.get("usage"),
        "permission_denials": [
            {"tool": item.get("tool_name"), "input": item.get("tool_input")}
            for item in denials
            if isinstance(item, dict)
        ]
        if isinstance(denials, list)
        else [],
    }


def run_claude_task(
    request: CodexTaskRequest,
    workspace: CodexTaskWorkspace,
    *,
    prompt: str,
    attached_images: Sequence[Path] = (),
    executable: str | None = None,
    env_overrides: Mapping[str, str] | None = None,
    process_runner: ProcessRunner = _default_process_runner,
    workspace_environment_variable: str = "USDCRAFT_AUTHOR_WORKSPACE",
    unavailable_message: str = "Claude authoring requires the `claude` executable.",
    allowed_shell_prefixes: Sequence[str] = (),
    read_only_dirs: Sequence[Path] = (),
) -> CodexRunResult:
    """Run one headless Claude Code authoring process; the counterpart of ``run_codex_task``.

    Like the Codex arm, the process has no deadline.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("run_claude_task requires a non-empty task.")
    prompt_text = (
        claude_task_preamble(
            attached_images=attached_images,
            workspace_root=workspace.root,
            allowed_shell_prefixes=allowed_shell_prefixes,
            read_only_dirs=read_only_dirs,
            repo_root=request.repo_root,
        )
        + prompt
    )
    workspace.write_task(prompt_text)
    workspace.write_codex_schema(CODEX_FINAL_SCHEMA)
    command = build_claude_task_command(
        request,
        workspace,
        executable=executable or claude_executable(),
        allowed_shell_prefixes=allowed_shell_prefixes,
        read_only_dirs=read_only_dirs,
    )
    env = _build_environment(
        request,
        workspace,
        env_overrides,
        workspace_environment_variable=workspace_environment_variable,
    )

    uses_streaming_runner = process_runner is _default_process_runner
    trace = CodexTraceRecorder(
        workspace,
        capture_mode="streaming" if uses_streaming_runner else "buffered_fallback",
        trace_prefix="claude",
    )
    translator = ClaudeEventTranslator()
    translated: list[str] = []

    def observe_stdout(line: str, observed_monotonic: float, observed_at: datetime) -> None:
        for translated_line in translator.translate_line(line):
            translated.append(translated_line)
            trace.observe_stdout_line(translated_line, observed_monotonic, observed_at)

    trace.start_process(
        command=command,
        cwd=workspace.root,
        timeout_seconds=None,
        task_text=prompt_text,
    )
    started_at = time.monotonic()
    try:
        if uses_streaming_runner:
            process_result = _run_streaming_process(
                command,
                stdin_text=prompt_text,
                cwd=workspace.root,
                timeout_seconds=None,
                env=env,
                stdout_observer=observe_stdout,
                stderr_observer=trace.observe_stderr_line,
                spawn_observer=trace.observe_process_spawned,
                observer_timeout_callback=trace.report_observer_timeout,
            )
        else:
            process_result = process_runner(
                command,
                stdin_text=prompt_text,
                cwd=workspace.root,
                timeout_seconds=None,
                env=env,
            )
            for line in _stream_text(process_result.stdout).splitlines(keepends=True):
                observe_stdout(line, time.monotonic(), datetime.now().astimezone())
            for line in _stream_text(process_result.stderr).splitlines(keepends=True):
                trace.observe_stderr_line(line, time.monotonic(), datetime.now().astimezone())
    except FileNotFoundError as exc:
        trace.finish_process(
            outcome="executable_unavailable",
            returncode=None,
            elapsed_seconds=time.monotonic() - started_at,
            error=str(exc),
        )
        raise CodexUnavailableError(unavailable_message) from exc
    except BaseException as exc:
        trace.finish_process(
            outcome="runner_error",
            returncode=None,
            elapsed_seconds=time.monotonic() - started_at,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    elapsed_seconds = time.monotonic() - started_at

    process_result = ProcessResult(
        returncode=int(process_result.returncode),
        # The stored event log is the translated stream the trace offsets refer to.
        stdout="".join(translated),
        stderr=_stream_text(process_result.stderr),
    )
    trace.finish_process(
        outcome="exited" if process_result.returncode == 0 else "nonzero_exit",
        returncode=process_result.returncode,
        elapsed_seconds=elapsed_seconds,
    )
    workspace.write_codex_logs(stdout=process_result.stdout, stderr=process_result.stderr)

    result_event = translator.result_event
    reported = str((result_event or {}).get("result") or "").strip()
    if process_result.returncode != 0:
        details = reported or process_result.stderr.strip() or "(no output)"
        raise CodexExecutionError(
            f"Claude exited with status {process_result.returncode}: {details[-4_000:]}"
        )
    if result_event is None:
        raise CodexExecutionError("Claude ended without a result event.")
    if result_event.get("is_error"):
        raise CodexExecutionError(f"Claude reported an error: {reported or '(no message)'}")
    structured = result_event.get("structured_output")
    if not isinstance(structured, dict):
        raise CodexExecutionError(
            "Claude did not return its structured final response"
            + (f": {reported[-2_000:]}" if reported else ".")
        )
    workspace.codex_last_message_path.write_text(
        json.dumps(structured, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    final_message = _parse_final_message(workspace.codex_last_message_path)
    return CodexRunResult(
        command=command,
        returncode=process_result.returncode,
        stdout=process_result.stdout,
        stderr=process_result.stderr,
        elapsed_seconds=elapsed_seconds,
        final_message=final_message,
    )


__all__ = [
    "CLAUDE_AUTHOR_TOOLS",
    "CLAUDE_EFFORT_LEVELS",
    "CLAUDE_EXECUTABLE_ENV",
    "ClaudeEventTranslator",
    "build_claude_task_command",
    "claude_executable",
    "claude_run_summary",
    "claude_task_preamble",
    "run_claude_task",
]
