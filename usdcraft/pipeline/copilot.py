# SPDX-License-Identifier: Apache-2.0

"""Run one Reconstruction Author through the GitHub Copilot CLI."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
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

COPILOT_EXECUTABLE_ENV = "USDCRAFT_COPILOT_BIN"
COPILOT_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
COPILOT_AUTHOR_TOOLS: tuple[str, ...] = ("bash", "read", "write", "edit", "glob", "grep")
COPILOT_MAX_AI_CREDITS = 30
COPILOT_USAGE_FILENAME = "copilot_usage.json"
_PROMPT_ARG_LIMIT_BYTES = 100_000
_SECRET_ENV_NAME = re.compile(
    r"(?:^|_)(?:API_KEY|ACCESS_KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL|PRIVATE_KEY)(?:_|$)",
    re.IGNORECASE,
)


def copilot_executable(environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    return str(env.get(COPILOT_EXECUTABLE_ENV) or "").strip() or "copilot"


def _secret_environment_names(environ: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(sorted(name for name in environ if _SECRET_ENV_NAME.search(name)))


def _usage_path(workspace: CodexTaskWorkspace) -> Path:
    return Path(workspace.codex_stdout_path).parent / COPILOT_USAGE_FILENAME


def _require_linux_sandbox(environ: Mapping[str, str]) -> None:
    if not sys.platform.startswith("linux"):
        return
    bwrap = shutil.which("bwrap", path=environ.get("PATH"))
    if bwrap is None:
        raise CodexExecutionError(
            "GitHub Copilot shell tools require bwrap >= 0.5.0 on Linux; "
            "install the Copilot sandbox prerequisites before starting a run "
            "(see `copilot help sandbox`). No prompt was submitted."
        )
    try:
        version_result = subprocess.run(
            [bwrap, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env={"PATH": environ.get("PATH", "")},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CodexExecutionError(
            f"Could not verify the required bwrap sandbox executable: {exc}"
        ) from exc
    match = re.search(
        r"\b(\d+)\.(\d+)\.(\d+)\b", f"{version_result.stdout} {version_result.stderr}"
    )
    if version_result.returncode != 0 or match is None:
        raise CodexExecutionError(
            "Could not verify bwrap >= 0.5.0; install the Copilot sandbox prerequisites "
            "(see `copilot help sandbox`). No prompt was submitted."
        )
    if tuple(map(int, match.groups())) < (0, 5, 0):
        raise CodexExecutionError(
            f"GitHub Copilot requires bwrap >= 0.5.0; found {match.group(0)}. "
            "No prompt was submitted."
        )
    if shutil.which("slirp4netns", path=environ.get("PATH")) is None:
        raise CodexExecutionError(
            "GitHub Copilot's default Linux sandbox requires slirp4netns for network "
            "isolation; install the Copilot sandbox prerequisites "
            "(see `copilot help sandbox`). No prompt was submitted."
        )


def build_copilot_task_command(
    request: CodexTaskRequest,
    workspace: CodexTaskWorkspace,
    *,
    prompt: str,
    attached_images: Sequence[Path] = (),
    executable: str = "copilot",
    allowed_shell_prefixes: Sequence[str] = (),
    secret_env_vars: Sequence[str] = (),
) -> tuple[str, ...]:
    """Build a non-interactive Copilot command with workspace and sandbox constraints."""

    if workspace.repo_root != request.repo_root:
        raise ValueError("Copilot workspace and request use different repository roots.")
    if request.model is None:
        raise ValueError("Copilot execution requires a resolved model.")
    if request.reasoning_effort not in COPILOT_REASONING_EFFORTS:
        raise ValueError(
            "Copilot reasoning effort must be one of "
            f"{', '.join(sorted(COPILOT_REASONING_EFFORTS))}, "
            f"not {request.reasoning_effort!r}."
        )
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("build_copilot_task_command requires a non-empty prompt.")

    resolved_images = tuple(Path(path).expanduser().resolve() for path in attached_images)
    for path in resolved_images:
        if not path.is_file():
            raise FileNotFoundError(f"Copilot attached image is missing: {path}")

    workspace_root = Path(workspace.root).resolve()
    run_dir = Path(workspace.codex_stdout_path).parent.resolve()
    command = [
        executable,
        "-C",
        str(workspace_root),
        "-p",
        prompt,
        "--output-format",
        "json",
        "--model",
        request.model,
        "--reasoning-effort",
        request.reasoning_effort,
        "--max-ai-credits",
        str(COPILOT_MAX_AI_CREDITS),
        "--usage-output-file",
        str(run_dir / COPILOT_USAGE_FILENAME),
        "--log-dir",
        str(run_dir / "copilot-logs"),
        "--no-custom-instructions",
        "--no-ask-user",
        "--disable-builtin-mcps",
        "--no-auto-update",
        "--no-bash-env",
        "--sync-session=off",
        "--disable-client-telemetry",
        "--sandbox",
        "--disallow-temp-dir",
        "--available-tools",
        *COPILOT_AUTHOR_TOOLS,
    ]
    for path in resolved_images:
        command.extend(("--attachment", str(path)))
    selected_secret_names = tuple(name for name in secret_env_vars if name)
    if selected_secret_names:
        command.extend(("--secret-env-vars", *selected_secret_names))
    rules = [
        f"read({workspace_root}/**)",
        f"write({workspace_root}/**)",
        *(f"shell({prefix}:*)" for prefix in allowed_shell_prefixes if str(prefix).strip()),
    ]
    for rule in rules:
        command.extend(("--allow-tool", rule))
    return tuple(command)


def copilot_task_preamble(
    *,
    attached_images: Sequence[Path],
    workspace_root: Path,
    final_path: Path,
    allowed_shell_prefixes: Sequence[str],
) -> str:
    lines = ["HARNESS NOTES", "These notes take precedence over the task text below."]
    if attached_images:
        listed = ", ".join(
            f"`{_workspace_relative(path, workspace_root)}`" for path in attached_images
        )
        lines.append(
            "- The task's attached images are attached to this prompt in the same order: "
            f"{listed}. Use them as the visual evidence described in the task."
        )
    if allowed_shell_prefixes:
        listed = "; ".join(f"`{prefix} ...`" for prefix in allowed_shell_prefixes)
        lines.append(
            f"- Shell commands are available only inside the required OS-level sandbox and only "
            f"with these prefixes: {listed}. Do not run free-form Python, another executable, or "
            "a shell command that the permission rules refuse. If the sandbox is unavailable, "
            "do not retry without it; return a blocked result."
        )
    else:
        lines.append("- No shell command is allowed.")
    lines.extend(
        [
            "- Write only within this run's workspace. The complete task is in TASK.md if the "
            "initial prompt asks you to read it.",
            "- Finish by writing one JSON object with exactly `status` (`complete` or `blocked`) "
            "and a non-empty `summary` to "
            f"`{_workspace_relative(final_path, workspace_root)}` using a file tool. Do not rely "
            "on the CLI's final prose as the machine-readable result.",
        ]
    )
    return "\n".join(lines) + "\n\n"


def _workspace_relative(path: Path, workspace_root: Path) -> str:
    resolved = Path(path).expanduser().resolve()
    try:
        return resolved.relative_to(Path(workspace_root).resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, dict) else {}


def _event_data(event: Mapping[str, Any]) -> Mapping[str, Any]:
    data = event.get("data")
    return data if isinstance(data, dict) else event


def _first_value(mapping: Mapping[str, Any], *names: str) -> object:
    for name in names:
        value = mapping.get(name)
        if value is not None:
            return value
    return None


def _sandbox_applied(data: Mapping[str, Any]) -> bool | None:
    value = _first_value(data, "sandboxApplied", "sandbox_applied")
    if value is None:
        telemetry = _mapping(data.get("toolTelemetry"))
        properties = _mapping(telemetry.get("properties"))
        value = _first_value(properties, "sandboxApplied", "sandbox_applied")
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "false"}:
            return normalized == "true"
    return None


def _tool_output(data: Mapping[str, Any]) -> str:
    value = _first_value(data, "result", "output", "content", "message")
    if isinstance(value, dict):
        value = _first_value(value, "content", "text", "message", "output")
    return _text(value)


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


class CopilotEventTranslator:
    """Translate Copilot JSONL events for the shared trace recorder, retaining originals."""

    def __init__(self) -> None:
        self._open_items: dict[str, dict[str, Any]] = {}
        self.session_event: dict[str, Any] | None = None
        self.result_event: dict[str, Any] | None = None
        self.error_message: str | None = None
        self.failed = False
        self._shell_sandbox_status: dict[str, bool | None] = {}
        self.tool_call_count = 0

    @property
    def shell_sandbox_applied_to_all(self) -> bool:
        return all(value is True for value in self._shell_sandbox_status.values())

    def translate_line(self, line: str) -> list[str]:
        try:
            event = json.loads(line)
        except (TypeError, ValueError):
            return [line]
        if not isinstance(event, dict):
            return [line]
        derived = self._derive(event) or [{"type": f"copilot.{event.get('type') or 'unknown'}"}]
        derived[0]["copilot_event"] = event
        return [json.dumps(item, ensure_ascii=False) + "\n" for item in derived]

    def _derive(self, event: Mapping[str, Any]) -> list[dict[str, Any]]:
        kind = str(event.get("type") or "unknown")
        data = _event_data(event)
        if kind == "session.start":
            self.session_event = dict(event)
            session_id = _first_value(data, "sessionId", "session_id", "id")
            return [{"type": "thread.started", "thread_id": session_id}]
        if kind in {"session.error", "error"}:
            self.failed = True
            self.error_message = _text(_first_value(data, "message", "error", "content"))
            return [{"type": "turn.failed", "error": self.error_message}]
        if kind in {"result", "assistant.turn_end", "assistant.turn_complete"}:
            self.result_event = dict(event)
            failed = (
                data.get("success") is False
                or bool(data.get("is_error"))
                or str(data.get("status") or "").lower() in {"error", "failed"}
            )
            if failed:
                self.failed = True
                self.error_message = _text(
                    _first_value(data, "message", "error", "content", "result")
                )
            return [{"type": "turn.failed" if failed else "turn.completed"}]
        if kind in {"assistant.message", "assistant.message_delta"}:
            message_id = str(_first_value(data, "messageId", "message_id", "id") or "message")
            text = _text(_first_value(data, "content", "message", "text", "deltaContent", "delta"))
            return [
                {
                    "type": "item.completed",
                    "item": {
                        "id": message_id,
                        "type": "agent_message",
                        "text": text,
                        "status": "completed",
                    },
                }
            ]
        if kind == "assistant.turn_start":
            return [{"type": "turn.started"}]
        if kind == "tool.execution_start":
            item = self._item_for_start(data)
            item_id = str(item["id"])
            self._open_items[item_id] = item
            tool_name = str(_first_value(data, "toolName", "tool_name", "name") or "").lower()
            if tool_name in {"bash", "shell"}:
                self._shell_sandbox_status[item_id] = _sandbox_applied(data)
            self.tool_call_count += 1
            return [{"type": "item.started", "item": {**item, "status": "in_progress"}}]
        if kind == "tool.execution_complete":
            return [{"type": "item.completed", "item": self._item_for_complete(data)}]
        return []

    def _item_for_start(self, data: Mapping[str, Any]) -> dict[str, Any]:
        tool_name = str(_first_value(data, "toolName", "tool_name", "name") or "unknown")
        call_id = str(_first_value(data, "toolCallId", "tool_call_id", "id") or "")
        arguments = _mapping(_first_value(data, "arguments", "toolArgs", "input", "args"))
        if tool_name.lower() in {"bash", "shell"}:
            command = _text(_first_value(arguments, "command", "script"))
            return {"id": call_id, "type": "command_execution", "command": command}
        if tool_name.lower() in {"write", "edit"}:
            path = _text(_first_value(arguments, "file_path", "path", "filePath"))
            change = {"path": path, "kind": "add" if tool_name.lower() == "write" else "update"}
            return {
                "id": call_id,
                "type": "file_change",
                "tool": tool_name,
                "changes": [change],
            }
        return {
            "id": call_id,
            "type": "tool_call",
            "tool": tool_name,
            "arguments": dict(arguments),
        }

    def _item_for_complete(self, data: Mapping[str, Any]) -> dict[str, Any]:
        call_id = str(_first_value(data, "toolCallId", "tool_call_id", "id") or "")
        fallback = self._item_for_start(data)
        item = dict(self._open_items.pop(call_id, fallback))
        success = data.get("success")
        shell_execution = _mapping(data.get("shellExecution"))
        exit_code = _first_value(data, "exitCode", "exit_code")
        if not isinstance(exit_code, int):
            exit_code = _first_value(shell_execution, "exitCode", "exit_code")
        failed = (
            success is False
            or bool(data.get("is_error"))
            or (isinstance(exit_code, int) and exit_code != 0)
        )
        item["status"] = "failed" if failed else "completed"
        output = _tool_output(data)
        if item["type"] == "command_execution":
            item["aggregated_output"] = output
            item["exit_code"] = (
                exit_code if isinstance(exit_code, int) else (0 if not failed else None)
            )
            applied = _sandbox_applied(data)
            if applied is not None:
                self._shell_sandbox_status[call_id] = applied
            if "cannot start sandboxed command" in output.lower():
                self.failed = True
                self.error_message = output
        elif failed:
            item["error"] = output
        return item


def copilot_run_summary(stdout: str, usage_path: Path) -> dict[str, Any]:
    """Summarize the served model, CLI version, tool count and captured usage."""

    session: Mapping[str, Any] = {}
    model: object = None
    tool_calls = 0
    for line in stdout.splitlines():
        try:
            event = json.loads(line).get("copilot_event")
        except (AttributeError, TypeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue
        kind = str(event.get("type") or "")
        data = _event_data(event)
        if kind == "session.start":
            session = data
            model = _first_value(data, "model", "selectedModel", "modelId", "model_id")
        elif kind in {"session.model_change", "model.change"}:
            model = _first_value(data, "model", "selectedModel", "modelId", "model_id") or model
        elif kind == "tool.execution_start":
            tool_calls += 1
    if not usage_path.is_file():
        raise CodexExecutionError(f"Copilot did not write its usage report: {usage_path}")
    try:
        usage = json.loads(usage_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CodexExecutionError(f"Copilot usage report is not valid JSON: {usage_path}") from exc
    if not isinstance(usage, dict):
        raise CodexExecutionError("Copilot usage report must be a JSON object.")
    return {
        "cli_version": _first_value(session, "copilotVersion", "version", "cliVersion"),
        "model": model,
        "session_id": _first_value(session, "sessionId", "session_id", "id"),
        "tool_call_count": tool_calls,
        "usage": usage,
    }


def run_copilot_task(
    request: CodexTaskRequest,
    workspace: CodexTaskWorkspace,
    *,
    prompt: str,
    attached_images: Sequence[Path] = (),
    executable: str | None = None,
    env_overrides: Mapping[str, str] | None = None,
    process_runner: ProcessRunner = _default_process_runner,
    workspace_environment_variable: str = "USDCRAFT_AUTHOR_WORKSPACE",
    unavailable_message: str = "Copilot authoring requires the `copilot` executable.",
    allowed_shell_prefixes: Sequence[str] = (),
) -> CodexRunResult:
    """Run a bounded, sandbox-required Copilot authoring process."""

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("run_copilot_task requires a non-empty task.")
    task_text = (
        copilot_task_preamble(
            attached_images=attached_images,
            workspace_root=workspace.root,
            final_path=workspace.codex_last_message_path,
            allowed_shell_prefixes=allowed_shell_prefixes,
        )
        + prompt
    )
    env = _build_environment(
        request,
        workspace,
        env_overrides,
        workspace_environment_variable=workspace_environment_variable,
    )
    uses_streaming_runner = process_runner is _default_process_runner
    if uses_streaming_runner:
        _require_linux_sandbox(env)
    workspace.write_task(task_text)
    workspace.write_codex_schema(CODEX_FINAL_SCHEMA)

    usage_path = _usage_path(workspace)
    log_dir = usage_path.parent / "copilot-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    command_prompt = task_text
    if len(task_text.encode("utf-8")) > _PROMPT_ARG_LIMIT_BYTES:
        command_prompt = (
            "Read TASK.md in this workspace and follow it exactly. "
            "Use its required final-response file and schema."
        )
    command = build_copilot_task_command(
        request,
        workspace,
        prompt=command_prompt,
        attached_images=attached_images,
        executable=executable or copilot_executable(env),
        allowed_shell_prefixes=allowed_shell_prefixes,
        secret_env_vars=_secret_environment_names(env),
    )

    trace = CodexTraceRecorder(
        workspace,
        capture_mode="streaming" if uses_streaming_runner else "buffered_fallback",
        trace_prefix="copilot",
    )
    translator = CopilotEventTranslator()
    translated: list[str] = []

    def observe_stdout(line: str, observed_monotonic: float, observed_at: datetime) -> None:
        for translated_line in translator.translate_line(line):
            translated.append(translated_line)
            trace.observe_stdout_line(translated_line, observed_monotonic, observed_at)

    trace.start_process(
        command=command,
        cwd=workspace.root,
        timeout_seconds=None,
        task_text=task_text,
    )
    started_at = time.monotonic()
    try:
        if uses_streaming_runner:
            process_result = _run_streaming_process(
                command,
                stdin_text="",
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
                stdin_text="",
                cwd=workspace.root,
                timeout_seconds=None,
                env=env,
            )
            for line in _stream_text(process_result.stdout).splitlines(keepends=True):
                observe_stdout(line, time.monotonic(), datetime.now(timezone.utc))
            for line in _stream_text(process_result.stderr).splitlines(keepends=True):
                trace.observe_stderr_line(line, time.monotonic(), datetime.now(timezone.utc))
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
        stdout="".join(translated),
        stderr=_stream_text(process_result.stderr),
    )
    trace.finish_process(
        outcome="exited" if process_result.returncode == 0 else "nonzero_exit",
        returncode=process_result.returncode,
        elapsed_seconds=elapsed_seconds,
    )
    workspace.write_codex_logs(stdout=process_result.stdout, stderr=process_result.stderr)

    if process_result.returncode != 0:
        details = (process_result.stderr or process_result.stdout or "(no output)").strip()
        raise CodexExecutionError(
            f"Copilot exited with status {process_result.returncode}: {details[-4_000:]}"
        )
    if translator.failed:
        detail = translator.error_message or "(no message)"
        raise CodexExecutionError(f"Copilot reported an error: {detail[-4_000:]}")
    if not translator.shell_sandbox_applied_to_all:
        raise CodexExecutionError(
            "Copilot did not confirm OS sandbox enforcement for every shell tool call."
        )

    # Validate that the requested report is parseable before promoting it into runtime metadata.
    copilot_run_summary(process_result.stdout, usage_path)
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
    "COPILOT_AUTHOR_TOOLS",
    "COPILOT_EXECUTABLE_ENV",
    "COPILOT_MAX_AI_CREDITS",
    "COPILOT_REASONING_EFFORTS",
    "COPILOT_USAGE_FILENAME",
    "CopilotEventTranslator",
    "build_copilot_task_command",
    "copilot_executable",
    "copilot_run_summary",
    "copilot_task_preamble",
    "run_copilot_task",
]
