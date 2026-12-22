# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hmac
import json
import shlex
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from storage.layout import StorageLayout
from storage.record_mutations import recover_pending_promotions
from storage.repo import StorageRepo
from usdcraft._images import validate_decodable_image
from usdcraft.compile import compile_model
from usdcraft.generation.candidate_render import inspection_summary
from usdcraft.generation.codex import run_codex
from usdcraft.generation.contract import AuthorCli, GenerationPreflight, GenerationRequest
from usdcraft.generation.default_prompt import resolve_generation_prompt
from usdcraft.generation.observation import (
    ImageObservationError,
    render_inventory_for_prompt,
    run_generation_image_observation,
)
from usdcraft.generation.persist import (
    AGENT_CLI_AUTHORING_IDENTITY,
    REVISION_ID,
    persist_generation,
)
from usdcraft.generation.prompt import build_generation_prompt
from usdcraft.generation.workspace import GenerationWorkspace, create_generation_workspace
from usdcraft.pipeline.contracts import CodexCompletionStatus
from usdcraft.pipeline.execution import compile_author_output
from usdcraft.pipeline.hashing import sha256_bytes, sha256_file
from usdcraft.pipeline.refusal import AuthorBlockedError, write_refusal
from usdcraft.pipeline.runtime import _codex_executable, resolve_codex_runtime
from usdcraft.pipeline.sdk_context import PRELOADED_SDK_DOC_PATHS
from usdcraft.stagetime import STAGE_TRACE_FILENAME, StageTimer
from usdcraft.training.record import annotate_promoted_record


class GenerationBlockedError(AuthorBlockedError):
    def __init__(
        self, summary: str, workspace_dir: Path, *, refusal_path: Path | None = None
    ) -> None:
        super().__init__(
            f"Codex reported a blocker: {summary} (workspace: {workspace_dir})",
            summary=summary,
            workspace_dir=workspace_dir,
            refusal_path=refusal_path,
        )


def record_generation_refusal(
    *,
    repo_root: Path,
    arm: str,
    run_id: str,
    prompt: str,
    image_path: Path | None,
    label: str | None,
    reason: str,
    model: str | None,
    reasoning_effort: str | None,
    workspace_dir: Path,
) -> Path | None:
    """Write the non-canonical refusal note of one blocked Generation run (both arms)."""

    return write_refusal(
        StorageLayout(repo_root).refusals_dir("generation"),
        product="generation",
        arm=arm,
        run_id=run_id,
        request={"prompt": prompt, "image_path": image_path, "label": label},
        reason=reason,
        model=model,
        reasoning_effort=reasoning_effort,
        workspace_dir=workspace_dir,
    )


class GenerationApprovalError(RuntimeError):
    pass


class GenerationAuthorCliError(ValueError):
    """The request asks an agent-CLI arm for something that arm does not support."""


_AUTHOR_CLI_NAMES = {"codex": "Codex", "claude": "Claude Code"}


def _pipeline_label(author_cli: str) -> str:
    return "Generation " + _AUTHOR_CLI_NAMES.get(author_cli, author_cli).split()[0]


def _author_cli_executable(author_cli: str, environ: Mapping[str, str] | None) -> str:
    if author_cli == "codex":
        return _codex_executable(environ)
    if author_cli != "claude":
        raise GenerationAuthorCliError(f"Unknown Generation author CLI: {author_cli!r}.")
    from usdcraft.pipeline.claude import resolved_claude_executable

    return resolved_claude_executable(environ)


def _require_supported_by_author_cli(
    author_cli: str,
    *,
    model: str | None,
    reasoning: str | None,
    image_observation: bool,
) -> None:
    """Refuse, before anything runs, what a non-Codex agent-CLI arm lacks.

    Model selection from Codex's own state and the image-observation Agent start Codex themselves;
    they are refused instead of silently run through Codex.
    """

    if author_cli == "codex":
        return
    command = f"generation-{author_cli}"
    if model is None or reasoning is None:
        raise GenerationAuthorCliError(f"{command} requires both --model and --reasoning.")
    if image_observation:
        raise GenerationAuthorCliError(f"{command} does not support --image-observation yet.")
    if author_cli == "claude":
        from usdcraft.pipeline.claude import CLAUDE_EFFORT_LEVELS

        if reasoning not in CLAUDE_EFFORT_LEVELS:
            raise GenerationAuthorCliError(
                f"{command} --reasoning must be one of {sorted(CLAUDE_EFFORT_LEVELS)}, "
                f"got {reasoning!r}."
            )


class GenerationInputChangedError(RuntimeError):
    pass


@dataclass(slots=True, frozen=True)
class GenerationFailureContext:
    """Diagnostic identity for a failure that happened after workspace creation."""

    run_id: str
    workspace_dir: Path


@dataclass(slots=True, frozen=True)
class GenerationResult:
    status: str
    record_id: str
    record_dir: Path
    model_path: Path
    workspace_dir: Path | None
    warnings: tuple[str, ...]
    run_id: str | None = None
    # The arm's provider identity: ``codex-cli`` (Codex arm) or the Provider arm's endpoint
    # (``openai`` or ``nvidia``).
    provider: str = "codex-cli"

    def to_dict(self) -> dict[str, Any]:
        """The single-item result keys shared with Reconstruction (both arms)."""

        return {
            "status": self.status,
            "pipeline": "generation",
            "provider": self.provider,
            "run_id": self.run_id,
            "record_id": self.record_id,
            "record_dir": str(self.record_dir),
            "model_path": str(self.model_path),
            "workspace_dir": str(self.workspace_dir) if self.workspace_dir is not None else None,
            "warnings": list(self.warnings),
        }


def fingerprint_generation_preflight(preflight: GenerationPreflight) -> str:
    payload = json.dumps(
        preflight.fingerprint_payload(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(payload)


def preflight_generation(
    *,
    repo_root: Path,
    prompt: str | None = None,
    image: Path | None = None,
    model: str | None = None,
    reasoning: str | None = None,
    label: str | None = None,
    keep_workspace: bool = False,
    image_observation: bool = False,
    scaffold_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    codex_home: Path | None = None,
    author_cli: AuthorCli = "codex",
) -> GenerationPreflight:
    """Build one fully resolved, zero-write Generation plan for user approval."""

    _require_supported_by_author_cli(
        author_cli,
        model=model,
        reasoning=reasoning,
        image_observation=image_observation,
    )
    repo_root = Path(repo_root).expanduser().resolve()
    resolved_image = Path(image).expanduser().resolve() if image is not None else None
    if resolved_image is not None:
        validate_decodable_image(resolved_image, label="Generation inspiration image")
    resolved_prompt = resolve_generation_prompt(
        prompt=prompt,
        image_path=resolved_image,
    )
    runtime = resolve_codex_runtime(
        model=model,
        reasoning_effort=reasoning,
        environ=environ,
        codex_home=codex_home,
    )
    request = GenerationRequest(
        prompt=resolved_prompt,
        repo_root=repo_root,
        image_path=resolved_image,
        model=runtime.model_id,
        reasoning_effort=runtime.reasoning_effort,
        runtime_source=runtime.runtime_source,
        selection_source=runtime.selection_source,
        image_observation=image_observation,
    )
    resolved_scaffold = Path(scaffold_path or repo_root / "scaffold.py").expanduser().resolve()
    if not resolved_scaffold.is_file():
        raise FileNotFoundError(f"Generation scaffold not found: {resolved_scaffold}")
    normalized_label = str(label).strip() if label is not None else None
    if normalized_label == "":
        normalized_label = None
    image_sha256 = sha256_file(request.image_path) if request.image_path is not None else None
    draft = GenerationPreflight(
        request=request,
        label=normalized_label,
        keep_workspace=bool(keep_workspace),
        scaffold_path=resolved_scaffold,
        scaffold_sha256=sha256_file(resolved_scaffold),
        image_sha256=image_sha256,
        codex_executable=_author_cli_executable(author_cli, environ),
        python_executable=str(Path(sys.executable).expanduser().absolute()),
        fingerprint="",
        author_cli=author_cli,
    )
    return replace(draft, fingerprint=fingerprint_generation_preflight(draft))


def _verify_staged_inputs(
    preflight: GenerationPreflight,
    *,
    workspace: GenerationWorkspace,
) -> None:
    if sha256_file(workspace.model_path) != preflight.scaffold_sha256:
        raise GenerationInputChangedError(
            "Generation scaffold changed after approval; run preflight again."
        )
    if preflight.image_sha256 is None:
        if workspace.input_image_path is not None:
            raise GenerationInputChangedError(
                "Generation input mode changed after approval; run preflight again."
            )
        return
    if workspace.input_image_path is None or not workspace.input_image_path.is_file():
        raise GenerationInputChangedError(
            "Generation inspiration image disappeared after approval; run preflight again."
        )
    if sha256_file(workspace.input_image_path) != preflight.image_sha256:
        raise GenerationInputChangedError(
            "Generation inspiration image changed after approval; run preflight again."
        )


def _attach_failure_context(
    exc: BaseException,
    *,
    workspace: GenerationWorkspace,
) -> None:
    """Annotate an existing exception without replacing its type, cause, or traceback."""

    workspace_dir = workspace.root
    try:
        setattr(exc, "generation_run_id", workspace.run_id)
        setattr(exc, "generation_workspace_dir", workspace_dir)
    except (AttributeError, TypeError):
        # Exception instances normally allow diagnostic attributes. Keep a standard note as a
        # defensive fallback for a custom exception that deliberately rejects them.
        exc.add_note(f"USDCraft Generation run_id: {workspace.run_id}")
        exc.add_note(f"USDCraft Generation workspace_dir: {workspace_dir}")


def generation_failure_context(exc: BaseException) -> GenerationFailureContext | None:
    """Return post-workspace diagnostic context attached by :func:`execute_generation`."""

    run_id = getattr(exc, "generation_run_id", None)
    workspace_dir = getattr(exc, "generation_workspace_dir", None)
    if isinstance(run_id, str) and run_id and isinstance(workspace_dir, Path):
        return GenerationFailureContext(run_id=run_id, workspace_dir=workspace_dir)

    note_run_id: str | None = None
    note_workspace: Path | None = None
    for note in getattr(exc, "__notes__", ()):
        if not isinstance(note, str):
            continue
        if note.startswith("USDCraft Generation run_id: "):
            note_run_id = note.removeprefix("USDCraft Generation run_id: ").strip()
        elif note.startswith("USDCraft Generation workspace_dir: "):
            value = note.removeprefix("USDCraft Generation workspace_dir: ").strip()
            if value:
                note_workspace = Path(value)
    if note_run_id and note_workspace is not None:
        return GenerationFailureContext(run_id=note_run_id, workspace_dir=note_workspace)
    return None


def execute_generation(
    *,
    preflight: GenerationPreflight,
    approved_fingerprint: str | None = None,
    direct: bool = False,
    run_id: str | None = None,
    batch_context: Mapping[str, Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> GenerationResult:
    """Execute one confirmed or explicitly direct preflight and promote only validated output.

    ``direct=True`` is the user's explicit authorization of immediate execution after input
    validation (``generation-codex --direct`` and every ``generation-codex-batch`` row); it
    replaces the fingerprint exchange and cannot be combined with ``approved_fingerprint``.
    """

    if direct and approved_fingerprint is not None:
        raise GenerationApprovalError(
            "Use direct execution or a confirmation fingerprint, not both."
        )
    expected_fingerprint = fingerprint_generation_preflight(preflight)
    if not hmac.compare_digest(preflight.fingerprint, expected_fingerprint):
        raise GenerationApprovalError("Generation preflight is internally inconsistent.")
    candidate = expected_fingerprint if direct else str(approved_fingerprint or "").strip()
    if not hmac.compare_digest(candidate, expected_fingerprint):
        raise GenerationApprovalError(
            "Generation approval does not match the current preflight; run preflight again."
        )

    request = preflight.request
    # Roll back any promotion a previous crashed run left half-committed before starting.
    promotion_recovery = recover_pending_promotions(StorageRepo(request.repo_root))
    author_cli = preflight.author_cli
    stage_timer = (
        StageTimer(pipeline=_pipeline_label(author_cli), log=progress)
        if progress is not None
        else StageTimer(pipeline=_pipeline_label(author_cli))
    )
    with stage_timer.stage("freeze"):
        workspace = create_generation_workspace(
            request,
            scaffold_path=preflight.scaffold_path,
            run_id=run_id,
        )
    stage_timer.attach_trace_path(workspace.root / STAGE_TRACE_FILENAME)
    try:
        try:
            _verify_staged_inputs(preflight, workspace=workspace)
        except BaseException:
            # An approval-input mismatch is the one post-creation failure whose untrusted staged
            # copy is removed. It still receives the run identity and absolute attempted path.
            shutil.rmtree(workspace.root, ignore_errors=True)
            raise

        # Image observation is an optional clean-context vision reading of the staged inspiration
        # image. It is an external first reading for the Author, never binding: a failed or
        # blocked observation degrades the run to the Author-only reading with a warning, and
        # text-only runs skip the stage entirely.
        image_observation = None
        observation_warnings: list[str] = []
        if workspace.input_image_path is not None and request.image_observation:
            try:
                with stage_timer.stage("image_observation"):
                    image_observation = run_generation_image_observation(
                        image_path=workspace.input_image_path,
                        output_dir=workspace.root / "image_observation",
                        model=request.runtime.model_id,
                        reasoning_effort=request.runtime.reasoning_effort,
                        executable=preflight.codex_executable,
                    )
                shutil.copy2(
                    image_observation.inventory_path,
                    workspace.root / "image_observation.json",
                )
                shutil.copy2(
                    image_observation.manifest_path,
                    workspace.root / "image_observation_manifest.json",
                )
            except ImageObservationError as exc:
                observation_warnings.append(
                    f"Image observation degraded to the Author-only reading: {exc}"
                )

        # Use the exact Python environment that launched USDCraft. The Codex process inherits
        # PYTHONPATH from the runner, so this works from the isolated staging directory without
        # installing or copying another runtime.
        compile_command = (
            preflight.python_executable,
            "-m",
            "usdcraft.cli",
            "compile",
            str(workspace.model_path),
            "--output",
            str(workspace.build_dir),
            "--no-render",
        )
        check_command = (
            preflight.python_executable,
            "-m",
            "usdcraft.cli",
            "check",
            str(workspace.model_path),
        )
        task = build_generation_prompt(
            request,
            workspace,
            check_command=check_command,
            compile_command=compile_command,
            render_command=(preflight.python_executable, "-m", "usdcraft.cli", "generation-render"),
            agent_name=_AUTHOR_CLI_NAMES[author_cli],
            image_observation_text=(
                render_inventory_for_prompt(image_observation.inventory)
                if image_observation is not None
                else None
            ),
        )
        with stage_timer.stage("author"):
            if author_cli == "claude":
                from usdcraft.generation.claude import run_claude

                codex_result = run_claude(
                    request,
                    workspace,
                    prompt=task,
                    executable=preflight.codex_executable,
                    # The one program the task tells the Author to run: this USDCraft CLI.
                    allowed_shell_prefixes=(
                        shlex.join((preflight.python_executable, "-m", "usdcraft.cli")),
                    ),
                )
            else:
                codex_result = run_codex(
                    request,
                    workspace,
                    prompt=task,
                    executable=preflight.codex_executable,
                )
        if codex_result.final_message.status is CodexCompletionStatus.BLOCKED:
            summary = codex_result.final_message.summary
            raise GenerationBlockedError(
                summary,
                workspace.root,
                refusal_path=record_generation_refusal(
                    repo_root=request.repo_root,
                    arm=author_cli,
                    run_id=workspace.run_id,
                    prompt=request.prompt,
                    image_path=request.image_path,
                    label=preflight.label,
                    reason=summary,
                    model=request.runtime.model_id,
                    reasoning_effort=request.runtime.reasoning_effort,
                    workspace_dir=workspace.root,
                ),
            )

        # Both the Agent's authoring compile and this final Host pass disable rendering. Agent-side
        # compile is repair feedback; this clean pass is the mechanical/structural promotion gate.
        artifacts = compile_author_output(workspace, stage_timer, compile_runner=compile_model)
        runtime_report = {
            "returncode": codex_result.returncode,
            "elapsed_seconds": round(codex_result.elapsed_seconds, 6),
            "final_status": codex_result.final_message.status.value,
            "final_summary": codex_result.final_message.summary,
            "stage_timings": stage_timer.report(),
            "authorization": "direct" if direct else "fingerprint",
            # Batch membership when `generation-codex-batch` ran this item; None for a single run.
            "batch": dict(batch_context) if batch_context is not None else None,
            "candidate_render": {
                "enabled": True,
                "inspection": inspection_summary(workspace.root / "author_feedback"),
            },
            "preloaded_docs": list(PRELOADED_SDK_DOC_PATHS),
            "image_observation": (
                "external_inventory"
                if image_observation is not None
                else "no_image"
                if workspace.input_image_path is None
                else "author_only"
                if request.image_observation
                else "disabled"
            ),
        }
        if author_cli == "claude":
            from usdcraft.pipeline.claude import claude_run_summary

            runtime_report["author_cli"] = author_cli
            runtime_report["claude"] = claude_run_summary(codex_result.stdout)
        with stage_timer.stage("persist"):
            record_dir = persist_generation(
                repo_root=request.repo_root,
                run_id=workspace.run_id,
                prompt=request.prompt,
                image_path=workspace.input_image_path,
                label=preflight.label,
                runtime=request.runtime,
                workspace_dir=workspace.root,
                runtime_report=runtime_report,
                artifacts=artifacts,
                authoring_identity=AGENT_CLI_AUTHORING_IDENTITY[author_cli],
            )
        model_path = record_dir / "revisions" / REVISION_ID / "model.py"
        warnings = list(artifacts.warnings)
        warnings.extend(observation_warnings)
        for message in promotion_recovery.errors:
            warnings.append(f"Promotion recovery: {message}")
        warnings.extend(annotate_promoted_record(request.repo_root, record_dir.name))
        retained_workspace: Path | None = workspace.root
        if not preflight.keep_workspace:
            # The canonical record already exists; a cleanup failure must not fail the command.
            try:
                shutil.rmtree(workspace.root)
                retained_workspace = None
            except OSError as exc:
                warnings.append(
                    f"Promotion succeeded but the staging workspace could not be removed: "
                    f"{workspace.root} ({exc})"
                )

        return GenerationResult(
            status="generation_ready",
            record_id=record_dir.name,
            record_dir=record_dir,
            model_path=model_path,
            workspace_dir=retained_workspace,
            warnings=tuple(warnings),
            run_id=workspace.run_id,
            provider=f"{author_cli}-cli",
        )
    except BaseException as exc:
        _attach_failure_context(exc, workspace=workspace)
        raise


__all__ = [
    "GenerationApprovalError",
    "GenerationAuthorCliError",
    "GenerationBlockedError",
    "record_generation_refusal",
    "GenerationFailureContext",
    "GenerationInputChangedError",
    "GenerationResult",
    "execute_generation",
    "fingerprint_generation_preflight",
    "generation_failure_context",
    "preflight_generation",
]
