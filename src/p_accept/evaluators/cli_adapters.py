"""Strict-offline CLI evaluator adapters (Codex CLI, Claude Code CLI).

Runs CLI tools inside a fresh empty temporary working directory with web search
and external tools explicitly disabled so the evaluator cannot read local files
or browse the internet.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse, extract_json_object

DEFAULT_CODEX_EFFORT = "medium"
CODEX_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max", "ultra")


def _resolve_codex_binary() -> str:
    """Resolve native codex.exe on Windows to avoid cmd.exe batch-wrapper stdin deadlocks."""
    found = shutil.which("codex") or "codex"
    p = Path(found)
    if p.suffix.lower() in {".cmd", ".bat"}:
        native = (
            p.parent
            / "node_modules"
            / "@openai"
            / "codex"
            / "node_modules"
            / "@openai"
            / "codex-win32-x64"
            / "vendor"
            / "x86_64-pc-windows-msvc"
            / "bin"
            / "codex.exe"
        )
        if native.is_file():
            return str(native)
    return found


class CodexCLIOfflineEvaluator(BaseOfflineEvaluator):
    """Wraps `codex exec` in strict offline, read-only, empty-dir mode."""

    provider = "codex-cli"
    supports_vision: bool = True

    def __init__(
        self,
        model: str = "gpt-6-luna",
        timeout: float | None = None,
        *,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        if timeout is None:
            env_t = os.environ.get("P_ACCEPT_CODEX_TIMEOUT_S", "").strip()
            self.timeout = float(env_t) if env_t else 480.0
        else:
            self.timeout = float(timeout)
        self.reasoning_effort = reasoning_effort if reasoning_effort is not None else DEFAULT_CODEX_EFFORT
        if self.reasoning_effort not in CODEX_REASONING_EFFORTS:
            raise ValueError(f"Invalid Codex reasoning effort: {self.reasoning_effort!r}")

    @property
    def cache_options(self) -> tuple[str, ...]:
        # Keep existing checkpoints usable by default. Opt-in efforts get separate entries.
        return () if self.reasoning_effort == DEFAULT_CODEX_EFFORT else (self.reasoning_effort,)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        full_prompt = (
            f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\n"
            f"USER TASK:\n{user_prompt}\n\n"
            "Return ONLY a single valid JSON object with no surrounding markdown."
        ).replace("\x00", "")
        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="p_accept_codex_") as tmpdir:
                out_file = Path(tmpdir) / "last_msg.txt"
                use_user_cfg = os.environ.get("P_ACCEPT_CODEX_USE_USER_CONFIG", "").strip().lower() in {
                    "1",
                    "true",
                    "yes",
                }
                cmd = [
                    _resolve_codex_binary(),
                    "exec",
                    "--ephemeral",
                    *([] if use_user_cfg else ["--ignore-user-config"]),
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "-m",
                    self.model,
                    "-c",
                    'web_search="disabled"',
                    "-c",
                    f'model_reasoning_effort="{self.reasoning_effort}"',
                    *(["-c", 'approval_policy="never"', "-c", "mcp_servers={}"] if use_user_cfg else []),
                    "-o",
                    str(out_file),
                ]
                for feature in ("apps", "plugins", "shell_tool", "unified_exec", "multi_agent"):
                    cmd.extend(["--disable", feature])
                if image_paths:
                    for img in image_paths:
                        img_p = Path(img)
                        if img_p.exists():
                            cmd.extend(["-i", str(img_p.resolve())])
                cmd.append("-")
                try:
                    in_file = Path(tmpdir) / "prompt_in.txt"
                    so_file = Path(tmpdir) / "stdout.log"
                    se_file = Path(tmpdir) / "stderr.log"
                    in_file.write_text(full_prompt, encoding="utf-8")
                    with in_file.open("rb") as fin, so_file.open("wb") as fso, se_file.open("wb") as fse:
                        proc = subprocess.run(
                            cmd,
                            cwd=tmpdir,
                            stdin=fin,
                            stdout=fso,
                            stderr=fse,
                            timeout=self.timeout,
                            check=False,
                        )
                    latency = time.perf_counter() - t0
                    file_stdout = so_file.read_text(encoding="utf-8", errors="replace") if so_file.exists() else ""
                    stdout_txt = file_stdout or (getattr(proc, "stdout", "") or "")
                    file_stderr = se_file.read_text(encoding="utf-8", errors="replace") if se_file.exists() else ""
                    stderr_txt = file_stderr or (getattr(proc, "stderr", "") or "")
                    raw_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else stdout_txt
                    if proc.returncode != 0 and not raw_text.strip():
                        err_msg = stderr_txt[-600:]
                        raise RuntimeError(f"codex exec rc={proc.returncode}: {err_msg}")
                    parsed = extract_json_object(raw_text)
                    return EvalResponse(
                        model=self.model,
                        provider=self.provider,
                        raw_text=raw_text,
                        parsed=parsed,
                        latency_s=round(latency, 3),
                        offline_verified=True,
                    )
                except Exception as exc:
                    last_err = exc
                    msg_l = str(exc).lower()
                    # Fast-fail if Codex usage/quota limit is hit so caller can pause cleanly
                    if any(k in msg_l for k in ("usage limit", "quota", "rate limit", "too many requests", "429")):
                        time.sleep(5.0)
                    else:
                        time.sleep(2.0 ** (attempt + 1))

        raise RuntimeError(f"CodexCLIOfflineEvaluator failed: {last_err}") from last_err


class ClaudeCLIOfflineEvaluator(BaseOfflineEvaluator):
    """Wraps `claude -p --tools ""` in strict zero-tools offline mode."""

    provider = "claude-cli"
    supports_vision: bool = False

    def __init__(self, model: str | None = None, timeout: float = 180.0) -> None:
        self.model = model or "default"
        self.timeout = timeout

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="p_accept_claude_") as tmpdir:
                cmd = [
                    shutil.which("claude") or "claude",
                    "-p",
                    "--tools",
                    "",
                    "--strict-mcp-config",
                    "--no-session-persistence",
                    "--system-prompt",
                    system_prompt,
                    "--output-format",
                    "json",
                ]
                if self.model != "default":
                    cmd.extend(["--model", self.model])
                cmd.append(user_prompt + "\n\nReturn ONLY a single valid JSON object.")
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=tmpdir,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout,
                        check=False,
                    )
                    latency = time.perf_counter() - t0
                    if proc.returncode != 0:
                        raise RuntimeError(f"claude rc={proc.returncode}: {proc.stderr[-500:]}")
                    envelope = json.loads(proc.stdout)
                    raw_text = envelope.get("result", proc.stdout)
                    parsed = extract_json_object(raw_text)
                    return EvalResponse(
                        model=self.model,
                        provider=self.provider,
                        raw_text=raw_text,
                        parsed=parsed,
                        latency_s=round(latency, 3),
                        offline_verified=True,
                    )
                except Exception as exc:
                    last_err = exc
                    time.sleep(2.0 ** (attempt + 1))

        raise RuntimeError(f"ClaudeCLIOfflineEvaluator failed: {last_err}") from last_err
