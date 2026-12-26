"""Background Antigravity `run_workflow` driver for P-Accept `host-subagent` mode.

Executes all pending P-Accept evaluation waves (`stage_a*` -> `stage_b_plus_c1` -> `stage_c3_plus_c2`
in candidate-only modes, or `stage_a*` -> `stage_b` -> `stage_c_prosecutor` -> `stage_c_defender` ->
`stage_c` in standard mode -> Stage 2 -> `finalize`) inside a single workflow run using a bounded
`asyncio.Semaphore(3..5)`, disk-staged Stage A verification to prevent truncation, and direct
schema-enforced inline returns for small-JSON text stages (`stage_b`, `stage_c_*`).

Launch via `run_workflow(ScriptPath=".agents/skills/p-accept/scripts/host_subagent_workflow.py", Args=...)`
with `Args={"evaluate_args": ["evaluate", "--candidate", ..., "--out", ...], "concurrency": 3}`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shlex
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable


DISK_ACK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"type": "string"},
        "output_path": {"type": "string"},
    },
    "required": ["status", "output_path"],
}

INLINE_OBJECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": True,
}

STAGE_B_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ranking": {"type": "array", "items": {"type": "string"}},
        "brief_rationales": {
            "type": "object",
            "additionalProperties": True,
        },
    },
    "required": ["ranking"],
}

STAGE_C_PROSECUTOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "charges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "charge_id": {"type": "string"},
                    "claim_id": {"type": "string"},
                    "charge_type": {"type": "string"},
                    "manuscript_span": {"type": "string"},
                    "challenge": {"type": "string"},
                },
                "required": ["charge_id", "claim_id", "charge_type", "manuscript_span", "challenge"],
            },
        }
    },
    "required": ["charges"],
}

STAGE_C_DEFENDER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "resolutions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "charge_id": {"type": "string"},
                    "verification_status": {"type": "string"},
                    "impact": {"type": "string"},
                    "evidence_span": {"type": "string"},
                    "affected_claims": {"type": "array", "items": {"type": "string"}},
                    "resolution_note": {"type": "string"},
                },
                "required": [
                    "charge_id",
                    "verification_status",
                    "impact",
                    "evidence_span",
                    "affected_claims",
                    "resolution_note",
                ],
            },
        },
        "routing_override": {
            "type": "object",
            "properties": {
                "override": {"type": "boolean"},
                "evidence_reason": {"type": "string"},
            },
            "required": ["override", "evidence_reason"],
            "additionalProperties": True,
        },
    },
    "required": ["resolutions", "routing_override"],
}

STAGE_C_V41_JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "value_comparison": {"type": "string"},
        "credibility_comparison": {"type": "string"},
        "routing_override_note": {"type": "string"},
        "winner": {"type": "string", "enum": ["A", "B"]},
        "verdict_reason": {"type": "string"},
    },
    "required": [
        "value_comparison",
        "credibility_comparison",
        "routing_override_note",
        "winner",
        "verdict_reason",
    ],
}

INLINE_OUTPUT_STAGES: frozenset[str] = frozenset(
    {"stage_b", "stage_c_prosecutor", "stage_c_defender", "stage_c"}
)

_PENDING_TASKS_RE = re.compile(
    r"Exported\s+\d+\s+isolated\s+blind\s+task\(s\)\s+to:\s*\n\s*(.+?tasks\.json)",
    re.MULTILINE,
)


def _clamp_concurrency(raw: Any) -> int:
    try:
        val = int(raw) if raw is not None else 3
    except (TypeError, ValueError):
        val = 3
    return max(1, min(5, val))


def _schema_for_inline_task(task: dict[str, Any]) -> dict[str, Any]:
    """Select the strict stage-specific JSON schema for direct structured `finish` returns."""
    t_stage = str(task.get("stage") or "").strip().lower()
    tpl = task.get("record_template") or {}
    if t_stage == "stage_b":
        if tpl.get("active_dims") and not tpl.get("dim"):
            return INLINE_OBJECT_SCHEMA
        return STAGE_B_SCHEMA
    if t_stage == "stage_c_prosecutor":
        return STAGE_C_PROSECUTOR_SCHEMA
    if t_stage == "stage_c_defender":
        return STAGE_C_DEFENDER_SCHEMA
    if t_stage == "stage_c" and tpl.get("binary_only") and tpl.get("prompt_version") == "v4_1":
        return STAGE_C_V41_JUDGE_SCHEMA
    return INLINE_OBJECT_SCHEMA


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _normalize_eval_args(raw_args: dict[str, Any]) -> list[str]:
    ev_args = raw_args.get("evaluate_args")
    if isinstance(ev_args, str):
        tokens = shlex.split(ev_args)
    elif isinstance(ev_args, list):
        tokens = [str(x) for x in ev_args]
    else:
        raise ValueError("workflow Args must provide 'evaluate_args' (list of CLI arguments).")
    if not tokens:
        raise ValueError("'evaluate_args' must not be empty.")
    if tokens[0] in ("p-accept", "p_accept"):
        tokens = tokens[1:]
    if tokens and tokens[0] != "evaluate":
        tokens = ["evaluate", *tokens]
    return tokens


def _extract_arg_value(tokens: list[str], flag: str) -> str | None:
    for idx, tok in enumerate(tokens):
        if tok == flag and idx + 1 < len(tokens):
            return tokens[idx + 1]
        if tok.startswith(f"{flag}="):
            return tok.split("=", 1)[1]
    return None


def _resolve_path(raw: str, base: Path) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base / p)


def _resolve_repo_root(raw_args: dict[str, Any], workspaces: tuple[str, ...] | list[str]) -> Path:
    explicit = raw_args.get("repo_root")
    if explicit:
        return Path(str(explicit)).expanduser().resolve()
    if workspaces:
        return Path(str(workspaces[0])).expanduser().resolve()
    return Path.cwd().resolve()


def _resolve_runner(repo_root: Path, explicit_python: str | None = None) -> tuple[list[str], Path | None]:
    """Return `(p_accept_cli_prefix, python_exe_for_validation)`."""
    if explicit_python:
        py = _resolve_path(str(explicit_python), repo_root)
        return [str(py), "-m", "p_accept.cli"], py

    for venv_py in (
        repo_root / ".venv" / "Scripts" / "python.exe",
        repo_root / ".venv" / "bin" / "python",
        repo_root / ".venv" / "bin" / "python3",
    ):
        if venv_py.is_file():
            return [str(venv_py), "-m", "p_accept.cli"], venv_py

    p_accept_bin = shutil.which("p-accept")
    if p_accept_bin:
        bin_path = Path(p_accept_bin).resolve()
        for cand in (bin_path.parent / "python.exe", bin_path.parent / "python3", bin_path.parent / "python"):
            if cand.is_file():
                return [p_accept_bin], cand
        return [p_accept_bin], None

    return [sys.executable, "-m", "p_accept.cli"], Path(sys.executable)


def _extract_balanced_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object strictly from disk text, failing loudly on truncation or malformed braces."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("JSON output appears truncated or missing enclosing '{...}'.")
        parsed = json.loads(text[start : end + 1])

    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("Output JSON must be a non-empty JSON object.")
    return parsed


def _is_quota_error(exc: BaseException | str) -> bool:
    msg = str(exc)
    low = msg.lower()
    return "429" in msg or "resource_exhausted" in low or "rate limit" in low or "quota" in low


async def _run_cli(
    cmd: list[str],
    cwd: Path,
    repo_root: Path,
    *,
    progress_file: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if extra_env:
        for k, v in extra_env.items():
            if v is not None:
                env[str(k)] = str(v)
    src_dir = repo_root / "src"
    if src_dir.is_dir():
        cur_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{cur_pp}" if cur_pp else str(src_dir)
    if progress_file:
        env["P_ACCEPT_PROGRESS_FILE"] = str(progress_file)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_b, stderr_b = await proc.communicate()
    return (
        int(proc.returncode or 0),
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def _validate_disk_task_json(
    output_path: Path,
    task: dict[str, Any],
    *,
    python_exe: Path | None,
    repo_root: Path,
) -> dict[str, Any]:
    """Read and strictly validate a persisted task response JSON file to catch truncation."""
    if not output_path.is_file():
        raise ValueError(f"Expected output JSON missing on disk: {output_path}")
    raw_text = output_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        raise ValueError(f"Output JSON file is empty: {output_path}")

    parsed = _extract_balanced_json_object(raw_text)

    if python_exe is not None and python_exe.is_file():
        # Run full P-Accept schema validation in the project Python interpreter (keeps workflow driver stdlib-only).
        validator_code = (
            "import json, sys\n"
            "from p_accept.evaluators.base import extract_json_object\n"
            "from p_accept.evaluators.subagent import _validate_subagent_payload\n"
            "try:\n"
            "    payload = json.loads(sys.stdin.read())\n"
            "    parsed = extract_json_object(payload['raw'])\n"
            "    _validate_subagent_payload(payload['task'], parsed)\n"
            "    print(json.dumps(parsed, ensure_ascii=False))\n"
            "except Exception as exc:\n"
            "    sys.stderr.write(f'{type(exc).__name__}: {exc}\\n')\n"
            "    sys.exit(1)\n"
        )
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        src_dir = repo_root / "src"
        if src_dir.is_dir():
            cur_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{cur_pp}" if cur_pp else str(src_dir)
        proc = await asyncio.create_subprocess_exec(
            str(python_exe),
            "-c",
            validator_code,
            cwd=str(repo_root),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdin_bytes = json.dumps({"task": task, "raw": raw_text}, ensure_ascii=False).encode("utf-8")
        out_b, err_b = await proc.communicate(stdin_bytes)
        if proc.returncode != 0:
            err_msg = (err_b or out_b).decode("utf-8", errors="replace").strip()
            raise ValueError(err_msg or "Schema validation failed.")
        validated = json.loads(out_b.decode("utf-8"))
        # Normalize persisted JSON formatting atomically back to disk.
        _atomic_write_text(output_path, json.dumps(validated, indent=2, ensure_ascii=False) + "\n")
        return validated

    return parsed


def _build_disk_worker_prompt(
    prompt_path: Path,
    output_path: Path,
    image_paths: list[str],
    *,
    retry_error: str | None = None,
) -> str:
    img_note = (
        f" and ONLY these masked image path(s): {json.dumps(image_paths)}"
        if image_paths
        else ""
    )
    retry_note = (
        f"\nRETRY REPAIR NOTICE: Your previous JSON output failed validation/truncation checks ({retry_error}). "
        f"Ensure the entire valid JSON object is written cleanly to `{output_path}` with all nested braces closed.\n"
        if retry_error
        else ""
    )
    ack_example = json.dumps({"status": "ok", "output_path": str(output_path)}, ensure_ascii=False)
    return (
        "Run strictly offline blind paper evaluation for ONE isolated task.\n\n"
        "STRICT ISOLATION & ANTI-TRUNCATION RULES:\n"
        f"1. Read ONLY `{prompt_path}` using `read_file` (continue via StartLine/ByteOffset until EOF if >800 lines or >46KB){img_note}.\n"
        "2. NEVER access, search, list, or read any other files, workspace directories, git history, or web URLs; NEVER run shell commands.\n"
        "3. Follow `=== SYSTEM INSTRUCTIONS ===` and `=== USER PROMPT ===` inside that prompt file strictly.\n"
        f"4. Write ONLY a single complete, pretty-printed multi-line JSON object (zero markdown fences, zero commentary) directly to `{output_path}` using `write_file` (`Overwrite: true`). Writing directly to disk avoids tool-call truncation.\n"
        f"5. Only AFTER writing `{output_path}`, call `finish` with `{ack_example}`."
        f"{retry_note}"
    )


def _build_disk_read_inline_return_prompt(
    prompt_path: Path,
    *,
    retry_error: str | None = None,
) -> str:
    retry_note = (
        f"\nRETRY REPAIR NOTICE: Your previous JSON response failed schema validation ({retry_error}). "
        "Return the complete valid JSON object matching the required schema directly via `finish`.\n"
        if retry_error
        else ""
    )
    return (
        "Run strictly offline blind paper evaluation for ONE isolated task.\n\n"
        "STRICT ISOLATION & STRUCTURED RETURN RULES:\n"
        f"1. Read ONLY `{prompt_path}` using `read_file` (continue via StartLine/ByteOffset until EOF if >800 lines or >46KB).\n"
        "2. NEVER access, search, list, or read any other files, workspace directories, git history, or web URLs; NEVER run shell commands; do NOT write files to disk.\n"
        "3. Follow `=== SYSTEM INSTRUCTIONS ===` and `=== USER PROMPT ===` inside that prompt file strictly.\n"
        "4. Return ONLY the single valid JSON object directly via `finish` matching the provided schema."
        f"{retry_note}"
    )


def _build_inline_worker_prompt(
    task: dict[str, Any],
    *,
    retry_error: str | None = None,
) -> str:
    img_note = (
        f"\nATTACHED MASKED IMAGES (read ONLY these): {json.dumps(task.get('image_paths') or [])}\n"
        if task.get("image_paths")
        else ""
    )
    retry_note = (
        f"\nRETRY REPAIR NOTICE: Previous JSON output was truncated/invalid ({retry_error}). Ensure complete valid JSON closing all nested braces.\n"
        if retry_error
        else ""
    )
    return (
        "STRICT OFFLINE BLIND EVALUATION: Do NOT call web search, shell commands, or read/write workspace files other than listed masked image paths. "
        "Return ONLY the complete valid JSON object directly via `finish`.\n"
        f"{img_note}{retry_note}"
        f"=== SYSTEM INSTRUCTIONS ===\n{task['system_prompt']}\n\n"
        f"=== USER PROMPT ===\n{task['user_prompt']}\n"
    )


async def run_host_subagent_pipeline(
    raw_args: dict[str, Any],
    *,
    agent_fn: Callable[..., Any],
    phase_fn: Callable[[str], Any],
    log_fn: Callable[[str], Any],
    workspaces: tuple[str, ...] | list[str] = (),
    cli_runner: Callable[[list[str], Path, Path], Any] | None = None,
    disk_validator: Callable[..., Any] | None = None,
    tokens_used_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Drive P-Accept CLI waves (`A -> B -> C1 -> C2 -> C3 -> finalize`) via bounded parallel agents."""
    pipeline_t0 = time.monotonic()
    eval_tokens = _normalize_eval_args(raw_args)
    repo_root = _resolve_repo_root(raw_args, workspaces)
    concurrency = _clamp_concurrency(raw_args.get("concurrency", 3))
    model_tier = str(raw_args.get("model") or "inherit")
    agent_type = str(raw_args.get("agent_type") or "self")
    max_waves = max(1, int(raw_args.get("max_waves", 36)))
    max_retries = max(1, int(raw_args.get("max_retries", 2)))
    timeout_s = max(60, int(raw_args.get("timeout_s", 480)))

    raw_progress = raw_args.get("progress_file")
    progress_file = str(raw_progress).strip() if raw_progress else (os.environ.get("P_ACCEPT_PROGRESS_FILE") or "").strip() or None
    raw_env = raw_args.get("env")
    extra_env = {str(k): str(v) for k, v in raw_env.items()} if isinstance(raw_env, dict) else None
    cli_prefix, python_exe = _resolve_runner(repo_root, raw_args.get("python_bin"))
    if cli_runner is not None:
        exec_cli = cli_runner
    else:
        exec_cli = lambda cmd, cwd, rr: _run_cli(cmd, cwd, rr, progress_file=progress_file, extra_env=extra_env)
    validate_disk = disk_validator or (
        lambda p, t: _validate_disk_task_json(p, t, python_exe=python_exe, repo_root=repo_root)
    )

    explicit_sub_dir = _extract_arg_value(eval_tokens, "--subagent-dir")
    out_flag = _extract_arg_value(eval_tokens, "--out") or _extract_arg_value(eval_tokens, "-o")
    fallback_sub_dir = (
        _resolve_path(explicit_sub_dir, repo_root)
        if explicit_sub_dir
        else ((_resolve_path(out_flag, repo_root).parent / ".p_accept_subagent") if out_flag else (repo_root / ".p_accept_subagent"))
    )

    explicit_disk_io = raw_args.get("use_disk_io")
    inline_prompt_max_chars = max(8000, int(raw_args.get("inline_prompt_max_chars", 36000)))
    waves_done: list[dict[str, Any]] = []
    retries_total = 0
    recovered_total = 0

    def _snapshot_tokens() -> dict[str, int] | None:
        if not callable(tokens_used_fn):
            return None
        try:
            snap = tokens_used_fn()
            if isinstance(snap, dict):
                return {k: int(snap.get(k) or 0) for k in ("input_tokens", "output_tokens", "cache_read_tokens", "total_tokens")}
        except Exception:
            return None
        return None

    def _task_transport_mode(task: dict[str, Any], wave_stage: str) -> str:
        """Choose per-task transport: 'disk_rw', 'disk_read_inline_out', or 'inline_rw'."""
        if explicit_disk_io is not None:
            return "disk_rw" if bool(explicit_disk_io) else "inline_rw"
        if agent_type == "offline_blind_reviewer":
            return "inline_rw"
        t_stage = str(task.get("stage") or wave_stage).strip().lower()
        has_images = bool(task.get("image_paths"))
        if t_stage in INLINE_OUTPUT_STAGES and not has_images:
            prompt_len = len(str(task.get("system_prompt") or "")) + len(str(task.get("user_prompt") or ""))
            return "inline_rw" if prompt_len <= inline_prompt_max_chars else "disk_read_inline_out"
        return "disk_rw"

    for wave_idx in range(1, max_waves + 1):
        rc, out_txt, err_txt = await exec_cli([*cli_prefix, *eval_tokens], repo_root, repo_root)
        if rc == 0:
            phase_fn("Finalize")
            total_elapsed_s = round(time.monotonic() - pipeline_t0, 2)
            tok_final = _snapshot_tokens()
            tok_note = (
                f", tokens(in={tok_final['input_tokens']}, out={tok_final['output_tokens']}, "
                f"cache_read={tok_final['cache_read_tokens']}, total={tok_final['total_tokens']})"
                if tok_final is not None
                else ""
            )
            log_fn(
                f"Pipeline finalized cleanly after {wave_idx - 1} subagent wave(s) "
                f"in {total_elapsed_s:.1f}s (retries={retries_total}, recovered={recovered_total}{tok_note})."
            )
            return {
                "status": "completed",
                "elapsed_s": total_elapsed_s,
                "retries": retries_total,
                "recovered": recovered_total,
                "tokens": tok_final,
                "waves": waves_done,
                "stdout": out_txt,
            }
        if rc == 2:
            raise RuntimeError(f"Protocol or sanity gate halted pipeline (exit 2):\n{err_txt or out_txt}")
        if rc != 3:
            raise RuntimeError(f"p-accept failed (exit {rc}):\n{err_txt or out_txt}")

        m_tasks = _PENDING_TASKS_RE.search(out_txt)
        tasks_path = (
            _resolve_path(m_tasks.group(1).strip(), repo_root)
            if m_tasks
            else fallback_sub_dir / "tasks.json"
        )
        if not tasks_path.is_file():
            raise RuntimeError(f"Exit code 3 returned but tasks.json not found at {tasks_path}\nStdout:\n{out_txt}")

        bundle = json.loads(tasks_path.read_text(encoding="utf-8"))
        stage = str(bundle.get("stage") or "unknown")
        tasks: list[dict[str, Any]] = list(bundle.get("tasks") or [])
        sub_dir = tasks_path.parent
        prompts_dir = sub_dir / "staged_prompts" / stage
        outputs_dir = sub_dir / "staged_outputs" / stage
        prompts_dir.mkdir(parents=True, exist_ok=True)
        outputs_dir.mkdir(parents=True, exist_ok=True)

        phase_fn(f"Wave {wave_idx}: {stage} ({len(tasks)} tasks, semaphore={concurrency})")
        log_fn(f"Wave {wave_idx} [{stage}]: {len(tasks)} task(s), concurrency={concurrency}")
        wave_t0 = time.monotonic()
        wave_tok_before = _snapshot_tokens()
        wave_stats = {"retries": 0, "recovered": 0}

        sem = asyncio.Semaphore(concurrency)
        stop_state: dict[str, Any] = {"halted": False, "reason": ""}

        async def _execute_one(task: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            tid = str(task.get("task_id") or "task")
            t_stage = str(task.get("stage") or stage)
            ck = str(task["cache_key"])
            prompt_file = prompts_dir / f"{tid}_{ck[:12]}.txt"
            output_file = outputs_dir / f"{ck}.json"
            image_paths = [str(p) for p in (task.get("image_paths") or [])]
            mode = _task_transport_mode(task, stage)

            # Resume fast path if a valid validated disk artifact already exists.
            if output_file.is_file():
                try:
                    cached_parsed = await validate_disk(output_file, task)
                    return ck, cached_parsed
                except Exception:
                    output_file.unlink(missing_ok=True)

            if mode in ("disk_rw", "disk_read_inline_out"):
                _atomic_write_text(
                    prompt_file,
                    f"=== SYSTEM INSTRUCTIONS ===\n{task['system_prompt']}\n\n=== USER PROMPT ===\n{task['user_prompt']}\n",
                )

            last_err: str | None = None
            async with sem:
                for attempt in range(1, max_retries + 2):
                    if stop_state["halted"]:
                        raise RuntimeError(f"Aborted due to quota/rate limit: {stop_state['reason']}")
                    try:
                        if mode == "disk_rw":
                            worker_prompt = _build_disk_worker_prompt(
                                prompt_file, output_file, image_paths, retry_error=last_err
                            )
                            res = await asyncio.wait_for(
                                agent_fn(
                                    worker_prompt,
                                    schema=DISK_ACK_SCHEMA,
                                    role=f"{t_stage} {tid}",
                                    type_name=agent_type,
                                    model=model_tier,
                                ),
                                timeout=timeout_s,
                            )
                            # Support callers/agents that still return parsed object directly inside ack fallback.
                            if isinstance(res, dict) and not output_file.is_file():
                                alt_path = _resolve_path(str(res["output_path"]), repo_root) if res.get("output_path") else None
                                if alt_path and alt_path.is_file():
                                    shutil.copyfile(alt_path, output_file)
                                elif "status" not in res and res:
                                    _atomic_write_text(output_file, json.dumps(res, indent=2, ensure_ascii=False))
                        elif mode == "disk_read_inline_out":
                            worker_prompt = _build_disk_read_inline_return_prompt(
                                prompt_file, retry_error=last_err
                            )
                            res = await asyncio.wait_for(
                                agent_fn(
                                    worker_prompt,
                                    schema=_schema_for_inline_task(task),
                                    role=f"{t_stage} {tid}",
                                    type_name=agent_type,
                                    model=model_tier,
                                ),
                                timeout=timeout_s,
                            )
                            _atomic_write_text(
                                output_file,
                                json.dumps(res, indent=2, ensure_ascii=False)
                                if isinstance(res, dict)
                                else str(res or ""),
                            )
                        else:
                            worker_prompt = _build_inline_worker_prompt(task, retry_error=last_err)
                            res = await asyncio.wait_for(
                                agent_fn(
                                    worker_prompt,
                                    schema=_schema_for_inline_task(task),
                                    role=f"{t_stage} {tid}",
                                    type_name=agent_type,
                                    model=model_tier,
                                ),
                                timeout=timeout_s,
                            )
                            _atomic_write_text(
                                output_file,
                                json.dumps(res, indent=2, ensure_ascii=False)
                                if isinstance(res, dict)
                                else str(res or ""),
                            )

                        validated = await validate_disk(output_file, task)
                        return ck, validated
                    except Exception as exc:
                        budget_cls = globals().get("BudgetExceeded")
                        if isinstance(budget_cls, type) and isinstance(exc, budget_cls):
                            raise
                        if _is_quota_error(exc):
                            stop_state["halted"] = True
                            stop_state["reason"] = str(exc)[:240]
                            raise RuntimeError(f"Quota/rate limit hit on {t_stage}/{tid}: {stop_state['reason']}") from exc
                        # General recovery: if a valid schema-compliant artifact was written to disk before a
                        # transport/ACK glitch (e.g., agent exited without calling finish), accept it cleanly!
                        if mode == "disk_rw" and output_file.is_file():
                            try:
                                validated = await validate_disk(output_file, task)
                                wave_stats["recovered"] += 1
                                log_fn(f"  [recovered] {t_stage}/{tid} validated on disk despite transport error.")
                                return ck, validated
                            except Exception:
                                pass
                        output_file.unlink(missing_ok=True)
                        last_err = str(exc)[:300]
                        if attempt > max_retries:
                            raise RuntimeError(
                                f"Task {t_stage}/{tid} ({ck}) failed disk validation after {attempt} attempt(s): {last_err}"
                            ) from exc
                        wave_stats["retries"] += 1
                        log_fn(f"  [retry {attempt}/{max_retries}] {t_stage}/{tid} validation failed: {last_err}")

            raise RuntimeError(f"Unreachable retry exit on {t_stage}/{tid}")

        results = await asyncio.gather(*[_execute_one(t) for t in tasks])
        resp_map = {ck: parsed for ck, parsed in results}
        resp_path = sub_dir / f"responses_{stage}_w{wave_idx}.json"
        resp_path.write_text(json.dumps(resp_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        sub_rc, sub_out, sub_err = await exec_cli(
            [*cli_prefix, "submit-subagent-results", "--tasks", str(tasks_path), "--responses", str(resp_path)],
            repo_root,
            repo_root,
        )
        if sub_rc != 0:
            raise RuntimeError(
                f"submit-subagent-results failed for wave {wave_idx} ({stage}):\n{sub_err or sub_out}"
            )
        wave_elapsed_s = round(time.monotonic() - wave_t0, 2)
        retries_total += wave_stats["retries"]
        recovered_total += wave_stats["recovered"]
        wave_tok_after = _snapshot_tokens()
        wave_tok_delta = (
            {k: wave_tok_after[k] - wave_tok_before[k] for k in wave_tok_after}
            if (wave_tok_before is not None and wave_tok_after is not None)
            else None
        )
        wave_tok_note = (
            f", tokens_delta(in={wave_tok_delta['input_tokens']}, out={wave_tok_delta['output_tokens']}, "
            f"cache_read={wave_tok_delta['cache_read_tokens']}, total={wave_tok_delta['total_tokens']})"
            if wave_tok_delta is not None
            else ""
        )
        waves_done.append(
            {
                "wave": wave_idx,
                "stage": stage,
                "tasks": len(tasks),
                "elapsed_s": wave_elapsed_s,
                "retries": wave_stats["retries"],
                "recovered": wave_stats["recovered"],
                "tokens_delta": wave_tok_delta,
                "responses_path": str(resp_path),
            }
        )
        log_fn(
            f"Wave {wave_idx} [{stage}] committed ({len(tasks)} tasks, {wave_elapsed_s:.1f}s, "
            f"retries={wave_stats['retries']}, recovered={wave_stats['recovered']}{wave_tok_note})."
        )

    raise RuntimeError(f"Exceeded max_waves={max_waves} without pipeline completion.")


async def _agi_workflow_main() -> dict[str, Any]:
    raw_args = args if isinstance(globals().get("args"), dict) else {}
    ws = globals().get("WORKSPACES", ())
    tok_fn = globals().get("tokens_used")
    return await run_host_subagent_pipeline(
        raw_args,
        agent_fn=agent,
        phase_fn=phase,
        log_fn=log,
        workspaces=ws,
        tokens_used_fn=tok_fn if callable(tok_fn) else None,
    )


await _agi_workflow_main()
