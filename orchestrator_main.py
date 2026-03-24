"""
orchestrator_main.py — Orchestrator for multi-pane Convergence.

Drives the full debate loop using direct API calls (no opencode subprocess).
Streams each agent's response to display/agent_a.txt or display/agent_b.txt
so the agent panes can render it live. Appends turns to message_log.json
so the visualizer pane stays current.

This is the single source of truth for the loop — agent panes are
purely display, no coordination needed.
"""

import argparse
import ctypes
import json
import logging
import os
import re
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

import httpx
import yaml

ANSI_ENABLED = os.name != "nt"

if sys.platform == "win32":
    try:
        kernel32 = ctypes.windll.kernel32
        h_out = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(h_out, ctypes.byref(mode)):
            ANSI_ENABLED = bool(kernel32.SetConsoleMode(h_out, mode.value | 0x0004))
    except Exception:
        ANSI_ENABLED = False
    out_reconfigure = getattr(sys.stdout, "reconfigure", None)
    err_reconfigure = getattr(sys.stderr, "reconfigure", None)
    if callable(out_reconfigure):
        out_reconfigure(encoding="utf-8", errors="replace")
    if callable(err_reconfigure):
        err_reconfigure(encoding="utf-8", errors="replace")

PPP_DIR = Path(__file__).parent.resolve()
DISPLAY_DIR = PPP_DIR / "display"
DISPLAY_DIR.mkdir(exist_ok=True)
STATUS_DIR = PPP_DIR / "status"
STATUS_DIR.mkdir(exist_ok=True)
GLOBAL_STATUS_FILE = STATUS_DIR / "global.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
logger = logging.getLogger("orchestrator")

ORCH_COLOR = "\033[38;5;109m"
ORCH_DIM = "\033[2m"
ORCH_BOLD = "\033[1m"
ORCH_RESET = "\033[0m"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_ORCH_LAST_FRAME: Optional[str] = None

COPILOT_BASE_URL = "https://api.githubcopilot.com"
COPILOT_INTEGRATION_ID = "vscode-chat"
RESPONSES_API_MODELS = {"gpt-5.2-codex", "gpt-5.3-codex", "gpt-5.4"}

import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

T = TypeVar("T")


def get_copilot_token() -> str:
    token = os.environ.get("GITHUB_COPILOT_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    auth_file = Path.home() / ".local/share/opencode/auth.json"
    if auth_file.exists():
        try:
            data = json.loads(auth_file.read_text(encoding="utf-8"))
            token = data.get("github-copilot", {}).get("access")
            if token:
                return token
        except Exception:
            pass
    import subprocess

    result = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()
    raise RuntimeError("No GitHub Copilot token found.")


def call_model(
    model: str, system_prompt: str, user_prompt: str, temperature: float
) -> str:
    token = get_copilot_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "Copilot-Integration-Id": COPILOT_INTEGRATION_ID,
        "Content-Type": "application/json",
    }
    with httpx.Client(verify=False, timeout=120.0) as client:
        if model in RESPONSES_API_MODELS:
            payload = {
                "model": model,
                "instructions": system_prompt,
                "input": user_prompt,
            }
            resp = client.post(
                f"{COPILOT_BASE_URL}/responses", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()
            return data["output"][0]["content"][0]["text"].strip()
        else:
            payload = {
                "model": model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            resp = client.post(
                f"{COPILOT_BASE_URL}/chat/completions", headers=headers, json=payload
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            if content is None:
                raise RuntimeError(f"Model {model} returned empty content.")
            return content.strip()


def display_write(agent_key: str, text: str, mode: str = "a") -> None:
    with open(
        DISPLAY_DIR / f"{agent_key}.txt", mode, encoding="utf-8", errors="replace"
    ) as f:
        f.write(text)
        f.flush()


def display_clear(agent_key: str) -> None:
    display_write(agent_key, "", mode="w")


def write_status(
    pane_key: str,
    phase: str,
    message: str,
    *,
    started_at: Optional[str] = None,
    eta_seconds: Optional[float] = None,
) -> None:
    payload = {
        "pane": pane_key,
        "phase": phase,
        "message": message,
        "started_at": started_at or _now(),
        "eta_seconds": round(float(eta_seconds), 1) if eta_seconds else None,
        "updated_at": _now(),
    }
    path = STATUS_DIR / f"{pane_key}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def write_global_state(active_pane: str, phase: str, message: str) -> None:
    payload = {
        "active_pane": active_pane,
        "phase": phase,
        "message": message,
        "updated_at": _now(),
    }
    with open(GLOBAL_STATUS_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def update_estimate(current: Optional[float], observed: float) -> float:
    if current is None:
        return observed
    return current * 0.7 + observed * 0.3


def run_with_spinner(
    label: str,
    action: Callable[[], T],
    *,
    eta_seconds: Optional[float] = None,
    on_tick: Optional[Callable[[str, float, Optional[float], str], None]] = None,
) -> tuple[T, float]:
    frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
    start = time.time()
    holder: dict[str, Any] = {"result": None, "error": None}

    def worker() -> None:
        try:
            holder["result"] = action()
        except Exception as exc:  # pragma: no cover - surfaced below
            holder["error"] = exc

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    idx = 0
    while t.is_alive():
        elapsed = time.time() - start
        frame = frames[idx % len(frames)]
        if on_tick:
            on_tick(label, elapsed, eta_seconds, frame)
        else:
            eta_part = f" | ETA ~{eta_seconds:.0f}s" if eta_seconds else ""
            msg = f"{ORCH_COLOR}{ORCH_DIM}  {frame} {label} | {elapsed:.1f}s{eta_part}{ORCH_RESET}"
            print("\r" + msg + " " * max(0, 8), end="", flush=True)
        idx += 1
        time.sleep(0.12)

    t.join(timeout=1.0)
    if not on_tick:
        print("\r" + " " * 120 + "\r", end="", flush=True)
    if holder["error"] is not None:
        raise holder["error"]
    return holder["result"], time.time() - start


def display_turn_header(agent_key: str, turn: int, role: str, model: str) -> None:
    w = 70
    display_write(
        agent_key,
        f"\n{'=' * w}\n  TURN {turn} — {role.upper()}\n  Model: github-copilot/{model}\n{'=' * w}\n\n",
    )


def _term_width(default: int = 72) -> int:
    try:
        return max(48, os.get_terminal_size().columns)
    except OSError:
        return default


def _line(char: str = "=") -> str:
    return char * _term_width()


def _clear_home() -> None:
    print("\x1b[H\x1b[J", end="", flush=True)


def _draw_orchestrator_frame(frame: str) -> None:
    global _ORCH_LAST_FRAME
    if frame == _ORCH_LAST_FRAME:
        return
    if ANSI_ENABLED:
        # Cursor home + draw + clear remainder; avoids full cls flicker.
        print("\x1b[H" + frame + "\x1b[J", end="", flush=True)
    else:
        os.system("cls" if os.name == "nt" else "clear")
        print(frame, end="", flush=True)
    _ORCH_LAST_FRAME = frame


def _pad_right(text: str, width: int) -> str:
    plain = ANSI_RE.sub("", text)
    return text if len(plain) >= width else text + (" " * (width - len(plain)))


def _render_progress_bar(value: float, width: int = 24) -> str:
    clamped = min(1.0, max(0.0, value))
    filled = int(round(clamped * width))
    return "█" * filled + "░" * (width - filled)


def render_orchestrator_panel(state: dict) -> None:
    width = _term_width()
    lines: list[str] = []
    lines.append(
        f"{ORCH_COLOR}{ORCH_BOLD}{' CONVERGENCE — ORCHESTRATOR '.center(width, '═')}{ORCH_RESET}"
    )
    lines.append(f"{ORCH_COLOR}  Run: {state.get('run_id', '-')}{ORCH_RESET}")
    lines.append(f"{ORCH_COLOR}  Goal: {state.get('goal', '-')}{ORCH_RESET}")
    lines.append(f"{ORCH_COLOR}{'─' * width}{ORCH_RESET}")

    mode_label = str(state.get("execution_mode", "sequential"))
    runtime_mode = str(state.get("runtime_mode", mode_label))
    hybrid_suffix = ""
    if mode_label == "hybrid":
        stage = str(state.get("hybrid_stage", runtime_mode))
        target = int(state.get("hybrid_round_target", 0))
        done = int(state.get("hybrid_parallel_rounds_done", 0))
        hybrid_suffix = f" (stage={stage} {done}/{target})"

    lines.append(
        f"{ORCH_COLOR}  Mode: {mode_label}{hybrid_suffix} | Runtime: {runtime_mode} | "
        f"Phase: {state.get('phase', 'idle')} | Active pane: {state.get('active_pane', 'orchestrator')} | "
        f"Turn: {state.get('turn_count', 0)}/{state.get('max_turns', 0)}{ORCH_RESET}"
    )

    spinner_line = state.get("spinner_line")
    if spinner_line:
        lines.append(f"{ORCH_COLOR}{ORCH_DIM}  {spinner_line}{ORCH_RESET}")

    agent_stats = state.get("last_agent_stats") or {}
    if agent_stats:
        lines.append(
            f"{ORCH_COLOR}  Last response: {agent_stats.get('role', '').upper()} | {agent_stats.get('chars', 0)} chars | {agent_stats.get('elapsed', 0.0):.1f}s{ORCH_RESET}"
        )

    decision = state.get("last_decision")
    if isinstance(decision, dict):
        conf = float(decision.get("confidence", 0.0))
        goal = float(decision.get("goal_coverage", 0.0))
        conv = float(decision.get("convergence_delta", 0.0))
        lines.append(f"{ORCH_COLOR}{'─' * width}{ORCH_RESET}")
        lines.append(
            f"{ORCH_COLOR}  Judge: {decision.get('status', 'CONTINUE')} | reason: {decision.get('termination_reason', 'unknown')}{ORCH_RESET}"
        )
        lines.append(
            f"{ORCH_COLOR}  Confidence  {conf:>5.2f} {_render_progress_bar(conf, 20)} | target {state.get('confidence_target', 0.9):.2f}{ORCH_RESET}"
        )
        lines.append(
            f"{ORCH_COLOR}  Goal Cover  {goal:>5.2f} {_render_progress_bar(goal, 20)} | target {state.get('goal_target', 0.9):.2f}{ORCH_RESET}"
        )
        lines.append(
            f"{ORCH_COLOR}  Converge    {conv:>5.2f} {_render_progress_bar(conv, 20)} | target {state.get('convergence_target', 0.85):.2f}{ORCH_RESET}"
        )

    events = list(state.get("events", []))[-6:]
    if events:
        lines.append(f"{ORCH_COLOR}{'─' * width}{ORCH_RESET}")
        lines.append(f"{ORCH_COLOR}  Recent events:{ORCH_RESET}")
        for e in events:
            lines.append(f"{ORCH_COLOR}{ORCH_DIM}   • {e}{ORCH_RESET}")

    if state.get("log_path"):
        lines.append(f"{ORCH_COLOR}{'─' * width}{ORCH_RESET}")
        lines.append(f"{ORCH_COLOR}{ORCH_DIM}  Log: {state['log_path']}{ORCH_RESET}")

    _draw_orchestrator_frame("\n".join(lines))


def print_scoreboard(
    turn_count: int,
    decision: dict,
    *,
    confidence_target: float,
    goal_target: float,
    convergence_target: float,
) -> None:
    panel_width = min(120, _term_width())
    conf = float(decision.get("confidence", 0.0))
    goal = float(decision.get("goal_coverage", 0.0))
    conv = float(decision.get("convergence_delta", 0.0))
    status = str(decision.get("status", "CONTINUE"))
    novelty = bool(decision.get("diminishing_returns", True))
    reason = str(decision.get("termination_reason", ""))

    print(f"{ORCH_COLOR}{_line('─')}{ORCH_RESET}")
    title = f"  STATE SNAPSHOT — Turn {turn_count} | Judge: {status}"
    print(f"{ORCH_COLOR}{ORCH_BOLD}{_pad_right(title, panel_width)}{ORCH_RESET}")

    def row(name: str, value: float, target: float) -> str:
        bar = _render_progress_bar(value, width=22)
        marker = "✓" if value >= target else "•"
        return f"  {name:<13} {value:>5.2f} / {target:>4.2f}  {bar}  {marker}"

    print(f"{ORCH_COLOR}{row('Confidence', conf, confidence_target)}{ORCH_RESET}")
    print(f"{ORCH_COLOR}{row('Goal Coverage', goal, goal_target)}{ORCH_RESET}")
    print(f"{ORCH_COLOR}{row('Convergence', conv, convergence_target)}{ORCH_RESET}")
    novelty_text = "new info" if novelty else "mostly rephrasing"
    print(f"{ORCH_COLOR}  Novelty       {novelty_text}{ORCH_RESET}")

    blockers = []
    if conf < confidence_target:
        blockers.append(f"confidence {conf:.2f} < {confidence_target:.2f}")
    if goal < goal_target:
        blockers.append(f"goal {goal:.2f} < {goal_target:.2f}")
    if conv < convergence_target:
        blockers.append(f"convergence {conv:.2f} < {convergence_target:.2f}")

    if reason == "max_turns_reached":
        explain = "forced stop: max turn limit reached"
    elif reason == "min_turns_warmup":
        explain = "warmup: waiting for minimum turn count"
    elif status == "DONE":
        explain = "termination criteria satisfied"
    elif blockers:
        explain = "continue because " + ", ".join(blockers)
    else:
        explain = (
            reason.replace("_", " ") if reason else "continue for additional refinement"
        )
    print(f"{ORCH_COLOR}  Why now       {explain}{ORCH_RESET}")
    print(f"{ORCH_COLOR}{_line('─')}{ORCH_RESET}")


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def init_log(
    log_path: str,
    goal: str,
    execution_mode: str,
    *,
    hybrid_parallel_rounds: int = 0,
) -> None:
    data = {
        "schema_version": 2,
        "goal": goal,
        "execution_mode": execution_mode,
        "hybrid_parallel_rounds": hybrid_parallel_rounds,
        "runtime_mode": (
            "parallel"
            if execution_mode == "hybrid" and hybrid_parallel_rounds > 0
            else "sequential"
        )
        if execution_mode == "hybrid"
        else execution_mode,
        "hybrid_stage": (
            "parallel"
            if execution_mode == "hybrid" and hybrid_parallel_rounds > 0
            else "sequential"
        )
        if execution_mode == "hybrid"
        else execution_mode,
        "fallback_reason": None,
        "turns": [],
        "status": "running",
        "final_output": None,
        "created_at": _now(),
        "updated_at": _now(),
    }
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    _write_log(log_path, data)


def append_turn(
    log_path: str,
    agent: str,
    role: str,
    content: str,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    data = _read_log(log_path)
    words = content.split()
    word_count = len(words)
    char_count = len(content)
    reading_seconds = round(word_count / 3.8, 1)  # ~228 wpm
    entry: dict[str, Any] = {
        "turn": len(data["turns"]) + 1,
        "agent": agent,
        "role": role,
        "content": content,
        "char_count": char_count,
        "word_count": word_count,
        "reading_seconds": reading_seconds,
        "timestamp": _now(),
    }
    if metadata:
        entry["metadata"] = metadata
    data["turns"].append(entry)
    data["updated_at"] = _now()
    _write_log(log_path, data)


def update_log_runtime_state(
    log_path: str,
    *,
    runtime_mode: Optional[str] = None,
    hybrid_stage: Optional[str] = None,
    fallback_reason: Optional[str] = None,
) -> None:
    data = _read_log(log_path)
    if runtime_mode is not None:
        data["runtime_mode"] = runtime_mode
    if hybrid_stage is not None:
        data["hybrid_stage"] = hybrid_stage
    if fallback_reason is not None:
        data["fallback_reason"] = fallback_reason
    data["updated_at"] = _now()
    _write_log(log_path, data)


def mark_done(log_path: str, final: str) -> None:
    data = _read_log(log_path)
    data["status"] = "done"
    data["final_output"] = final
    data["updated_at"] = _now()
    _write_log(log_path, data)


def _read_log(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_log(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_history(log_path: str, max_turns: int) -> str:
    data = _read_log(log_path)
    turns = data["turns"]
    window = turns[-max_turns:] if len(turns) > max_turns else turns
    lines = [f"ORIGINAL GOAL: {data['goal']}", "", "--- CONVERSATION HISTORY ---"]
    for t in window:
        lines.append(f"\n[Turn {t['turn']} - {t['agent'].upper()}]")
        lines.append(t["content"])
    lines.append("\n--- END HISTORY ---")
    return "\n".join(lines)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z]{3,}", text.lower()))


def _compute_local_metrics(log_path: str, turn_count: int, max_turns: int) -> dict:
    data = _read_log(log_path)
    non_judge = [t for t in data.get("turns", []) if t.get("agent") != "judge"]
    if not non_judge:
        return {
            "confidence": 0.0,
            "goal_coverage": 0.0,
            "convergence_delta": 0.0,
            "diminishing_returns": True,
        }

    last_turn = non_judge[-1]
    last_text = last_turn.get("content", "")
    last_tokens = _tokenize(last_text)

    # Find latest proposer + critic turns for convergence overlap.
    last_prop = next(
        (t for t in reversed(non_judge) if t.get("agent") == "proposer"), None
    )
    last_crit = next(
        (t for t in reversed(non_judge) if t.get("agent") == "critic"), None
    )
    prop_tokens = _tokenize(last_prop.get("content", "") if last_prop else "")
    crit_tokens = _tokenize(last_crit.get("content", "") if last_crit else "")

    overlap = 0.0
    if prop_tokens and crit_tokens:
        overlap = len(prop_tokens & crit_tokens) / max(
            1, min(len(prop_tokens), len(crit_tokens))
        )

    # Coverage grows with progress and presence of actionable framing.
    progress = min(1.0, turn_count / max(1, min(max_turns, 8)))
    signal_terms = {
        "recommend",
        "recommendation",
        "bottom",
        "line",
        "cost",
        "tradeoff",
        "when",
        "avoid",
        "should",
        "steps",
        "guardrails",
        "decision",
    }
    signal_hit_ratio = len(last_tokens & signal_terms) / len(signal_terms)
    goal_coverage = min(1.0, 0.65 * progress + 0.35 * min(1.0, signal_hit_ratio * 4.0))

    # Diminishing returns (current schema: True means new info added).
    previous_same_agent = next(
        (
            t
            for t in reversed(non_judge[:-1])
            if t.get("agent") == last_turn.get("agent")
        ),
        None,
    )
    novelty_ratio = 0.0
    if previous_same_agent:
        prev_tokens = _tokenize(previous_same_agent.get("content", ""))
        if last_tokens:
            novelty_ratio = len(last_tokens - prev_tokens) / max(1, len(last_tokens))
    else:
        novelty_ratio = 1.0
    diminishing_returns = novelty_ratio >= 0.18

    convergence_delta = min(1.0, max(0.05, 0.2 + overlap * 0.8))
    confidence = min(
        1.0,
        0.45 * goal_coverage
        + 0.45 * convergence_delta
        + 0.10 * (0.0 if diminishing_returns else 1.0),
    )

    return {
        "confidence": round(confidence, 2),
        "goal_coverage": round(goal_coverage, 2),
        "convergence_delta": round(convergence_delta, 2),
        "diminishing_returns": diminishing_returns,
    }


def _normalize_judge_decision(decision: dict, fallback_metrics: dict) -> dict:
    normalized = dict(decision)

    for key in ("confidence", "goal_coverage", "convergence_delta"):
        val = normalized.get(key)
        if not isinstance(val, (int, float)):
            normalized[key] = fallback_metrics[key]
            continue
        normalized[key] = round(min(1.0, max(0.0, float(val))), 2)

    if not isinstance(normalized.get("diminishing_returns"), bool):
        normalized["diminishing_returns"] = fallback_metrics["diminishing_returns"]

    metrics_all_zero = (
        normalized["confidence"] == 0.0
        and normalized["goal_coverage"] == 0.0
        and normalized["convergence_delta"] == 0.0
    )
    if metrics_all_zero:
        normalized["confidence"] = fallback_metrics["confidence"]
        normalized["goal_coverage"] = fallback_metrics["goal_coverage"]
        normalized["convergence_delta"] = fallback_metrics["convergence_delta"]
        normalized["diminishing_returns"] = fallback_metrics["diminishing_returns"]

    if not isinstance(normalized.get("status"), str):
        normalized["status"] = "CONTINUE"
    status_upper = normalized["status"].upper()
    normalized["status"] = (
        status_upper if status_upper in {"DONE", "CONTINUE"} else "CONTINUE"
    )

    steering = normalized.get("steering", "")
    normalized["steering"] = steering if isinstance(steering, str) else ""
    return normalized


def run_judge(
    log_path: str,
    judge_cfg: dict,
    sliding_window: int,
    turn_count: int,
    max_turns: int,
    last: Optional[dict],
    min_turns: int = 4,
    execution_mode: str = "sequential",
) -> dict:
    if turn_count > max_turns:
        return {
            "status": "DONE",
            "confidence": 0.0,
            "goal_coverage": 0.0,
            "convergence_delta": 0.0,
            "diminishing_returns": False,
            "steering": "",
            "termination_reason": "max_turns_reached",
        }

    # Enforce minimum turns — the debate is meaningless if the Critic
    # never gets to speak. Require at least min_turns before allowing DONE.
    if turn_count < min_turns:
        logger.info(
            f"Judge skipped — only {turn_count}/{min_turns} minimum turns completed."
        )
        return {
            "status": "CONTINUE",
            "confidence": 0.0,
            "goal_coverage": 0.0,
            "convergence_delta": 0.0,
            "diminishing_returns": True,
            "steering": "",  # No steering needed — just warming up
            "termination_reason": "min_turns_warmup",
        }

    threshold = judge_cfg.get("termination_confidence_threshold", 0.85)
    target_goal = judge_cfg.get("target_goal_coverage", 0.8)
    target_convergence = judge_cfg.get("target_convergence", 0.7)
    fallback_metrics = _compute_local_metrics(log_path, turn_count, max_turns)
    history = format_history(log_path, sliding_window)

    steering_target = (
        "next round" if execution_mode == "parallel" else "next agent turn"
    )

    prompt = f"""Review the following conversation and evaluate its current state.

{history}

Termination threshold: {threshold}

Respond ONLY with a single valid JSON object. No prose, no markdown, no code fences.

Example:
{{
  "status": "CONTINUE",
  "confidence": 0.65,
  "goal_coverage": 0.80,
  "convergence_delta": 0.60,
  "diminishing_returns": true,
  "steering": "Agent A should address the caching concern raised by Agent B."
}}

Rules:
- status: exactly "DONE" or "CONTINUE"
- confidence, goal_coverage, convergence_delta: floats 0.0-1.0
- diminishing_returns: true if new info added this turn, false if rephrasing
- steering: quoted string for the {steering_target} (empty string if DONE)
- DONE only if confidence >= {threshold} AND goal_coverage >= {target_goal} AND convergence_delta >= {target_convergence}
- CONTINUE if diminishing_returns is true
"""

    raw = call_model(judge_cfg["model"], judge_cfg["system_prompt"], prompt, 0.1)

    try:
        clean = raw.strip()
        if clean.startswith("```"):
            clean = "\n".join(
                l for l in clean.split("\n") if not l.startswith("```")
            ).strip()
        decision = json.loads(clean)
        required = {
            "status",
            "confidence",
            "goal_coverage",
            "convergence_delta",
            "diminishing_returns",
            "steering",
        }
        if not required.issubset(decision.keys()):
            raise ValueError(f"Missing: {required - decision.keys()}")
        decision = _normalize_judge_decision(decision, fallback_metrics)
        if decision["status"] == "DONE":
            if (
                decision["confidence"] < threshold
                or decision["goal_coverage"] < target_goal
                or decision["convergence_delta"] < target_convergence
            ):
                logger.warning(
                    "Judge said DONE but criteria not met. Overriding to CONTINUE."
                )
                decision["status"] = "CONTINUE"
                decision["steering"] = decision.get("steering") or "Continue refining."
                decision["termination_reason"] = "thresholds_not_met"
            else:
                decision["termination_reason"] = "thresholds_met"
        else:
            if decision["diminishing_returns"]:
                decision["termination_reason"] = "new_information_still_emerging"
            else:
                decision["termination_reason"] = "refinement_needed"

        if turn_count >= max_turns and decision["status"] != "DONE":
            decision["status"] = "DONE"
            decision["steering"] = ""
            decision["termination_reason"] = "max_turns_reached"

        return decision
    except Exception as e:
        logger.error(f"Judge parse error: {e}. Raw: {raw[:150]}")
        prev = last or {}
        merged_metrics = {
            "confidence": prev.get("confidence", fallback_metrics["confidence"]),
            "goal_coverage": prev.get(
                "goal_coverage", fallback_metrics["goal_coverage"]
            ),
            "convergence_delta": prev.get(
                "convergence_delta", fallback_metrics["convergence_delta"]
            ),
            "diminishing_returns": fallback_metrics["diminishing_returns"],
        }
        fallback_status = "DONE" if turn_count >= max_turns else "CONTINUE"
        fallback_reason = (
            "max_turns_reached"
            if turn_count >= max_turns
            else "judge_parse_error_fallback"
        )
        return {
            "status": fallback_status,
            "confidence": merged_metrics["confidence"],
            "goal_coverage": merged_metrics["goal_coverage"],
            "convergence_delta": merged_metrics["convergence_delta"],
            "diminishing_returns": merged_metrics["diminishing_returns"],
            "steering": "" if fallback_status == "DONE" else "Continue the debate.",
            "termination_reason": fallback_reason,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--execution-mode",
        choices=["sequential", "parallel", "hybrid"],
        default=None,
        help="Override execution mode from config",
    )
    parser.add_argument(
        "--prompt-goal",
        action="store_true",
        help="Always prompt for goal in this orchestrator pane",
    )
    args = parser.parse_args()

    config = load_config(str(PPP_DIR / args.config))
    agent_a = config["agent_a"]
    agent_b = config["agent_b"]
    judge_cfg = config["judge"]
    orch_cfg = config.get("orchestrator", {})
    http_log_level = str(orch_cfg.get("http_log_level", "WARNING")).upper()
    logging.getLogger("httpx").setLevel(
        getattr(logging, http_log_level, logging.WARNING)
    )
    logging.getLogger("httpcore").setLevel(
        getattr(logging, http_log_level, logging.WARNING)
    )
    sliding_window = orch_cfg.get("sliding_window_turns", 20)
    max_turns = judge_cfg.get("max_turns", 16)
    min_turns = judge_cfg.get("min_turns", 4)
    confidence_target = float(judge_cfg.get("termination_confidence_threshold", 0.90))
    goal_target = float(judge_cfg.get("target_goal_coverage", 0.90))
    convergence_target = float(judge_cfg.get("target_convergence", 0.90))
    output_dir = orch_cfg.get("output_dir", "runs")
    execution_mode = str(
        args.execution_mode or orch_cfg.get("execution_mode", "sequential")
    ).lower()
    if execution_mode not in {"sequential", "parallel", "hybrid"}:
        raise RuntimeError(f"Invalid execution mode: {execution_mode}")
    configured_execution_mode = execution_mode

    hybrid_parallel_rounds = int(orch_cfg.get("hybrid_parallel_rounds", 2))
    if hybrid_parallel_rounds < 0:
        logger.warning(
            "hybrid_parallel_rounds cannot be negative. Clamping to 0 from %s.",
            hybrid_parallel_rounds,
        )
        hybrid_parallel_rounds = 0

    if execution_mode == "parallel":
        if max_turns < 2:
            raise RuntimeError("Parallel execution mode requires judge.max_turns >= 2.")
        if max_turns % 2 != 0:
            adjusted = max_turns - 1
            logger.warning(
                "Parallel mode requires even max_turns. Adjusting from %s to %s.",
                max_turns,
                adjusted,
            )
            max_turns = adjusted
        if min_turns % 2 != 0:
            adjusted = min_turns + 1
            logger.info(
                "Parallel mode rounds min_turns up to an even value: %s -> %s.",
                min_turns,
                adjusted,
            )
            min_turns = adjusted
        if min_turns > max_turns:
            logger.warning(
                "Parallel mode min_turns (%s) exceeds max_turns (%s). Clamping min_turns.",
                min_turns,
                max_turns,
            )
            min_turns = max_turns

    planned_parallel_rounds = 0
    if configured_execution_mode == "hybrid":
        if max_turns < 2 and hybrid_parallel_rounds > 0:
            logger.warning(
                "Hybrid configured with parallel rounds but max_turns < 2. Running fully sequential."
            )
            hybrid_parallel_rounds = 0
        planned_parallel_rounds = min(hybrid_parallel_rounds, max_turns // 2)
        execution_mode = "parallel" if planned_parallel_rounds > 0 else "sequential"

    goal_file = PPP_DIR / "run_goal.txt"
    if args.prompt_goal:
        print("\nEnter the goal for this Convergence run.")
        goal = input("Goal: ").strip()
    else:
        goal = (
            goal_file.read_text(encoding="utf-8").strip()
            if goal_file.exists()
            else input("Goal: ").strip()
        )

    if not goal:
        raise RuntimeError("Goal is required to start a run.")

    run_id = "ppp-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = str(PPP_DIR / output_dir / run_id / "message_log.json")
    init_log(
        log_path,
        goal,
        configured_execution_mode,
        hybrid_parallel_rounds=planned_parallel_rounds,
    )
    update_log_runtime_state(
        log_path,
        runtime_mode=execution_mode,
        hybrid_stage=(
            "parallel"
            if configured_execution_mode == "hybrid" and planned_parallel_rounds > 0
            else (
                "sequential"
                if configured_execution_mode == "hybrid"
                else execution_mode
            )
        ),
    )

    display_clear("agent_a")
    display_clear("agent_b")

    ui_state: dict[str, Any] = {
        "run_id": run_id,
        "goal": goal,
        "phase": "running",
        "active_pane": "orchestrator",
        "turn_count": 0,
        "max_turns": max_turns,
        "events": ["Run initialized"],
        "spinner_line": "",
        "last_agent_stats": None,
        "last_decision": None,
        "confidence_target": confidence_target,
        "goal_target": goal_target,
        "convergence_target": convergence_target,
        "log_path": log_path,
        "execution_mode": configured_execution_mode,
        "runtime_mode": execution_mode,
        "hybrid_stage": (
            "parallel"
            if configured_execution_mode == "hybrid" and planned_parallel_rounds > 0
            else (
                "sequential"
                if configured_execution_mode == "hybrid"
                else configured_execution_mode
            )
        ),
        "hybrid_round_target": planned_parallel_rounds,
    }
    render_orchestrator_panel(ui_state)

    turn_count = 0
    steering: Optional[str] = None
    last_decision: Optional[dict] = None
    agents = [("agent_a", agent_a), ("agent_b", agent_b)]
    seq = 0
    parallel_round = 0
    ui_state["hybrid_parallel_rounds_done"] = 0

    estimated_agent_seconds: dict[str, Optional[float]] = {
        "agent_a": None,
        "agent_b": None,
    }
    estimated_judge_seconds: Optional[float] = None
    estimated_synth_seconds: Optional[float] = None

    write_status(
        "orchestrator",
        "running",
        "Debate started. Waiting for agent turn.",
    )
    write_global_state("orchestrator", "running", "Debate started")
    write_status("agent_a", "idle", "Waiting for turn.")
    write_status("agent_b", "idle", "Waiting for turn.")
    write_status("visualizer", "monitoring", "Watching latest run log.")

    while turn_count < max_turns:
        if execution_mode == "parallel":
            # One round = both agents respond concurrently, then one judge step.
            if turn_count + 2 > max_turns:
                break

            parallel_agents = [("agent_a", agent_a), ("agent_b", agent_b)]
            prompts: dict[str, str] = {}
            for p_key, p_cfg in parallel_agents:
                history = format_history(log_path, sliding_window)
                parts = [p_cfg["system_prompt"], "", history, ""]
                if steering:
                    parts += [f"JUDGE STEERING FOR THIS ROUND: {steering}", ""]
                parts.append(
                    f"You are the {p_cfg['role'].upper()}. Respond now based on the conversation history above."
                )
                prompts[p_key] = "\n".join(parts)

            ui_state["phase"] = "parallel_round"
            ui_state["active_pane"] = "agent_a+agent_b"
            ui_state["events"].append(
                f"Parallel round starting (turns {turn_count + 1}-{turn_count + 2})"
            )
            render_orchestrator_panel(ui_state)

            write_status(
                "orchestrator",
                "agent_turn",
                f"Parallel round running (next turns {turn_count + 1}-{turn_count + 2}).",
            )
            write_global_state(
                "agent_a+agent_b", "processing", "Both models processing concurrently"
            )
            write_status("agent_a", "processing", "Thinking for parallel round...")
            write_status("agent_b", "processing", "Thinking for parallel round...")

            responses: dict[str, str] = {}
            timings: dict[str, float] = {}

            def _call_one(p_key: str, p_cfg: dict) -> tuple[str, float]:
                t0 = time.time()
                out = call_model(
                    p_cfg["model"],
                    p_cfg["system_prompt"],
                    prompts[p_key],
                    p_cfg.get("temperature", 0.7),
                )
                return out, time.time() - t0

            parallel_failures: dict[str, str] = {}
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = {
                    pool.submit(_call_one, p_key, p_cfg): (p_key, p_cfg)
                    for p_key, p_cfg in parallel_agents
                }
                while futures:
                    done = [f for f in list(futures.keys()) if f.done()]
                    for fut in done:
                        p_key, p_cfg = futures.pop(fut)
                        try:
                            out, elapsed = fut.result()
                        except Exception as exc:
                            err = f"{type(exc).__name__}: {exc}"
                            parallel_failures[p_key] = err
                            write_status(
                                p_key,
                                "error",
                                "Parallel call failed; retrying once...",
                            )
                            ui_state["events"].append(
                                f"{p_cfg['role'].upper()} failed; retrying once"
                            )
                            continue
                        responses[p_key] = out
                        timings[p_key] = elapsed
                        estimated_agent_seconds[p_key] = update_estimate(
                            estimated_agent_seconds.get(p_key), elapsed
                        )
                        write_status(
                            p_key,
                            "completed",
                            f"Parallel round response complete ({len(out)} chars).",
                        )
                        ui_state["events"].append(
                            f"{p_cfg['role'].upper()} complete in {elapsed:.1f}s ({len(out)} chars)"
                        )
                    ui_state["spinner_line"] = "⠋ BOTH MODELS processing concurrently"
                    render_orchestrator_panel(ui_state)
                    time.sleep(0.12)

            ui_state["spinner_line"] = ""

            for p_key, p_cfg in parallel_agents:
                if p_key in responses:
                    continue
                try:
                    out, elapsed = _call_one(p_key, p_cfg)
                    responses[p_key] = out
                    timings[p_key] = elapsed
                    estimated_agent_seconds[p_key] = update_estimate(
                        estimated_agent_seconds.get(p_key), elapsed
                    )
                    write_status(
                        p_key,
                        "completed",
                        f"Parallel round response complete after retry ({len(out)} chars).",
                    )
                    ui_state["events"].append(
                        f"{p_cfg['role'].upper()} recovered on retry"
                    )
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                    parallel_failures[p_key] = err
                    write_status(
                        p_key,
                        "error",
                        "Parallel round failed; switching to sequential mode.",
                    )
                    ui_state["events"].append(
                        f"{p_cfg['role'].upper()} failed after retry"
                    )

            if len(responses) != 2:
                for p_key in ("agent_a", "agent_b"):
                    if p_key in responses:
                        write_status(
                            p_key,
                            "idle",
                            "Round canceled due to peer failure. Waiting for fallback mode.",
                        )
                ui_state["spinner_line"] = ""
                ui_state["phase"] = "running"
                ui_state["active_pane"] = "orchestrator"
                ui_state["events"].append(
                    "Parallel round failed; switched to sequential fallback"
                )
                execution_mode = "sequential"
                ui_state["runtime_mode"] = execution_mode
                if configured_execution_mode == "hybrid":
                    ui_state["hybrid_stage"] = "sequential"
                    update_log_runtime_state(
                        log_path,
                        runtime_mode="sequential",
                        hybrid_stage="sequential",
                        fallback_reason="parallel_round_failure",
                    )
                render_orchestrator_panel(ui_state)
                write_status(
                    "orchestrator",
                    "running",
                    "Parallel round failed; switched to sequential fallback mode.",
                )
                write_global_state(
                    "orchestrator",
                    "running",
                    "Parallel round failure triggered sequential fallback",
                )
                continue

            # Deterministic append order for reproducibility: proposer then critic.
            parallel_round += 1
            if configured_execution_mode == "hybrid":
                ui_state["hybrid_parallel_rounds_done"] = parallel_round
            for p_key in ("agent_a", "agent_b"):
                p_cfg = dict(parallel_agents)[p_key]
                turn_count += 1
                ui_state["turn_count"] = turn_count
                display_turn_header(p_key, turn_count, p_cfg["role"], p_cfg["model"])
                display_write(p_key, responses[p_key] + "\n")
                append_turn(
                    log_path,
                    p_cfg["role"],
                    p_key,
                    responses[p_key],
                    metadata={
                        "execution_mode": "parallel",
                        "round": parallel_round,
                        "shared_history": True,
                        "parallel_slot": p_key,
                    },
                )

            ui_state["last_agent_stats"] = {
                "role": "parallel",
                "chars": len(responses["agent_a"]) + len(responses["agent_b"]),
                "elapsed": max(timings.values()) if timings else 0.0,
            }
            ui_state["events"].append("Parallel round appended to transcript")
            render_orchestrator_panel(ui_state)

            # Judge once per parallel round.
            ui_state["phase"] = "judging"
            ui_state["active_pane"] = "orchestrator"
            ui_state["events"].append(
                f"Judge evaluating after parallel round at turn {turn_count}"
            )
            render_orchestrator_panel(ui_state)

            write_status(
                "orchestrator",
                "judging",
                f"Judge evaluating turn {turn_count}.",
                eta_seconds=estimated_judge_seconds,
            )
            write_global_state(
                "orchestrator", "judging", f"Judge evaluating turn {turn_count}"
            )

            def _judge_tick_parallel(
                label: str, elapsed: float, eta: Optional[float], frame: str
            ) -> None:
                eta_part = f" | ETA ~{eta:.0f}s" if eta else ""
                ui_state["spinner_line"] = f"{frame} {label} | {elapsed:.1f}s{eta_part}"
                render_orchestrator_panel(ui_state)

            decision, judge_elapsed = run_with_spinner(
                "JUDGE evaluating",
                lambda: run_judge(
                    log_path,
                    judge_cfg,
                    sliding_window,
                    turn_count,
                    max_turns,
                    last_decision,
                    min_turns,
                    execution_mode,
                ),
                eta_seconds=estimated_judge_seconds,
                on_tick=_judge_tick_parallel,
            )
            estimated_judge_seconds = update_estimate(
                estimated_judge_seconds, judge_elapsed
            )
            last_decision = decision

            conf = decision.get("confidence", 0.0)
            ui_state["spinner_line"] = ""
            ui_state["last_decision"] = decision
            ui_state["events"].append(
                f"Judge {decision['status']} conf={conf:.2f} goal={decision.get('goal_coverage', 0):.2f} conv={decision.get('convergence_delta', 0):.2f}"
            )
            render_orchestrator_panel(ui_state)

            judge_summary = (
                f"status={decision['status']} | confidence={conf:.2f} | "
                f"goal_coverage={decision.get('goal_coverage', 0):.2f} | "
                f"convergence_delta={decision.get('convergence_delta', 0):.2f} | "
                f"diminishing_returns={decision['diminishing_returns']} | "
                f"reason={decision.get('termination_reason', 'unknown')}"
            )
            if decision.get("steering"):
                judge_summary += f"\nsteering: {decision['steering']}"
            append_turn(
                log_path,
                "judge",
                "judge",
                judge_summary,
                metadata={
                    "execution_mode": "parallel",
                    "round": parallel_round,
                    "shared_history": True,
                },
            )

            if decision["status"] == "DONE":
                ui_state["phase"] = "synthesizing"
                ui_state["active_pane"] = "orchestrator"
                ui_state["events"].append(f"DONE at turn {turn_count}; synthesizing")
                render_orchestrator_panel(ui_state)
                write_status("orchestrator", "synthesizing", "Building final output.")
                write_global_state(
                    "orchestrator", "synthesizing", "Generating final synthesis"
                )
                break

            steering = decision.get("steering") or None

            if (
                configured_execution_mode == "hybrid"
                and planned_parallel_rounds > 0
                and parallel_round >= planned_parallel_rounds
                and turn_count < max_turns
            ):
                execution_mode = "sequential"
                ui_state["runtime_mode"] = execution_mode
                ui_state["hybrid_stage"] = "sequential"
                update_log_runtime_state(
                    log_path,
                    runtime_mode="sequential",
                    hybrid_stage="sequential",
                )
                ui_state["phase"] = "running"
                ui_state["active_pane"] = "orchestrator"
                ui_state["events"].append(
                    "Hybrid transition: parallel exploration complete, entering sequential refinement"
                )
                render_orchestrator_panel(ui_state)
                write_status(
                    "orchestrator",
                    "running",
                    "Hybrid transition: entering sequential refinement stage.",
                )
                write_global_state(
                    "orchestrator",
                    "running",
                    "Hybrid mode switched to sequential refinement",
                )
            continue

        agent_key, agent_cfg = agents[seq % 2]
        seq += 1
        turn_count += 1

        role = agent_cfg["role"]
        model = agent_cfg["model"]

        ui_state["turn_count"] = turn_count
        ui_state["phase"] = "agent_turn"
        ui_state["active_pane"] = agent_key
        ui_state["events"].append(f"Turn {turn_count} started: {role}")
        render_orchestrator_panel(ui_state)

        display_turn_header(agent_key, turn_count, role, model)

        history = format_history(log_path, sliding_window)
        parts = [agent_cfg["system_prompt"], "", history, ""]
        if steering:
            parts += [f"JUDGE STEERING FOR THIS TURN: {steering}", ""]
        parts.append(
            f"You are the {role.upper()}. Respond now based on the conversation history above."
        )
        user_prompt = "\n".join(parts)

        write_status(
            "orchestrator",
            "agent_turn",
            f"Running {role} (turn {turn_count}).",
            eta_seconds=estimated_agent_seconds.get(agent_key),
        )
        write_global_state(
            agent_key, "processing", f"{role} is thinking (turn {turn_count})"
        )
        write_status(
            agent_key,
            "processing",
            f"Thinking for turn {turn_count}...",
            eta_seconds=estimated_agent_seconds.get(agent_key),
        )
        other_agent = "agent_b" if agent_key == "agent_a" else "agent_a"
        write_status(other_agent, "idle", "Waiting for other agent response.")

        def _agent_tick(
            label: str, elapsed: float, eta: Optional[float], frame: str
        ) -> None:
            eta_part = f" | ETA ~{eta:.0f}s" if eta else ""
            ui_state["spinner_line"] = f"{frame} {label} | {elapsed:.1f}s{eta_part}"
            render_orchestrator_panel(ui_state)

        response, elapsed = run_with_spinner(
            f"{role.upper()} processing",
            lambda: call_model(
                model,
                agent_cfg["system_prompt"],
                user_prompt,
                agent_cfg.get("temperature", 0.7),
            ),
            eta_seconds=estimated_agent_seconds.get(agent_key),
            on_tick=_agent_tick,
        )
        estimated_agent_seconds[agent_key] = update_estimate(
            estimated_agent_seconds.get(agent_key), elapsed
        )
        ui_state["spinner_line"] = ""
        ui_state["last_agent_stats"] = {
            "role": role,
            "chars": len(response),
            "elapsed": elapsed,
        }
        ui_state["events"].append(f"Turn {turn_count} complete ({len(response)} chars)")
        render_orchestrator_panel(ui_state)

        write_status(agent_key, "completed", f"Turn {turn_count} response complete.")

        display_write(agent_key, response + "\n")
        append_turn(
            log_path,
            role,
            agent_key,
            response,
            metadata={
                "execution_mode": "sequential",
                "round": turn_count,
                "shared_history": False,
            },
        )

        ui_state["phase"] = "judging"
        ui_state["active_pane"] = "orchestrator"
        ui_state["events"].append(f"Judge evaluating turn {turn_count}")
        render_orchestrator_panel(ui_state)
        write_status(
            "orchestrator",
            "judging",
            f"Judge evaluating turn {turn_count}.",
            eta_seconds=estimated_judge_seconds,
        )
        write_global_state(
            "orchestrator", "judging", f"Judge evaluating turn {turn_count}"
        )

        def _judge_tick(
            label: str, elapsed: float, eta: Optional[float], frame: str
        ) -> None:
            eta_part = f" | ETA ~{eta:.0f}s" if eta else ""
            ui_state["spinner_line"] = f"{frame} {label} | {elapsed:.1f}s{eta_part}"
            render_orchestrator_panel(ui_state)

        decision, judge_elapsed = run_with_spinner(
            "JUDGE evaluating",
            lambda: run_judge(
                log_path,
                judge_cfg,
                sliding_window,
                turn_count,
                max_turns,
                last_decision,
                min_turns,
                execution_mode,
            ),
            eta_seconds=estimated_judge_seconds,
            on_tick=_judge_tick,
        )
        estimated_judge_seconds = update_estimate(
            estimated_judge_seconds, judge_elapsed
        )
        last_decision = decision

        conf = decision.get("confidence", 0.0)
        ui_state["spinner_line"] = ""
        ui_state["last_decision"] = decision
        ui_state["events"].append(
            f"Judge {decision['status']} conf={conf:.2f} goal={decision.get('goal_coverage', 0):.2f} conv={decision.get('convergence_delta', 0):.2f}"
        )
        render_orchestrator_panel(ui_state)

        judge_summary = (
            f"status={decision['status']} | confidence={conf:.2f} | "
            f"goal_coverage={decision.get('goal_coverage', 0):.2f} | "
            f"convergence_delta={decision.get('convergence_delta', 0):.2f} | "
            f"diminishing_returns={decision['diminishing_returns']} | "
            f"reason={decision.get('termination_reason', 'unknown')}"
        )
        if decision.get("steering"):
            judge_summary += f"\nsteering: {decision['steering']}"
        append_turn(
            log_path,
            "judge",
            "judge",
            judge_summary,
            metadata={
                "execution_mode": "sequential",
                "round": turn_count,
                "shared_history": False,
            },
        )

        if decision["status"] == "DONE":
            ui_state["phase"] = "synthesizing"
            ui_state["active_pane"] = "orchestrator"
            ui_state["events"].append(f"DONE at turn {turn_count}; synthesizing")
            render_orchestrator_panel(ui_state)
            write_status("orchestrator", "synthesizing", "Building final output.")
            write_global_state(
                "orchestrator", "synthesizing", "Generating final synthesis"
            )
            break

        steering = decision.get("steering") or None

    # Synthesis
    data = _read_log(log_path)
    debate = "\n\n".join(
        f"[{t['agent'].upper()} — Turn {t['turn']}]\n{t['content']}"
        for t in data["turns"]
        if t["agent"] != "judge"
    )

    def _synth_tick(
        label: str, elapsed: float, eta: Optional[float], frame: str
    ) -> None:
        eta_part = f" | ETA ~{eta:.0f}s" if eta else ""
        ui_state["spinner_line"] = f"{frame} {label} | {elapsed:.1f}s{eta_part}"
        render_orchestrator_panel(ui_state)

    final, synth_elapsed = run_with_spinner(
        "SYNTHESIS generating",
        lambda: call_model(
            model=agent_a["model"],
            system_prompt=(
                "You are a synthesis agent. Given a debate between a Proposer and a Critic "
                "working towards a user goal, produce a clean, final, consolidated output "
                "that incorporates the best of both perspectives. Be concrete and complete."
            ),
            user_prompt=f"ORIGINAL GOAL: {goal}\n\nDEBATE TRANSCRIPT:\n{debate}\n\nProduce the final synthesized output now.",
            temperature=0.3,
        ),
        eta_seconds=estimated_synth_seconds,
        on_tick=_synth_tick,
    )
    estimated_synth_seconds = update_estimate(estimated_synth_seconds, synth_elapsed)

    mark_done(log_path, final)

    write_status("orchestrator", "done", "Run complete.")
    write_global_state("orchestrator", "done", "Run complete")
    write_status("agent_a", "idle", "Waiting for next run.")
    write_status("agent_b", "idle", "Waiting for next run.")
    write_status("visualizer", "idle", "Waiting for next run.")

    ui_state["phase"] = "done"
    ui_state["active_pane"] = "orchestrator"
    ui_state["spinner_line"] = ""
    ui_state["events"].append("Final synthesis complete")
    render_orchestrator_panel(ui_state)


if __name__ == "__main__":
    main()
