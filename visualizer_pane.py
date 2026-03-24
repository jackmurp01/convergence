"""Live debate visualizer for Convergence (frame-based, low-flicker)."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
import json
import msvcrt
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from display_text import to_plain_text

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
RUNS_DIR = PPP_DIR / "runs"
STATUS_DIR = PPP_DIR / "status"
STATUS_DIR.mkdir(exist_ok=True)
GLOBAL_STATUS_FILE = STATUS_DIR / "global.json"

DEFAULT_WIDTH = 72
POLL_INTERVAL = 0.2
LAST_FRAME = ""

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
FINAL_COLOR = "\033[38;5;109m"
ROLE_COLORS = {
    "proposer": "\033[38;5;214m",  # vivid amber (Proposer)
    "critic": "\033[38;5;203m",  # vivid coral-red (Critic)
    "judge": "\033[38;5;142m",
}
SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


def clear() -> None:
    if ANSI_ENABLED:
        print("\x1b[2J\x1b[H", end="", flush=True)
    else:
        os.system("cls" if os.name == "nt" else "clear")


def draw_frame(frame: str) -> None:
    global LAST_FRAME
    if frame == LAST_FRAME:
        return
    if ANSI_ENABLED:
        print("\x1b[H" + frame + "\x1b[J", end="", flush=True)
    else:
        os.system("cls" if os.name == "nt" else "clear")
        print(frame, end="", flush=True)
    LAST_FRAME = frame


def terminal_width() -> int:
    try:
        return max(48, os.get_terminal_size().columns)
    except OSError:
        return DEFAULT_WIDTH


def line(char: str = "-") -> str:
    return char * terminal_width()


def center(text: str) -> str:
    return text.center(terminal_width())


def wrap(text: str, indent: int = 2) -> list[str]:
    import textwrap

    out: list[str] = []
    for paragraph in text.split("\n"):
        wrapped = textwrap.wrap(
            paragraph, width=max(16, terminal_width() - indent)
        ) or [""]
        out.extend([(" " * indent) + w for w in wrapped])
    return out


def find_latest_log() -> Path | None:
    if not RUNS_DIR.exists():
        return None
    dirs = sorted(RUNS_DIR.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True)
    for d in dirs:
        p = d / "message_log.json"
        if p.exists():
            return p
    return None


def read_status(pane_key: str) -> dict | None:
    p = STATUS_DIR / f"{pane_key}.json"
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def read_global_status() -> dict | None:
    if not GLOBAL_STATUS_FILE.exists():
        return None
    try:
        with open(GLOBAL_STATUS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def seconds_since(ts: str | None) -> float:
    if not ts:
        return 0.0
    try:
        dt = datetime.fromisoformat(ts)
        return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
    except Exception:
        return 0.0


def metric_bar(value: float, width: int = 20) -> str:
    clamped = max(0.0, min(1.0, value))
    filled = int(round(clamped * width))
    return "█" * filled + "░" * (width - filled)


def sparkline(values: list[float]) -> str:
    blocks = "▁▂▃▄▅▆▇█"
    if not values:
        return ""
    chars = []
    for v in values[-24:]:
        idx = min(
            len(blocks) - 1, int(round(max(0.0, min(1.0, v)) * (len(blocks) - 1)))
        )
        chars.append(blocks[idx])
    return "".join(chars)


def parse_judge_series(
    log: dict,
) -> tuple[list[float], list[float], list[float], str, str]:
    conf: list[float] = []
    goal: list[float] = []
    conv: list[float] = []
    status = "CONTINUE"
    reason = "none"
    for t in log.get("turns", []):
        if t.get("agent") != "judge":
            continue
        text = str(t.get("content", ""))
        for part in [p.strip() for p in text.split("|")]:
            if part.startswith("status="):
                status = part.split("=", 1)[1].strip()
            elif part.startswith("reason="):
                reason = part.split("=", 1)[1].strip()
            elif part.startswith("confidence="):
                try:
                    conf.append(float(part.split("=", 1)[1]))
                except ValueError:
                    pass
            elif part.startswith("goal_coverage="):
                try:
                    goal.append(float(part.split("=", 1)[1]))
                except ValueError:
                    pass
            elif part.startswith("convergence_delta="):
                try:
                    conv.append(float(part.split("=", 1)[1]))
                except ValueError:
                    pass
    return conf, goal, conv, status, reason


def print_status_footer(frame_idx: int) -> None:
    frame = SPINNER_FRAMES[frame_idx % len(SPINNER_FRAMES)]
    entries = []
    for key, label in (
        ("orchestrator", "ORCH"),
        ("agent_a", "PROP"),
        ("agent_b", "CRIT"),
    ):
        s = read_status(key)
        if not s:
            entries.append(f"{label}: idle")
            continue
        phase = str(s.get("phase", "idle"))
        msg = str(s.get("message", ""))
        elapsed = seconds_since(s.get("started_at"))
        eta = s.get("eta_seconds")
        eta_part = f" ETA~{float(eta):.0f}s" if isinstance(eta, (int, float)) else ""
        prefix = (
            frame
            if phase in {"processing", "agent_turn", "judging", "synthesizing"}
            else "·"
        )
        entries.append(f"{label}: {prefix} {phase} {elapsed:.1f}s{eta_part} — {msg}")
    print()
    print(line("="))
    print(f"{DIM}  {' | '.join(entries)}{RESET}")


def print_current_hint() -> None:
    s = read_global_status()
    if not s:
        return
    active = str(s.get("active_pane", "idle"))
    phase = str(s.get("phase", "idle"))
    msg = str(s.get("message", ""))
    pane = {
        "agent_a": "PROPOSER pane",
        "agent_b": "CRITIC pane",
        "agent_a+agent_b": "PROPOSER + CRITIC panes (parallel)",
        "orchestrator": "ORCHESTRATOR pane",
        "visualizer": "VISUALIZER pane",
    }.get(active, active)
    print(f"{BOLD}  Focus now    : {pane} ({phase}){RESET}")
    if msg:
        print(f"  Why          : {msg}")
    print()


def print_dashboard(log: dict) -> None:
    conf, goal, conv, status, reason = parse_judge_series(log)
    latest_non_judge = next(
        (t for t in reversed(log.get("turns", [])) if t.get("agent") != "judge"), None
    )

    print(line("="))
    print(f"{BOLD}  CONVERGENCE DASHBOARD{RESET}")
    print(line("="))
    print(f"  Run status   : {str(log.get('status', 'running')).upper()}")
    if latest_non_judge:
        print(
            f"  Latest turn  : #{latest_non_judge.get('turn')} ({str(latest_non_judge.get('agent', '')).upper()})"
        )
    print(f"  Judge status : {status}")
    print(f"  Judge reason : {reason}")
    print("  " + line("-"))
    print("  Targets      : conf>=0.90  goal>=0.90  conv>=0.85")
    c = conf[-1] if conf else 0.0
    g = goal[-1] if goal else 0.0
    v = conv[-1] if conv else 0.0
    print(f"  Confidence   {c:>5.2f}  {metric_bar(c)}")
    print(f"  Goal Cover   {g:>5.2f}  {metric_bar(g)}")
    print(f"  Convergence  {v:>5.2f}  {metric_bar(v)}")
    print("  " + line("-"))
    print(f"  Trend conf   {sparkline(conf)}")
    print(f"  Trend goal   {sparkline(goal)}")
    print(f"  Trend conv   {sparkline(conv)}")
    print(line("="))
    print()


def print_convergence_flow() -> None:
    s = read_global_status() or {}
    active = str(s.get("active_pane", "orchestrator"))
    phase = str(s.get("phase", "idle"))
    log_path = find_latest_log()
    execution_mode = "sequential"
    hybrid_stage = ""
    hybrid_done = 0
    hybrid_target = 0
    run_log: dict = {}
    if log_path:
        try:
            with open(log_path, encoding="utf-8") as f:
                run_log = json.load(f)
            execution_mode = str(run_log.get("execution_mode", "sequential")).lower()
        except Exception:
            execution_mode = "sequential"
            run_log = {}

    if execution_mode == "hybrid":
        runtime_mode = str(run_log.get("runtime_mode", "parallel")).lower()
        persisted_stage = str(run_log.get("hybrid_stage", "")).lower()
        orch_status = read_status("orchestrator") or {}
        status_msg = str(orch_status.get("message", "")).lower()
        global_msg = str(s.get("message", "")).lower()
        done_rounds = 0
        for t in run_log.get("turns", []):
            md = t.get("metadata") or {}
            if md.get("execution_mode") == "parallel":
                done_rounds = max(done_rounds, int(md.get("round", 0) or 0))
        hybrid_done = done_rounds
        hybrid_target = int(run_log.get("hybrid_parallel_rounds", 0) or 0)
        if persisted_stage in {"parallel", "sequential"}:
            hybrid_stage = persisted_stage
        elif (
            "sequential refinement" in status_msg
            or "sequential refinement" in global_msg
        ):
            hybrid_stage = "sequential"
        elif active == "agent_a+agent_b" or phase == "parallel_round":
            hybrid_stage = "parallel"
        elif runtime_mode in {"parallel", "sequential"}:
            hybrid_stage = runtime_mode
        elif hybrid_done >= hybrid_target and hybrid_target > 0:
            hybrid_stage = "sequential"
        else:
            hybrid_stage = "parallel"

    def n(label: str, key: str) -> str:
        return ("▶ " if active == key else "• ") + label

    print(line("="))
    print(f"{BOLD}  CONCEPTUAL FLOW{RESET}")
    print(line("="))
    if execution_mode == "parallel":
        print(f"  {n('PROPOSER', 'agent_a')}  ──┐")
        print(
            "                       ├──►  • ROUND MERGE  ──►  "
            + n("JUDGE", "orchestrator")
        )
        print(f"  {n('CRITIC', 'agent_b')}    ──┘")
        print("                                     │")
        print("                                     └── feedback to next round")
    elif execution_mode == "hybrid":
        print(f"  Stage 1 (parallel exploration): {hybrid_done}/{hybrid_target} rounds")
        print(f"  {n('PROPOSER', 'agent_a')}  ──┐")
        print(
            "                       ├──►  • ROUND MERGE  ──►  "
            + n("JUDGE", "orchestrator")
        )
        print(f"  {n('CRITIC', 'agent_b')}    ──┘")
        print("                                     │")
        print("                                     ▼")
        print("  Stage 2 (sequential refinement): PROPOSER ► CRITIC ► JUDGE")
        print(f"  Active hybrid stage: {hybrid_stage or 'parallel'}")
    else:
        print(
            f"  {n('PROPOSER', 'agent_a')}  ──►  {n('CRITIC', 'agent_b')}  ──►  {n('JUDGE', 'orchestrator')}"
        )
        print("        ▲                                        │")
        print("        └────────────── feedback loop ───────────┘")
    print(f"  Current phase: {phase}")
    print(f"  Execution mode: {execution_mode}")
    print()


def render_current(log: dict) -> None:
    latest_non_judge = next(
        (t for t in reversed(log.get("turns", [])) if t.get("agent") != "judge"), None
    )
    latest_judge = next(
        (t for t in reversed(log.get("turns", [])) if t.get("agent") == "judge"), None
    )

    if latest_non_judge:
        agent = str(latest_non_judge.get("agent", ""))
        color = ROLE_COLORS.get(agent, "")
        print(line("-"))
        print(
            f"{color}{BOLD}  CURRENT — Turn {latest_non_judge.get('turn')} — {agent.upper()}{RESET}"
        )
        print(line("-"))
        for ln in wrap(
            to_plain_text(str(latest_non_judge.get("content", ""))), indent=2
        ):
            print(ln)
        print()

    if latest_judge:
        content = to_plain_text(str(latest_judge.get("content", "")))
        print("·" * terminal_width())
        print(
            f"{ROLE_COLORS['judge']}{DIM}  [LATEST JUDGE — Turn {latest_judge.get('turn')}]{RESET}"
        )
        for ln in wrap(content, indent=4):
            print(f"{ROLE_COLORS['judge']}{DIM}{ln}{RESET}")
        print()

    if log.get("status") == "done" and log.get("final_output"):
        print(line("="))
        print(f"{FINAL_COLOR}{BOLD}{center('FINAL OUTPUT')}{RESET}")
        print(line("="))
        for ln in wrap(to_plain_text(str(log.get("final_output", ""))), indent=2):
            print(ln)
        print(line("="))
        print()


def render_history(log: dict) -> None:
    for t in log.get("turns", []):
        agent = str(t.get("agent", ""))
        if agent == "judge":
            print("·" * terminal_width())
            print(f"{ROLE_COLORS['judge']}{DIM}  [JUDGE — Turn {t.get('turn')}]{RESET}")
            for ln in wrap(to_plain_text(str(t.get("content", ""))), indent=4):
                print(f"{ROLE_COLORS['judge']}{DIM}{ln}{RESET}")
            print()
        else:
            color = ROLE_COLORS.get(agent, "")
            print()
            print(line("-"))
            print(f"{color}{BOLD}  Turn {t.get('turn')} — {agent.upper()}{RESET}")
            print(line("-"))
            for ln in wrap(to_plain_text(str(t.get("content", ""))), indent=2):
                print(ln)
            print()

    if log.get("status") == "done" and log.get("final_output"):
        print(line("="))
        print(f"{FINAL_COLOR}{BOLD}{center('FINAL OUTPUT')}{RESET}")
        print(line("="))
        for ln in wrap(to_plain_text(str(log.get("final_output", ""))), indent=2):
            print(ln)
        print(line("="))
        print()


def build_frame(mode: str, log: dict, run_name: str, spinner_idx: int) -> str:
    parts = [
        "\n",
        line("=") + "\n",
        f"{BOLD}{center('CONVERGENCE — VISUALIZER')}{RESET}\n",
        f"{DIM}{center(run_name)}{RESET}\n",
        line("=") + "\n",
        f"{DIM}  Modes: [D]ashboard  [C]urrent  [H]istory{RESET}\n\n",
        f"  {BOLD}GOAL:{RESET} {log.get('goal')}\n\n",
    ]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if mode == "history":
            render_history(log)
        elif mode == "current":
            print_current_hint()
            print_dashboard(log)
            print(line("="))
            print(f"{BOLD}{center('CURRENT VIEW')}{RESET}")
            print(line("="))
            render_current(log)
        else:
            print_current_hint()
            print_dashboard(log)
            print_convergence_flow()
        print_status_footer(spinner_idx)
        if log.get("status") == "done":
            print(f"\n{DIM}  Run complete. Waiting for next run...{RESET}\n")
    parts.append(buf.getvalue())
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convergence visualizer pane")
    parser.add_argument(
        "--mode", choices=["current", "history", "dashboard"], default="dashboard"
    )
    args = parser.parse_args()
    mode = args.mode

    clear()
    current_log_path: Path | None = None
    spinner_idx = 0

    while True:
        if msvcrt.kbhit():
            key = msvcrt.getch().decode(errors="ignore").lower()
            if key == "d":
                mode = "dashboard"
            elif key == "c":
                mode = "current"
            elif key == "h":
                mode = "history"

        log_path = find_latest_log()
        if log_path is None:
            time.sleep(POLL_INTERVAL)
            continue

        if log_path != current_log_path:
            current_log_path = log_path
            global LAST_FRAME
            LAST_FRAME = ""

        try:
            with open(log_path, encoding="utf-8") as f:
                log = json.load(f)
        except Exception:
            time.sleep(POLL_INTERVAL)
            continue

        frame = build_frame(mode, log, str(log_path.parent.name), spinner_idx)
        draw_frame(frame)

        spinner_idx += 1
        time.sleep(POLL_INTERVAL if log.get("status") != "done" else 1.0)


if __name__ == "__main__":
    main()
