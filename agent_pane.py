"""
agent_pane.py — Live display pane for Convergence.

Watches a streaming display file written by the orchestrator and renders
each token as it arrives. No API calls, no subprocess coordination —
the orchestrator drives everything. This pane is pure display.

The orchestrator writes to:
  display/agent_a.txt  (Proposer's running output)
  display/agent_b.txt  (Critic's running output)

This script tails that file and renders it live.

Usage:
  python agent_pane.py agent_a
  python agent_pane.py agent_b
"""

import os
import sys
import time
import json
import yaml
from pathlib import Path
from datetime import datetime, timezone

from display_text import to_plain_text

if sys.platform == "win32":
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

POLL_INTERVAL = 0.1

RESET = "\033[0m"
DIM = "\033[2m"
FAINT = "\033[2m"
BRIGHT = "\033[1m"
ROLE_TEXT_COLORS = {
    "agent_a": "\033[38;5;214m",  # vivid amber (Proposer)
    "agent_b": "\033[38;5;203m",  # vivid coral-red (Critic)
}
SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


ROLE_HEADER = {
    "agent_a": ("PROPOSER", "#"),
    "agent_b": ("CRITIC", "~"),
}


def load_config() -> dict:
    with open(PPP_DIR / "config.yaml", encoding="utf-8") as f:
        import yaml

        return yaml.safe_load(f)


def clear() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def read_status(agent_key: str) -> dict | None:
    status_file = STATUS_DIR / f"{agent_key}.json"
    if not status_file.exists():
        return None
    try:
        with open(status_file, encoding="utf-8") as f:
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


def seconds_since(timestamp_iso: str | None) -> float:
    if not timestamp_iso:
        return 0.0
    try:
        dt = datetime.fromisoformat(timestamp_iso)
        return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
    except Exception:
        return 0.0


def format_status_line(status: dict | None, frame: str) -> str:
    if not status:
        return ""
    phase = status.get("phase", "idle")
    message = str(status.get("message", "Waiting for orchestrator..."))
    elapsed = seconds_since(status.get("started_at"))
    eta = status.get("eta_seconds")
    eta_part = f" | ETA ~{float(eta):.0f}s" if isinstance(eta, (float, int)) else ""

    if phase == "processing":
        ratio = min(
            1.0,
            elapsed / max(1.0, float(eta) if isinstance(eta, (float, int)) else 12.0),
        )
        bar_width = 18
        filled = int(round(ratio * bar_width))
        bar = "█" * filled + "░" * (bar_width - filled)
        return f"{frame} {message} | {elapsed:.1f}s{eta_part} | {bar}"
    if phase in {"completed", "done"}:
        return f"✓ {message}"
    if phase == "idle":
        return f"… {message}"
    return f"{frame} {message}"


def style_for_activity(agent_key: str) -> tuple[str, str]:
    global_status = read_global_status()
    active = str(global_status.get("active_pane", "")) if global_status else ""
    base = ROLE_TEXT_COLORS.get(agent_key, "")
    if active == agent_key or active == "agent_a+agent_b":
        return f"{BRIGHT}{base}", "TURN OWNER"
    return f"{FAINT}{base}", "observer"


def print_header(agent_key: str, model: str, role: str) -> None:
    width = 70
    label, _ = ROLE_HEADER.get(agent_key, (role.upper(), "-"))
    color, activity = style_for_activity(agent_key)
    print(f"{color}{'=' * width}{RESET}")
    print(f"{color}  CONVERGENCE — {label} ({agent_key}) [{activity}]{RESET}")
    print(f"{color}  Model: github-copilot/{model}{RESET}")
    print(f"{color}{'=' * width}{RESET}")
    print()
    sys.stdout.flush()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python agent_pane.py <agent_key>")
        sys.exit(1)

    agent_key = sys.argv[1]
    config = load_config()
    agent_cfg = config.get(agent_key, {})
    model = agent_cfg.get("model", "unknown")
    role = agent_cfg.get("role", agent_key)

    display_file = DISPLAY_DIR / f"{agent_key}.txt"
    # Clear display file on startup
    display_file.write_text("", encoding="utf-8")

    print_header(agent_key, model, role)
    color, _ = style_for_activity(agent_key)
    print(f"{color}  Waiting for orchestrator to start...{RESET}\n")
    sys.stdout.flush()

    last_size = 0
    spinner_idx = 0
    status_line_visible = False

    while True:
        try:
            status = read_status(agent_key)
            frame = SPINNER_FRAMES[spinner_idx % len(SPINNER_FRAMES)]
            spinner_idx += 1

            if not display_file.exists():
                status_line = format_status_line(status, frame)
                if status_line:
                    color, _ = style_for_activity(agent_key)
                    print(f"\r{color}{DIM}{status_line}{RESET}", end="", flush=True)
                    status_line_visible = True
                time.sleep(POLL_INTERVAL)
                continue

            current_size = display_file.stat().st_size
            if current_size > last_size:
                # Read only the new bytes
                with open(display_file, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(last_size)
                    new_content = f.read()

                if new_content:
                    if status_line_visible:
                        print("\r" + " " * 140 + "\r", end="", flush=True)
                    color, _ = style_for_activity(agent_key)
                    print(
                        f"{color}{to_plain_text(new_content)}{RESET}",
                        end="",
                        flush=True,
                    )
                    last_size = current_size

            status_line = format_status_line(status, frame)
            if status_line:
                color, activity = style_for_activity(agent_key)
                print(f"\r{color}{DIM}{status_line}{RESET}", end="", flush=True)
                status_line_visible = True

        except Exception:
            time.sleep(POLL_INTERVAL)

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
