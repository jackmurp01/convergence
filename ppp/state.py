"""
state.py — Shared message log read/write contract for Convergence.

The message_log.json is the single source of truth for the full conversation.
Schema:
{
  "goal": "original user goal string",
  "turns": [
    {
      "turn": 1,
      "agent": "proposer" | "critic" | "judge",
      "role": "agent_a" | "agent_b" | "judge",
      "content": "...",
      "timestamp": "ISO8601"
    }
  ],
  "status": "running" | "done",
  "final_output": null | "synthesized result string"
}
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


LOG_SCHEMA_VERSION = 1


def init_log(log_path: str, goal: str) -> dict:
    """Initialize a fresh message log for a new PPP run."""
    log = {
        "schema_version": LOG_SCHEMA_VERSION,
        "goal": goal,
        "turns": [],
        "status": "running",
        "final_output": None,
        "created_at": _now(),
        "updated_at": _now(),
    }
    _write(log_path, log)
    return log


def read_log(log_path: str) -> dict:
    """Read and return the full message log."""
    with open(log_path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_turn(
    log_path: str,
    agent: str,
    role: str,
    content: str,
) -> dict:
    """Append a new turn to the message log. Returns updated log."""
    log = read_log(log_path)
    turn_number = len(log["turns"]) + 1
    log["turns"].append(
        {
            "turn": turn_number,
            "agent": agent,
            "role": role,
            "content": content,
            "timestamp": _now(),
        }
    )
    log["updated_at"] = _now()
    _write(log_path, log)
    return log


def mark_done(log_path: str, final_output: str) -> dict:
    """Mark the run as done and write the final synthesized output."""
    log = read_log(log_path)
    log["status"] = "done"
    log["final_output"] = final_output
    log["updated_at"] = _now()
    _write(log_path, log)
    return log


def get_context_window(log: dict, max_turns: int) -> list:
    """
    Return a sliding window of the most recent turns.
    Always returns all turns if total count <= max_turns.
    Goal is always preserved separately — not in this list.
    """
    turns = log["turns"]
    if len(turns) <= max_turns:
        return turns
    return turns[-max_turns:]


def format_history_for_prompt(log: dict, max_turns: int) -> str:
    """
    Format the conversation history as a prompt-ready string.
    Includes the original goal at the top, then sliding window of turns.
    """
    window = get_context_window(log, max_turns)
    lines = [
        f"ORIGINAL GOAL: {log['goal']}",
        "",
        "--- CONVERSATION HISTORY ---",
    ]
    for turn in window:
        label = turn["agent"].upper()
        lines.append(f"\n[Turn {turn['turn']} - {label}]")
        lines.append(turn["content"])
    lines.append("\n--- END HISTORY ---")
    return "\n".join(lines)


def reset_log(log_path: str) -> None:
    """Delete the log file to start fresh."""
    if os.path.exists(log_path):
        os.remove(log_path)


def _write(log_path: str, log: dict) -> None:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
