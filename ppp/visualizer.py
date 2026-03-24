"""
visualizer.py — Real-time Visualization Window for Convergence.

Renders the debate trajectory to the terminal as it unfolds.
Shows: which agent is active, their response, and the Judge's decision after each turn.
Designed to be readable at a glance — the user can watch the debate happen.
"""

import textwrap
from typing import Optional

# Terminal width for layout
WIDTH = 80
DIVIDER = "-" * WIDTH
HEAVY_DIVIDER = "=" * WIDTH


class Visualizer:
    def __init__(self, width: int = WIDTH):
        self.width = width
        self._agent_labels = {
            "agent_a": "PROPOSER (Agent A)",
            "agent_b": "CRITIC   (Agent B)",
        }

    def start(self, run_id: str, goal: str) -> None:
        self._print(HEAVY_DIVIDER)
        self._print(self._center("CONVERGENCE"))
        self._print(self._center(f"Run: {run_id}"))
        self._print(HEAVY_DIVIDER)
        self._print("")
        self._print("GOAL:")
        for line in textwrap.wrap(goal, width=self.width - 2):
            self._print(f"  {line}")
        self._print("")
        self._print(HEAVY_DIVIDER)
        self._print("")

    def on_agent_wake(self, agent_key: str, turn_number: int) -> None:
        label = self._agent_labels.get(agent_key, agent_key.upper())
        self._print(DIVIDER)
        self._print(f"  Turn {turn_number}  |  {label}")
        self._print(DIVIDER)

    def on_agent_response(
        self, agent_key: str, turn_number: int, response: str
    ) -> None:
        # Print first 400 chars of response — enough to see what's happening
        preview = response[:400]
        if len(response) > 400:
            preview += f"\n  ... [{len(response) - 400} more chars]"
        for line in preview.split("\n"):
            wrapped = textwrap.wrap(line, width=self.width - 4) or [""]
            for wl in wrapped:
                self._print(f"  {wl}")
        self._print("")

    def on_judge_decision(self, turn_number: int, decision: dict) -> None:
        status = decision["status"]
        confidence = decision.get("confidence", 0.0)
        goal_cov = decision.get("goal_coverage", 0.0)
        conv_delta = decision.get("convergence_delta", 0.0)
        dim_returns = decision.get("diminishing_returns", True)
        steering = decision.get("steering", "")

        status_display = f"[JUDGE]  {status}"
        if status == "DONE":
            status_display += f"  (confidence: {confidence:.0%})"

        self._print(f"  {status_display}")
        self._print(
            f"  goal={goal_cov:.0%}  convergence={conv_delta:.0%}  "
            f"new_info={'yes' if dim_returns else 'no'}"
        )
        if steering and status == "CONTINUE":
            self._print(f"  -> {steering}")
        self._print("")

    def on_complete(self, final_output: str, log_path: str) -> None:
        self._print(HEAVY_DIVIDER)
        self._print(self._center("FINAL OUTPUT"))
        self._print(HEAVY_DIVIDER)
        self._print("")
        for line in final_output.split("\n"):
            wrapped = textwrap.wrap(line, width=self.width - 2) or [""]
            for wl in wrapped:
                self._print(f"  {wl}")
        self._print("")
        self._print(HEAVY_DIVIDER)
        self._print(f"  Full debate log: {log_path}")
        self._print(HEAVY_DIVIDER)

    def _print(self, text: str) -> None:
        # Encode to UTF-8 and back to handle any Unicode the terminal can't render
        safe = text.encode("utf-8", errors="replace").decode("utf-8")
        print(safe, flush=True)

    def _center(self, text: str) -> str:
        return text.center(self.width)
