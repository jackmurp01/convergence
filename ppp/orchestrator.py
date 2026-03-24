"""
orchestrator.py — The Orchestrator for Convergence.

Owns the turn loop, sleep/wake routing, and run lifecycle.

Turn loop:
  A speaks --> Judge checks --> [DONE: stop] or [CONTINUE: wake B]
  B speaks --> Judge checks --> [DONE: stop] or [CONTINUE: wake A]
  repeat until DONE or max_turns reached
"""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

from ppp.agent_runner import run_agent_turn
from ppp.judge import run_judge
from ppp.state import init_log, mark_done, read_log
from ppp.visualizer import Visualizer

logger = logging.getLogger(__name__)


class Orchestrator:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.agent_a = self.config["agent_a"]
        self.agent_b = self.config["agent_b"]
        self.judge_cfg = self.config["judge"]
        self.orch_cfg = self.config.get("orchestrator", {})

        self.sliding_window = self.orch_cfg.get("sliding_window_turns", 20)
        self.max_turns = self.judge_cfg.get("max_turns", 16)
        self.output_dir = self.orch_cfg.get("output_dir", "runs")

        self.visualizer = Visualizer()

    def run(self, goal: str) -> str:
        """
        Execute a full PPP run for the given user goal.
        Returns the final synthesized output.
        """
        run_id = self._make_run_id()
        log_path = self._make_log_path(run_id)

        logger.info(f"[ORCHESTRATOR] Starting run {run_id}")
        logger.info(f"[ORCHESTRATOR] Goal: {goal}")

        init_log(log_path, goal)
        self.visualizer.start(run_id, goal)

        turn_count = 0
        steering: Optional[str] = None
        last_decision: Optional[dict] = None
        final_output = None

        # Agent sequence: A, B, A, B, ...
        agent_sequence = [
            ("agent_a", self.agent_a),
            ("agent_b", self.agent_b),
        ]
        sequence_idx = 0

        while turn_count < self.max_turns:
            agent_key, agent_cfg = agent_sequence[sequence_idx % 2]
            sequence_idx += 1
            turn_count += 1

            logger.info(f"[ORCHESTRATOR] Turn {turn_count}: waking {agent_key}")
            self.visualizer.on_agent_wake(agent_key, turn_count)

            # Agent speaks
            response = run_agent_turn(
                log_path=log_path,
                agent_key=agent_key,
                agent_config=agent_cfg,
                sliding_window_turns=self.sliding_window,
                steering=steering,
            )

            self.visualizer.on_agent_response(agent_key, turn_count, response)

            # Judge evaluates after every individual turn
            logger.info(f"[ORCHESTRATOR] Turn {turn_count}: calling Judge")
            decision = run_judge(
                log_path=log_path,
                judge_config=self.judge_cfg,
                sliding_window_turns=self.sliding_window,
                turn_count=turn_count,
                max_turns=self.max_turns,
                last_decision=last_decision,
            )
            last_decision = decision

            self.visualizer.on_judge_decision(turn_count, decision)

            if decision["status"] == "DONE":
                logger.info(f"[ORCHESTRATOR] Judge said DONE at turn {turn_count}.")
                final_output = self._synthesize_output(log_path, goal)
                break

            # Extract steering for next turn
            steering = decision.get("steering") or None

        if final_output is None:
            logger.warning(
                "[ORCHESTRATOR] Exited loop without DONE decision. Synthesizing anyway."
            )
            final_output = self._synthesize_output(log_path, goal)

        mark_done(log_path, final_output)
        self.visualizer.on_complete(final_output, log_path)

        logger.info(f"[ORCHESTRATOR] Run {run_id} complete.")
        return final_output

    def _synthesize_output(self, log_path: str, goal: str) -> str:
        """
        Produce a final synthesized output from the full debate log.
        Uses Agent A's model to synthesize — it has the full context.
        """
        from ppp.agent_runner import _call_model

        log = read_log(log_path)
        turns = log["turns"]

        debate_text = "\n\n".join(
            f"[{t['agent'].upper()} - Turn {t['turn']}]\n{t['content']}"
            for t in turns
            if t["agent"] != "judge"
        )

        system_prompt = (
            "You are a synthesis agent. Given a debate between a Proposer and a Critic "
            "working towards a user goal, produce a clean, final, consolidated output "
            "that incorporates the best of both perspectives. Be concrete and complete."
        )

        user_prompt = (
            f"ORIGINAL GOAL: {goal}\n\n"
            f"DEBATE TRANSCRIPT:\n{debate_text}\n\n"
            "Produce the final synthesized output now."
        )

        return _call_model(
            model=self.agent_a["model"],
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
        )

    def _make_run_id(self) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"ppp-{ts}"

    def _make_log_path(self, run_id: str) -> str:
        path = Path(self.output_dir) / run_id / "message_log.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
