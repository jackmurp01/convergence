"""
judge.py — The Judge for Convergence.

Runs after every individual agent turn. Evaluates three criteria and
emits a structured JSON decision: DONE or CONTINUE.

The Judge is intentionally narrow — it does not participate in the debate.
It only observes the conversation and makes a single binary decision per turn.
A cheap, fast model is appropriate here.
"""

import json
import logging
from typing import Optional

from ppp.state import read_log, format_history_for_prompt, append_turn
from ppp.agent_runner import _make_copilot_client

logger = logging.getLogger(__name__)

JUDGE_RESPONSE_SCHEMA = {
    "status": "DONE | CONTINUE",
    "confidence": "float 0.0-1.0",
    "goal_coverage": "float 0.0-1.0",
    "convergence_delta": "float 0.0-1.0",
    "diminishing_returns": "bool — true if new info added, false if rephrasing",
    "steering": "string — next agent instruction if CONTINUE, empty string if DONE",
}


def run_judge(
    log_path: str,
    judge_config: dict,
    sliding_window_turns: int,
    turn_count: int,
    max_turns: int,
    last_decision: Optional[dict] = None,
) -> dict:
    """
    Run the Judge after an agent turn.

    Returns a dict with keys: status, confidence, goal_coverage,
    convergence_delta, diminishing_returns, steering.

    Args:
        last_decision: The previous Judge decision. If parsing fails this turn,
                       confidence/coverage values are carried forward instead of
                       resetting to zero.

    Hard-terminates if turn_count >= max_turns regardless of Judge decision.
    """
    # Hard cap — always terminate at max_turns
    if turn_count >= max_turns:
        logger.warning(f"[JUDGE] Hard cap reached at {turn_count} turns. Forcing DONE.")
        return _force_done("Max turns reached.")

    log = read_log(log_path)
    history = format_history_for_prompt(log, sliding_window_turns)
    threshold = judge_config.get("termination_confidence_threshold", 0.85)

    prompt = _build_judge_prompt(history, threshold)

    logger.info(
        f"[JUDGE] Evaluating turn {turn_count} with model: {judge_config['model']}"
    )

    raw = _call_model(
        model=judge_config["model"],
        system_prompt=judge_config["system_prompt"],
        user_prompt=prompt,
        temperature=0.1,
    )

    decision = _parse_decision(raw, threshold, last_decision)

    # Log the Judge's decision as a turn (for visualization)
    summary = (
        f"status={decision['status']} | "
        f"confidence={decision['confidence']:.2f} | "
        f"goal_coverage={decision['goal_coverage']:.2f} | "
        f"convergence_delta={decision['convergence_delta']:.2f} | "
        f"diminishing_returns={decision['diminishing_returns']}"
    )
    if decision["steering"]:
        summary += f"\nsteering: {decision['steering']}"

    append_turn(
        log_path=log_path,
        agent="judge",
        role="judge",
        content=summary,
    )

    logger.info(
        f"[JUDGE] Decision: {decision['status']} (confidence={decision['confidence']:.2f})"
    )
    return decision


def _build_judge_prompt(history: str, threshold: float) -> str:
    return f"""Review the following conversation and evaluate its current state.

{history}

Termination threshold: {threshold}

Respond ONLY with a single valid JSON object. No prose, no markdown, no code fences.
Every value must be valid JSON — strings must be quoted, numbers must be bare floats.

Example of a correctly formatted response:
{{
  "status": "CONTINUE",
  "confidence": 0.65,
  "goal_coverage": 0.80,
  "convergence_delta": 0.60,
  "diminishing_returns": true,
  "steering": "Agent A should now address the edge case raised by Agent B regarding distributed locks."
}}

Rules:
- status: exactly the string "DONE" or "CONTINUE" (no other values)
- confidence: float 0.0-1.0 — your overall confidence that stopping NOW is correct
- goal_coverage: float 0.0-1.0 — how completely the user's original goal has been addressed
- convergence_delta: float 0.0-1.0 — how much A and B have converged (0=still diverging, 1=fully agreed)
- diminishing_returns: true if the latest turn added substantively new information, false if rephrasing
- steering: a concise actionable instruction string for the next agent's turn (required if CONTINUE, empty string if DONE)
- Set status=DONE only if confidence >= {threshold} AND goal_coverage >= 0.8 AND convergence_delta >= 0.7
- Set status=CONTINUE if diminishing_returns is true — new information must keep flowing
- The steering value MUST be a properly quoted JSON string on one line
"""


def _parse_decision(
    raw: str, threshold: float, last_decision: Optional[dict] = None
) -> dict:
    """
    Parse Judge response. On any parse error, falls back to CONTINUE while
    carrying forward confidence/coverage values from last_decision instead of
    resetting to zero.
    """
    try:
        # Strip markdown code fences if present
        clean = raw.strip()
        if clean.startswith("```"):
            lines = clean.split("\n")
            clean = "\n".join(
                line for line in lines if not line.startswith("```")
            ).strip()

        decision = json.loads(clean)

        # Validate required keys
        required = {
            "status",
            "confidence",
            "goal_coverage",
            "convergence_delta",
            "diminishing_returns",
            "steering",
        }
        if not required.issubset(decision.keys()):
            raise ValueError(f"Missing keys: {required - decision.keys()}")

        # Enforce termination logic — don't trust model to follow rules perfectly
        if decision["status"] == "DONE":
            if (
                decision["confidence"] < threshold
                or decision["goal_coverage"] < 0.8
                or decision["convergence_delta"] < 0.7
            ):
                logger.warning(
                    "[JUDGE] Model said DONE but criteria not met. Overriding to CONTINUE."
                )
                decision["status"] = "CONTINUE"
                if not decision["steering"]:
                    decision["steering"] = (
                        "Continue refining — termination criteria not yet met."
                    )

        return decision

    except Exception as e:
        logger.error(
            f"[JUDGE] Failed to parse decision: {e}. Raw: {raw[:200]}. Carrying forward last state."
        )
        # Carry forward last known values so confidence doesn't reset to zero
        prev_confidence = last_decision.get("confidence", 0.0) if last_decision else 0.0
        prev_goal = last_decision.get("goal_coverage", 0.0) if last_decision else 0.0
        prev_convergence = (
            last_decision.get("convergence_delta", 0.0) if last_decision else 0.0
        )
        return {
            "status": "CONTINUE",
            "confidence": prev_confidence,
            "goal_coverage": prev_goal,
            "convergence_delta": prev_convergence,
            "diminishing_returns": True,
            "steering": "Continue the debate.",
        }


def _force_done(reason: str) -> dict:
    return {
        "status": "DONE",
        "confidence": 1.0,
        "goal_coverage": 1.0,
        "convergence_delta": 1.0,
        "diminishing_returns": False,
        "steering": "",
        "reason": reason,
    }


def _call_model(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
) -> str:
    """All models go through the GitHub Copilot API."""
    client = _make_copilot_client()
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = response.choices[0].message.content
    if content is None:
        raise RuntimeError(f"Judge model {model} returned empty content.")
    return content.strip()
