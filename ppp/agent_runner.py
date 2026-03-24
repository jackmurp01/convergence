"""
agent_runner.py — Runs a single agent turn for Convergence.

Each agent turn:
1. Reads the full message log (sliding window)
2. Builds a prompt from conversation history + goal + optional steering
3. Calls the LLM via the GitHub Copilot API
4. Appends the response to the message log
5. Returns the response content

The "sleep" in the sleep/wake model is implicit — the agent function
only runs when called by the Orchestrator. Between calls it simply
does not exist. No polling, no background threads.

Provider: GitHub Copilot
  - Base URL: https://api.githubcopilot.com
  - Auth: Bearer token read from OpenCode's auth.json
  - Endpoint routing:
      /chat/completions — standard models (gpt-4*, claude-*, gpt-4o*, etc.)
      /responses        — newer codex/reasoning models (gpt-5.3-codex, gpt-5.4, etc.)
  - SSL verification disabled for corporate network compatibility
"""

import os
import json
import logging
import subprocess
import httpx
from typing import Optional

from openai import OpenAI

from ppp.state import read_log, append_turn, format_history_for_prompt

# Suppress SSL warnings from urllib3 — expected on corporate network
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logger = logging.getLogger(__name__)

COPILOT_BASE_URL = "https://api.githubcopilot.com"
COPILOT_INTEGRATION_ID = "vscode-chat"

# Models that require the /responses endpoint instead of /chat/completions.
# These models are not accessible on the chat completions endpoint.
RESPONSES_API_MODELS = {
    "gpt-5.2-codex",
    "gpt-5.3-codex",
    "gpt-5.4",
}


def _get_copilot_token() -> str:
    """
    Retrieve the GitHub Copilot bearer token.

    Priority order:
    1. GITHUB_COPILOT_TOKEN env var
    2. GITHUB_TOKEN env var
    3. OpenCode's auth.json (~/.local/share/opencode/auth.json)
    4. `gh auth token` CLI fallback
    """
    token = os.environ.get("GITHUB_COPILOT_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token

    # Try OpenCode's stored token — same token OpenCode uses for Copilot
    opencode_auth = os.path.expanduser("~/.local/share/opencode/auth.json")
    if os.path.exists(opencode_auth):
        try:
            import json as _json

            with open(opencode_auth) as f:
                auth = _json.load(f)
            token = auth.get("github-copilot", {}).get("access")
            if token:
                return token
        except Exception:
            pass

    # Fallback to gh CLI
    try:
        result = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "Could not retrieve GitHub Copilot token. "
            "Run OpenCode at least once to authenticate, or set GITHUB_COPILOT_TOKEN."
        ) from e


def _make_copilot_client() -> OpenAI:
    """Build an OpenAI client pointed at the Copilot API with SSL verification off."""
    token = _get_copilot_token()
    http_client = httpx.Client(verify=False)
    return OpenAI(
        api_key=token,
        base_url=COPILOT_BASE_URL,
        default_headers={"Copilot-Integration-Id": COPILOT_INTEGRATION_ID},
        http_client=http_client,
    )


def run_agent_turn(
    log_path: str,
    agent_key: str,
    agent_config: dict,
    sliding_window_turns: int,
    steering: Optional[str] = None,
) -> str:
    """
    Execute one turn for an agent. Returns the agent's response content.

    Args:
        log_path: Path to the message_log.json
        agent_key: "agent_a" or "agent_b"
        agent_config: Dict from config.yaml for this agent (model, role, temperature, system_prompt)
        sliding_window_turns: Max turns to include in context window
        steering: Optional steering instruction from Judge injected into this turn's prompt
    """
    log = read_log(log_path)
    history = format_history_for_prompt(log, sliding_window_turns)

    role_label = agent_config["role"].upper()
    user_prompt = _build_user_prompt(history, role_label, steering)

    logger.info(f"[{agent_key.upper()}] Calling model: {agent_config['model']}")

    response = _call_model(
        model=agent_config["model"],
        system_prompt=agent_config["system_prompt"],
        user_prompt=user_prompt,
        temperature=agent_config.get("temperature", 0.7),
    )

    append_turn(
        log_path=log_path,
        agent=agent_config["role"],
        role=agent_key,
        content=response,
    )

    logger.info(f"[{agent_key.upper()}] Turn complete. {len(response)} chars.")
    return response


def _build_user_prompt(history: str, role_label: str, steering: Optional[str]) -> str:
    parts = [history, ""]
    if steering:
        parts.append(f"JUDGE STEERING FOR THIS TURN: {steering}")
        parts.append("")
    parts.append(
        f"You are the {role_label}. Respond now based on the conversation history above."
    )
    return "\n".join(parts)


def _call_model(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
) -> str:
    """
    Route to the correct Copilot endpoint based on model.
    - /responses      — gpt-5.3-codex, gpt-5.4, gpt-5.2-codex
    - /chat/completions — everything else (claude-*, gpt-4*, gpt-4o*, etc.)
    """
    if model in RESPONSES_API_MODELS:
        return _call_responses_api(model, system_prompt, user_prompt)
    return _call_chat_completions(model, system_prompt, user_prompt, temperature)


def _call_chat_completions(
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
) -> str:
    """Standard OpenAI-compatible chat completions endpoint."""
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
        raise RuntimeError(f"Model {model} returned empty content.")
    return content.strip()


def _call_responses_api(
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """
    Responses API endpoint for newer codex/reasoning models.
    Request shape: POST /responses with 'input' instead of 'messages'.
    Response shape: output[0].content[0].text
    """
    token = _get_copilot_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "Copilot-Integration-Id": COPILOT_INTEGRATION_ID,
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "instructions": system_prompt,
        "input": user_prompt,
    }
    with httpx.Client(verify=False) as client:
        resp = client.post(
            f"{COPILOT_BASE_URL}/responses",
            headers=headers,
            json=payload,
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()

    try:
        text = data["output"][0]["content"][0]["text"]
    except (KeyError, IndexError) as e:
        raise RuntimeError(
            f"Unexpected /responses shape from {model}: {str(data)[:200]}"
        ) from e

    return text.strip()
