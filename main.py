"""
main.py — Entry point for Convergence (PPP).

Usage:
  python main.py "Your goal or task here"
  python main.py --config path/to/config.yaml "Your goal or task here"
  python main.py --interactive

Authentication:
  Uses GitHub Copilot via `gh auth token` automatically.
  Requires `gh` CLI to be installed and authenticated (`gh auth login`).
  Optionally set GITHUB_COPILOT_TOKEN or GITHUB_TOKEN env var to skip the CLI call.
"""

import argparse
import logging
import os
import sys

# Force UTF-8 output on Windows — models return Unicode that cp1252 can't handle
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def check_env() -> list[str]:
    """Return list of issues with the environment."""
    import subprocess

    missing = []
    has_token = os.environ.get("GITHUB_COPILOT_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not has_token:
        try:
            result = subprocess.run(
                ["gh", "auth", "token"], capture_output=True, text=True
            )
            if result.returncode != 0 or not result.stdout.strip():
                missing.append(
                    "GitHub auth (run `gh auth login` or set GITHUB_COPILOT_TOKEN)"
                )
        except FileNotFoundError:
            missing.append(
                "gh CLI not found (install GitHub CLI or set GITHUB_COPILOT_TOKEN)"
            )
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convergence (PPP) — Multi-agent debate system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "Design a rate limiting strategy for a public API"
  python main.py --config custom.yaml "Review this architecture decision"
  python main.py --interactive
        """,
    )
    parser.add_argument(
        "goal",
        nargs="?",
        help="The task or goal for the agents to debate",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enter goal interactively via prompt",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log verbosity (default: INFO)",
    )

    args = parser.parse_args()
    setup_logging(args.log_level)

    # Check environment
    missing = check_env()
    if missing:
        print(
            f"ERROR: Missing required environment variables: {', '.join(missing)}",
            file=sys.stderr,
        )
        print("Set them before running Convergence:", file=sys.stderr)
        for var in missing:
            print(f"  export {var}=your-key-here", file=sys.stderr)
        sys.exit(1)

    # Resolve goal
    goal = args.goal
    if args.interactive or not goal:
        print("Convergence")
        print("Enter the task or goal for the agents to debate.")
        print("(Ctrl+C to cancel)\n")
        try:
            goal = input("Goal: ").strip()
        except KeyboardInterrupt:
            print("\nCancelled.")
            sys.exit(0)

    if not goal:
        parser.error(
            "A goal is required. Provide it as an argument or use --interactive."
        )

    # Check config exists
    if not os.path.exists(args.config):
        print(f"ERROR: Config file not found: {args.config}", file=sys.stderr)
        print(
            "Copy config.yaml to the current directory or pass --config path/to/config.yaml",
            file=sys.stderr,
        )
        sys.exit(1)

    # Run
    from ppp.orchestrator import Orchestrator

    orchestrator = Orchestrator(config_path=args.config)
    final_output = orchestrator.run(goal=goal)

    # Write final output to stdout for piping/capture
    sys.stdout.write("\n")
    sys.stdout.write(final_output)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
