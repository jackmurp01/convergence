"""
launcher.py — Launches Convergence in a Windows Terminal 4-pane layout.

Layout:
  +---------------------------+---------------------------+
  |  Pane 0: Orchestrator     |  Pane 3: Visualizer       |
  |  (drives the loop)        |  (live debate display)    |
  +---------------------------+---------------------------+
  |  Pane 1: Proposer         |  Pane 2: Critic           |
  |  (gpt-5.3-codex)          |  (claude-opus-4.6)        |
  +---------------------------+---------------------------+

Usage:
  python launcher.py "Your goal here"
  python launcher.py            # prompt appears in Orchestrator pane
  python launcher.py --interactive
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


PPP_DIR = Path(__file__).parent.resolve()


def write_bat(name: str, python: str, script: str, args: str = "") -> Path:
    """
    Write a .bat launcher file for one pane.
    Using .bat files avoids all cmd /k inline quoting issues — the bat file
    handles its own quoting internally via %~dp0 (self-referencing directory).
    """
    bat_path = PPP_DIR / f"_cvg_{name}.bat"
    arg_str = f" {args}" if args else ""
    content = (
        f"@echo off\n"
        f'cd /d "{PPP_DIR}"\n'
        f'"{python}" "{script}"{arg_str}\n'
        f"echo.\n"
        f"echo [Convergence] Process exited. Press any key to close.\n"
        f"pause > nul\n"
    )
    bat_path.write_text(content, encoding="utf-8")
    return bat_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch Convergence in a 4-pane Windows Terminal"
    )
    parser.add_argument("goal", nargs="?", help="Task or goal for the agents to debate")
    parser.add_argument(
        "--interactive", action="store_true", help="Enter goal interactively"
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--execution-mode",
        choices=["sequential", "parallel", "hybrid"],
        default=None,
        help="Execution mode override for orchestrator (default from config)",
    )
    parser.add_argument(
        "--visualizer-mode",
        choices=["current", "history", "dashboard"],
        default="dashboard",
        help="Visualizer mode: dashboard (state + metrics), current (latest-focused), or history (full transcript)",
    )
    args = parser.parse_args()

    goal = args.goal
    if args.interactive:
        print("Convergence")
        print("Enter the task or goal for the agents to debate.\n")
        try:
            goal = input("Goal: ").strip()
        except KeyboardInterrupt:
            print("\nCancelled.")
            sys.exit(0)

    prompt_in_orchestrator = not bool(goal)
    goal_file = PPP_DIR / "run_goal.txt"
    if goal:
        goal_file.write_text(goal, encoding="utf-8")
    elif goal_file.exists():
        # Prevent stale goal reuse when user wants in-pane prompting.
        goal_file.unlink()

    # Clean up leftover signals
    signals_dir = PPP_DIR / "signals"
    signals_dir.mkdir(exist_ok=True)
    for f in signals_dir.glob("*.wake"):
        f.unlink()
    for f in signals_dir.glob("*.done"):
        f.unlink()

    python = sys.executable
    config = str(PPP_DIR / args.config)

    # Generate .bat files — one per pane, no inline quoting nightmares
    orch_args = f'--config "{config}"'
    if prompt_in_orchestrator:
        orch_args += " --prompt-goal"
    if args.execution_mode:
        orch_args += f" --execution-mode {args.execution_mode}"
    bat_orch = write_bat(
        "orchestrator",
        python,
        str(PPP_DIR / "orchestrator_main.py"),
        orch_args,
    )
    bat_prop = write_bat("proposer", python, str(PPP_DIR / "agent_pane.py"), "agent_a")
    bat_crit = write_bat("critic", python, str(PPP_DIR / "agent_pane.py"), "agent_b")
    bat_viz = write_bat(
        "visualizer",
        python,
        str(PPP_DIR / "visualizer_pane.py"),
        f"--mode {args.visualizer_mode}",
    )

    # Windows Terminal command — each pane runs its bat file via cmd /k
    # cmd /k <bat_path> has no quoting ambiguity since the path has no spaces
    # that aren't already handled inside the bat file itself.
    wt_cmd = [
        "wt",
        "--title",
        "Convergence",
        # First pane (Orchestrator)
        "--profile",
        "CVG-Orchestrator",
        "cmd",
        "/k",
        str(bat_orch),
        ";",
        # Pane 1: Visualizer (right column)
        "move-focus",
        "first",
        ";",
        "split-pane",
        "--vertical",
        "--size",
        "0.5",
        "--title",
        "Visualizer",
        "--profile",
        "CVG-Visualizer",
        "cmd",
        "/k",
        str(bat_viz),
        ";",
        # Pane 2: Proposer (bottom-left)
        "move-focus",
        "first",
        ";",
        "move-focus",
        "left",
        ";",
        "split-pane",
        "--horizontal",
        "--size",
        "0.5",
        "--title",
        "Proposer (gpt-5.3-codex)",
        "--profile",
        "CVG-Proposer",
        "cmd",
        "/k",
        str(bat_prop),
        ";",
        # Pane 3: Critic (bottom-right)
        "move-focus",
        "first",
        ";",
        "move-focus",
        "right",
        ";",
        "split-pane",
        "--horizontal",
        "--size",
        "0.5",
        "--title",
        "Critic (claude-opus-4.6)",
        "--profile",
        "CVG-Critic",
        "cmd",
        "/k",
        str(bat_crit),
    ]

    if goal:
        print(f"Launching Convergence with goal: {goal}")
    else:
        print(
            "Launching Convergence (you will enter the goal in the Orchestrator pane)"
        )
    print("Opening Windows Terminal...")

    subprocess.Popen(wt_cmd, cwd=str(PPP_DIR))

    print("Done. Watch the Windows Terminal window.")


if __name__ == "__main__":
    main()
