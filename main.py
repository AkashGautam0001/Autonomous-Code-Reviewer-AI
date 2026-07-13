"""
main.py
━━━━━━━
DevMind AI — Autonomous Code Review & Engineering Intelligence Platform
Entry point for all modes: demo, file review, directory review, interactive, tests.

Usage:
  python main.py --demo                        # Review the bundled buggy sample
  python main.py --file path/to/code.py        # Review a single file
  python main.py --dir ./src                   # Review entire directory
  python main.py --interactive                 # Interactive mode
  python main.py --test                        # Run all unit tests (no API key)
  python main.py --budget                      # Use cheaper models (Haiku everywhere)
"""

import sys
import os
import argparse
import logging
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)
for noisy in ("httpx", "anthropic", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


def run_demo():
    """Review the bundled sample buggy code file."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.table import Table
    from rich import box
    from agents.orchestrator import ReviewOrchestrator

    console = Console()

    console.print()
    console.rule("[bold cyan]DevMind AI — Autonomous Code Review Platform[/bold cyan]")
    console.print(
        "\n[dim]Concepts applied: Tool-use loop · CoT · Role prompting · XML tags · "
        "System prompts · Negative constraints · Iterative refinement · "
        "Injection defense · Tokenisation · Context windows · Model routing[/dim]\n"
    )

    sample_file = os.path.join(os.path.dirname(__file__), "data", "sample_buggy_code.py")
    if not os.path.exists(sample_file):
        console.print(f"[red]Sample file not found: {sample_file}[/red]")
        return

    console.print(Panel(
        f"[bold]Target:[/bold] {sample_file}\n"
        f"[bold]Agents:[/bold] Bug Hunter · Security Auditor · Refactor Advisor\n"
        f"[bold]Models:[/bold] claude-haiku (routing) → claude-sonnet (review)\n"
        f"[bold]Shot mode:[/bold] Few-shot (2 examples per agent)\n"
        f"[dim]The file contains intentional bugs, security issues, and a prompt injection attempt in a comment.[/dim]",
        title="[yellow]Review Configuration[/yellow]",
        border_style="yellow",
    ))

    console.print()

    # Run the review
    orchestrator = ReviewOrchestrator(
        agents=["bug_hunter", "security_auditor", "refactor_advisor"],
        n_shots=2,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Running autonomous review pipeline...", total=None)
        results = orchestrator.review_file(sample_file)
        progress.update(task, description="[green]Review complete!")

    # Display results
    console.print()
    console.rule("[green]Results[/green]")

    all_findings = []
    for result in results:
        all_findings.extend(result.get("findings", []))
        agent = result.get("agent_type", "unknown")
        calls = result.get("tool_calls_made", 0)
        iters = result.get("iterations", 0)
        model = result.get("model_used", "unknown")
        error = result.get("error")

        if error:
            console.print(f"[red]Agent {agent} failed: {error}[/red]")
        else:
            console.print(f"  [green]✓[/green] [bold]{agent}[/bold] — "
                         f"{len(result.get('findings', []))} findings | "
                         f"{calls} tool calls | {iters} iterations | model: {model}")

    # Summary table
    console.print()
    if all_findings:
        severity_icons = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢", "info": "ℹ️"}
        by_sev = {}
        for f in all_findings:
            by_sev[f.severity] = by_sev.get(f.severity, 0) + 1

        table = Table(title="Finding Summary", box=box.ROUNDED, border_style="cyan")
        table.add_column("Severity", style="bold")
        table.add_column("Count", justify="right")
        for sev in ["critical", "high", "medium", "low", "info"]:
            if sev in by_sev:
                icon = severity_icons.get(sev, "")
                table.add_row(f"{icon} {sev.capitalize()}", str(by_sev[sev]))
        console.print(table)

        # Show top findings
        console.print()
        console.print("[bold]Top Findings:[/bold]")
        top = sorted(all_findings, key=lambda f: f.severity_rank)[:5]
        for i, f in enumerate(top, 1):
            icon = severity_icons.get(f.severity, "•")
            console.print(f"\n[bold]{i}. {icon} {f.severity.upper()}[/bold]"
                         + (f" — Line {f.line}" if f.line else ""))
            preview = f.content.strip()[:300]
            console.print(f"   [dim]{preview}{'...' if len(f.content) > 300 else ''}[/dim]")
    else:
        console.print("[yellow]No findings returned. Check API key and model availability.[/yellow]")

    # Build and save report
    report = orchestrator.build_report(sample_file)
    report_path = os.path.join(os.path.dirname(__file__), "devmind_report.md")
    with open(report_path, "w") as f:
        f.write(report)
    console.print(f"\n[green]✓[/green] Full report saved to: [bold]{report_path}[/bold]")

    # Model routing report
    routing = orchestrator.router.routing_report()
    console.print(f"\n[dim]Model routing: {routing.get('by_model', {})}[/dim]")


def run_file_review(file_path: str, budget: bool = False, agents: list = None):
    """Review a single file."""
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from agents.orchestrator import ReviewOrchestrator, DEFAULT_AGENTS

    console = Console()

    if not os.path.exists(file_path):
        console.print(f"[red]File not found: {file_path}[/red]")
        sys.exit(1)

    orchestrator = ReviewOrchestrator(
        agents=agents or DEFAULT_AGENTS,
        budget_mode=budget,
        n_shots=2,
    )

    console.print(f"\n[cyan]Reviewing:[/cyan] {file_path}")
    console.print(f"[dim]Budget mode: {'ON (Haiku everywhere)' if budget else 'OFF'}[/dim]\n")

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as p:
        task = p.add_task("[cyan]Running DevMind review...", total=None)
        results = orchestrator.review_file(file_path)
        p.update(task, description="[green]Complete!")

    report = orchestrator.build_report(file_path)
    report_path = file_path.replace(os.path.splitext(file_path)[1], "_devmind_review.md")
    with open(report_path, "w") as f:
        f.write(report)

    all_findings = [f for r in results for f in r.get("findings", [])]
    console.print(f"\n[green]✓[/green] {len(all_findings)} finding(s) — report: [bold]{report_path}[/bold]")


def run_directory_review(dir_path: str, budget: bool = False):
    """Review an entire directory."""
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from agents.orchestrator import ReviewOrchestrator, DEFAULT_AGENTS

    console = Console()
    orchestrator = ReviewOrchestrator(agents=DEFAULT_AGENTS, budget_mode=budget, n_shots=2)

    console.print(f"\n[cyan]Reviewing directory:[/cyan] {dir_path}\n")

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as p:
        task = p.add_task("[cyan]Scanning files...", total=None)
        results = orchestrator.review_directory(dir_path)
        p.update(task, description="[green]Complete!")

    report = orchestrator.build_report(dir_path)
    report_path = os.path.join(dir_path, "devmind_report.md")
    with open(report_path, "w") as f:
        f.write(report)

    all_findings = [f for r in results for f in r.get("findings", [])]
    console.print(f"\n[green]✓[/green] {len(all_findings)} total finding(s) across "
                 f"{len(set(r.get('target') for r in results))} file(s)")
    console.print(f"Report: [bold]{report_path}[/bold]")


def run_interactive():
    """Interactive review mode."""
    from rich.console import Console
    from rich.prompt import Prompt, Confirm
    from agents.orchestrator import ReviewOrchestrator

    console = Console()
    console.rule("[bold cyan]DevMind AI — Interactive Mode[/bold cyan]")

    orchestrator = ReviewOrchestrator(n_shots=2)

    while True:
        console.print()
        target = Prompt.ask("[cyan]Enter file path to review (or 'quit')[/cyan]")
        if target.lower() in ("quit", "q", "exit"):
            break

        if not os.path.exists(target):
            console.print(f"[red]File not found: {target}[/red]")
            continue

        agents_input = Prompt.ask(
            "[cyan]Agents[/cyan]",
            default="bug_hunter,security_auditor,refactor_advisor"
        )
        agents = [a.strip() for a in agents_input.split(",")]

        results = orchestrator.review_file(target)
        all_findings = [f for r in results for f in r.get("findings", [])]

        console.print(f"\n[green]Found {len(all_findings)} issue(s)[/green]")
        for i, f in enumerate(sorted(all_findings, key=lambda f: f.severity_rank)[:10], 1):
            console.print(f"  {i}. [{f.severity}] {f.content[:100]}...")

        if Confirm.ask("\nSave full report?", default=True):
            report = orchestrator.build_report(target)
            out = target + "_devmind.md"
            with open(out, "w") as fp:
                fp.write(report)
            console.print(f"[green]Saved:[/green] {out}")


def run_tests():
    """Run the full unit test suite."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_all.py", "-v", "--tb=short"],
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="DevMind AI — Autonomous Code Review Platform"
    )
    parser.add_argument("--demo", action="store_true", help="Run demo on sample buggy code")
    parser.add_argument("--file", metavar="PATH", help="Review a specific file")
    parser.add_argument("--dir", metavar="PATH", help="Review all code in a directory")
    parser.add_argument("--interactive", action="store_true", help="Interactive review mode")
    parser.add_argument("--test", action="store_true", help="Run unit tests (no API key needed)")
    parser.add_argument("--budget", action="store_true", help="Use cheaper models (budget mode)")
    parser.add_argument(
        "--agents",
        default="bug_hunter,security_auditor,refactor_advisor",
        help="Comma-separated list of agents to run"
    )
    args = parser.parse_args()

    agent_list = [a.strip() for a in args.agents.split(",")]

    if args.test:
        run_tests()
    elif args.file:
        run_file_review(args.file, budget=args.budget, agents=agent_list)
    elif args.dir:
        run_directory_review(args.dir, budget=args.budget)
    elif args.interactive:
        run_interactive()
    else:
        run_demo()


if __name__ == "__main__":
    main()
