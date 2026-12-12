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
  python main.py --budget                      # Use cheaper models
  python main.py --dir ./src --fail-on high    # Exit 1 if any high/critical finding (CI)
  python main.py --file x.py --json out.json   # Also write machine-readable results

Exit codes: 0 ok · 1 findings at/above --fail-on · 2 bad input · 3 an agent failed
"""

import sys
import os
import json
import argparse
import logging
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# Windows consoles/pipes often default to cp1252, which can't encode the emoji and
# spinner glyphs used in the output — switch the standard streams to UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
for noisy in ("httpx", "anthropic", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

SEVERITIES = ["critical", "high", "medium", "low", "info"]


def _write_text(path: str, text: str):
    # Reports contain emoji — always write UTF-8 (Windows defaults to cp1252).
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def default_report_path(target: str) -> str:
    if os.path.isdir(target):
        return os.path.join(target, "devmind_report.md")
    base, _ = os.path.splitext(target)
    return f"{base}_devmind_review.md"


def exceeds_threshold(findings, fail_on: str) -> bool:
    """True if any (verified or unchecked) finding is at or above the fail-on severity."""
    if not fail_on or fail_on == "none":
        return False
    limit = SEVERITIES.index(fail_on)
    return any(f.severity_rank <= limit and f.verified is not False for f in findings)


def print_summary(console, orchestrator, top_n: int = 5):
    from rich.table import Table
    from rich.text import Text
    from rich import box
    from core.parser import SEVERITY_ICONS

    results = orchestrator.get_all_results()
    for r in results:
        if r.get("agent_type") == "guard":
            console.print(f"  [yellow]🛡[/yellow] [bold]injection guard[/bold] — "
                          f"{len(r['findings'])} redacted line(s) in {r['target']}")
        elif r.get("error"):
            console.print(f"  [red]✗ {r['agent_type']} failed on {r['target']}: {r['error']}[/red]")
        else:
            chunk = f" [{r['chunk']}]" if r.get("chunk") else ""
            console.print(f"  [green]✓[/green] [bold]{r['agent_type']}[/bold]{chunk} — "
                          f"{len(r['findings'])} findings | {r.get('tool_calls_made', 0)} tool calls | "
                          f"{r.get('iterations', 0)} iterations | model: {r.get('model_used')}")

    findings = orchestrator.all_findings()
    console.print()
    if not findings:
        if any(r.get("error") for r in results):
            console.print("[yellow]No findings — agents failed. Check credentials "
                          "(`ant auth login` or ANTHROPIC_API_KEY) and the errors above.[/yellow]")
        else:
            console.print("[green]No issues found.[/green]")
        return

    by_sev: dict[str, int] = {}
    for f in findings:
        by_sev[f.severity] = by_sev.get(f.severity, 0) + 1
    table = Table(title="Finding Summary", box=box.ROUNDED, border_style="cyan")
    table.add_column("Severity", style="bold")
    table.add_column("Count", justify="right")
    for sev in SEVERITIES:
        if sev in by_sev:
            table.add_row(f"{SEVERITY_ICONS[sev]} {sev.capitalize()}", str(by_sev[sev]))
    console.print(table)

    console.print("\n[bold]Top Findings:[/bold]")
    for i, f in enumerate(sorted(findings, key=lambda f: (f.severity_rank, f.line or 0))[:top_n], 1):
        where = f" — {os.path.basename(f.file_path or '')}:{f.line}" if f.line else ""
        console.print(f"\n[bold]{i}. {SEVERITY_ICONS.get(f.severity, '•')} {f.severity.upper()}"
                      f"[/bold] [dim]{f.agent_type}[/dim]{where}")
        preview = f.content.strip()
        console.print(Text(f"   {preview[:300]}{'...' if len(preview) > 300 else ''}", style="dim"))


def run_review(target: str, agents: list[str], budget: bool = False, report_path: str = None,
               json_path: str = None, fail_on: str = "none", banner: str = None) -> int:
    """Review a file or directory, write reports, print a summary. Returns exit code."""
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from agents.orchestrator import ReviewOrchestrator

    console = Console()
    if not os.path.exists(target):
        console.print(f"[red]Not found: {target}[/red]")
        return 2

    try:
        orchestrator = ReviewOrchestrator(agents=agents, budget_mode=budget, n_shots=2)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        return 2

    if banner:
        console.rule(banner)
    console.print(f"\n[cyan]Reviewing:[/cyan] {target}")
    console.print(f"[dim]Agents: {', '.join(orchestrator.agent_types)} | "
                  f"budget mode: {'ON' if budget else 'OFF'}[/dim]\n")

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as p:
        task = p.add_task("[cyan]Running DevMind review...", total=None)
        if os.path.isdir(target):
            orchestrator.review_directory(target)
        else:
            orchestrator.review_file(target)
        p.update(task, description="[green]Complete!")

    console.print()
    print_summary(console, orchestrator)

    report_path = report_path or default_report_path(target)
    _write_text(report_path, orchestrator.build_report(target))
    console.print(f"\n[green]✓[/green] Report: [bold]{report_path}[/bold]")
    if json_path:
        _write_text(json_path, json.dumps(orchestrator.build_json(target), indent=2, default=str))
        console.print(f"[green]✓[/green] JSON:   [bold]{json_path}[/bold]")

    routing = orchestrator.router.routing_report()
    console.print(f"[dim]Model routing: {routing.get('by_model', {})}[/dim]")

    if exceeds_threshold(orchestrator.all_findings(), fail_on):
        console.print(f"[red]Failing: findings at or above '{fail_on}' severity.[/red]")
        return 1
    if any(r.get("error") for r in orchestrator.get_all_results()):
        console.print("[yellow]Review incomplete: one or more agents failed (exit code 3).[/yellow]")
        return 3
    return 0


def run_interactive(budget: bool = False):
    from rich.console import Console
    from rich.prompt import Prompt
    from agents.orchestrator import DEFAULT_AGENTS

    console = Console()
    console.rule("[bold cyan]DevMind AI — Interactive Mode[/bold cyan]")
    while True:
        console.print()
        target = Prompt.ask("[cyan]File or directory to review (or 'quit')[/cyan]").strip()
        if target.lower() in ("quit", "q", "exit"):
            break
        agents_input = Prompt.ask("[cyan]Agents[/cyan]", default=",".join(DEFAULT_AGENTS))
        agents = [a.strip() for a in agents_input.split(",") if a.strip()]
        run_review(target, agents, budget=budget)


def run_tests() -> int:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", os.path.join("test", "test_all.py"), "-v", "--tb=short"],
        cwd=ROOT,
    )
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description="DevMind AI — Autonomous Code Review Platform")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--demo", action="store_true", help="Run demo on sample buggy code (default)")
    mode.add_argument("--file", metavar="PATH", help="Review a specific file")
    mode.add_argument("--dir", metavar="PATH", help="Review all code in a directory")
    mode.add_argument("--interactive", action="store_true", help="Interactive review mode")
    mode.add_argument("--test", action="store_true", help="Run unit tests (no API key needed)")
    parser.add_argument("--budget", action="store_true", help="Use cheaper models (budget mode)")
    parser.add_argument("--agents", default="bug_hunter,security_auditor,refactor_advisor",
                        help="Comma-separated agents: bug_hunter, security_auditor, "
                             "refactor_advisor, test_writer, architect")
    parser.add_argument("--output", metavar="PATH", help="Markdown report path")
    parser.add_argument("--json", metavar="PATH", help="Also write JSON results to PATH")
    parser.add_argument("--fail-on", choices=SEVERITIES[:-1] + ["none"], default="none",
                        help="Exit with code 1 if any finding is at or above this severity")
    args = parser.parse_args()

    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    common = dict(agents=agents, budget=args.budget, report_path=args.output,
                  json_path=args.json, fail_on=args.fail_on)

    if args.test:
        sys.exit(run_tests())
    elif args.file:
        sys.exit(run_review(args.file, **common))
    elif args.dir:
        sys.exit(run_review(args.dir, **common))
    elif args.interactive:
        run_interactive(budget=args.budget)
    else:
        sample = os.path.join(ROOT, "data", "sample_buggy_code.py")
        common["report_path"] = args.output or os.path.join(ROOT, "devmind_report.md")
        sys.exit(run_review(sample, banner="[bold cyan]DevMind AI — Autonomous Code Review "
                                           "Platform (demo)[/bold cyan]", **common))


if __name__ == "__main__":
    main()
