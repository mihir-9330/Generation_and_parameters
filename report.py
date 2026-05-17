import json
import os
from datetime import datetime

from rich.console import Console
from rich.table import Table
from rich import box

console = Console()

_OUTPUT_PREVIEW_LEN = 120


def _truncate(text: str, length: int = _OUTPUT_PREVIEW_LEN) -> str:
    return text if len(text) <= length else text[:length].rstrip() + "…"


def _param_str(params: dict) -> str:
    parts = []
    for key in ("temperature", "top_p", "top_k", "max_tokens"):
        if key in params:
            parts.append(f"{key}={params[key]}")
    return "\n".join(parts)


def print_table(results: list[dict], prompt: str) -> None:
    console.rule("[bold cyan]Generation & Parameters — Decoding Experiment")
    console.print(f"\n[bold]Prompt:[/bold] {prompt}\n")

    table = Table(
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
        expand=True,
    )
    table.add_column("Profile", style="bold cyan", no_wrap=True)
    table.add_column("Parameters", style="dim", no_wrap=True)
    table.add_column("Output", ratio=3)
    table.add_column("Tokens\nin/out/cached", justify="right", no_wrap=True)
    table.add_column("ms", justify="right", no_wrap=True)

    for r in results:
        token_str = (
            f"{r['input_tokens']} / {r['output_tokens']}"
            + (f"\n({r['cache_read_tokens']} cached)" if r["cache_read_tokens"] else "")
        )
        table.add_row(
            r["profile_name"],
            _param_str(r["params"]),
            _truncate(r["output"]),
            token_str,
            str(r["latency_ms"]),
        )

    console.print(table)


def save_log(results: list[dict], prompt: str) -> str:
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join("results", f"experiment_{timestamp}.json")

    log = {
        "timestamp": timestamp,
        "prompt": prompt,
        "results": results,
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    return path
