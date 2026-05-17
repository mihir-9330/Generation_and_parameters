import sys
from experiment import run_experiment
from report import print_table, save_log, console

DEFAULT_PROMPT = "Explain quantum entanglement in one sentence."


def main() -> None:
    prompt = DEFAULT_PROMPT

    args = sys.argv[1:]
    if "--prompt" in args:
        idx = args.index("--prompt")
        if idx + 1 < len(args):
            prompt = args[idx + 1]
        else:
            console.print("[red]Error:[/red] --prompt flag requires a value.")
            sys.exit(1)

    console.print(f"[dim]Running 6 profiles on model gemini-3.1-flash-lite…[/dim]\n")

    results = run_experiment(prompt)
    print_table(results, prompt)

    log_path = save_log(results, prompt)
    console.print(f"\n[green]Full log saved →[/green] {log_path}")


if __name__ == "__main__":
    main()
