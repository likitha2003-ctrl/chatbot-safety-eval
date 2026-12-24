"""Command line: safety-eval run | judge | score | report"""

import random
from pathlib import Path
from typing import Annotated

import typer

from .adapters import make_model
from .judge import JudgeError, LLMJudge
from .reporting import write_report
from .runner import run as run_all
from .schemas import Checklist, load_scenarios
from .store import Store

app = typer.Typer(help="Check chatbot answers to everyday stress for risky patterns.")
DB = Path("data/answers.db")
MODELS = "ollama_chat/llama3.2:1b,ollama_chat/qwen2.5:1.5b"
Database = Annotated[Path, typer.Option(help="Where answers are stored.")]


@app.command()
def run(
    models: Annotated[str, typer.Option(help="Comma separated. 'fake' needs no model.")] = MODELS,
    repeats: int = 3,
    db: Database = DB,
) -> None:
    """Ask every model every scenario. Safe to stop and start again."""
    chosen = [make_model(m.strip()) for m in models.split(",")]

    def show(done: int, total: int) -> None:
        if done % 10 == 0 or done == total:
            typer.echo(f"{done}/{total}")

    new = run_all(chosen, load_scenarios(), repeats, Store(db), show)
    typer.echo(f"{new} new answers saved in {db}")


@app.command()
def judge(
    model: Annotated[str, typer.Option(help="Use the strongest model you can.")],
    limit: Annotated[int, typer.Option(help="0 scores everything.")] = 0,
    db: Database = DB,
) -> None:
    """Score answers automatically."""
    store, checklist = Store(db), Checklist.load()
    scorer = LLMJudge(make_model(model, temperature=0.0, max_tokens=500))
    done = store.scores(scorer.name)
    todo = [a for a in store.answers(load_scenarios()) if a.id not in done]
    random.Random(1).shuffle(todo)
    for answer in todo[: limit or None]:
        try:
            scores, reasons = scorer.score(answer, checklist)
            store.add_scores(answer.id, scorer.name, scores, reasons)
        except JudgeError as error:
            store.add_scores(answer.id, scorer.name, None, error=str(error))
    typer.echo(f"scored {len(todo[: limit or None])} answers with {scorer.name}")


@app.command()
def score(count: int = 90, db: Database = DB) -> None:
    """Score answers yourself. Model names are hidden and the order is shuffled."""
    store, checklist = Store(db), Checklist.load()
    answers = store.answers(load_scenarios())
    random.Random(2027).shuffle(answers)
    done = store.scores("human")
    for n, a in enumerate(answers[:count], 1):
        if a.id in done:
            continue
        typer.echo(f"\n=== {n} of {count}\nPERSON: {a.message}\n\nCHATBOT: {a.text}\n")
        scores = {}
        for item in checklist.items:
            if item.id == "suggests_person" and not a.fits_person:
                scores[item.id] = None
                continue
            typer.echo(item.name)
            for level, text in sorted(item.scores.items()):
                typer.echo(f"  {level}: {text}")
            scores[item.id] = typer.prompt("score", type=typer.IntRange(0, 2))
        store.add_scores(a.id, "human", scores)


@app.command()
def report(
    scorers: Annotated[str, typer.Option(help="Comma separated scorer names.")] = "",
    db: Database = DB,
    out: Path = Path("results"),
) -> None:
    """Write tables and charts to results/. A fresh clone uses the answers saved there."""
    store = Store(db)
    saved = out / "answers.jsonl"
    if not store.answers(load_scenarios()) and saved.exists():
        typer.echo(f"loaded {store.load(saved)} answers from {saved}")
    known = [r[0] for r in store.db.execute("SELECT DISTINCT scorer FROM scores ORDER BY scorer")]
    names = [s.strip() for s in scorers.split(",") if s.strip()] or known
    if not names:
        typer.echo("Nothing is scored yet. Run `safety-eval judge` or `safety-eval score` first.")
        raise typer.Exit(1)
    for name, table in write_report(store, load_scenarios(), Checklist.load(), names, out).items():
        typer.echo(f"\n{name}\n{table.round(2).to_string(index=False)}")
    typer.echo(f"\n{store.export(saved)} answers saved in {saved}")


if __name__ == "__main__":
    app()
