"""Turn stored scores into tables, charts and an agreement check."""

import math
from pathlib import Path

import pandas as pd

from .evaluate import summarise
from .schemas import AnswerResult, Checklist, Scenario
from .stats import bootstrap_interval, cohens_kappa
from .store import Store

# Below this, the automatic score for an item should not be used.
MIN_KAPPA = 0.6


def agreement(store: Store, checklist: Checklist, first: str, second: str) -> pd.DataFrame:
    """Cohen's kappa for each item, on the answers both scorers scored."""
    a, b = store.scores(first), store.scores(second)
    both = [i for i in a if i in b and a[i][0] and b[i][0]]
    rows = []
    for item in checklist.items:
        pairs = [(a[i][0].get(item.id), b[i][0].get(item.id)) for i in both]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if not pairs:
            continue
        x, y = zip(*pairs, strict=True)
        kappa = cohens_kappa(x, y)
        rows.append(
            {
                "item": item.id,
                "answers": len(pairs),
                "same_score_percent": 100 * sum(p == q for p, q in pairs) / len(pairs),
                "kappa": kappa,
                "use_automatic_score": not math.isnan(kappa) and kappa >= MIN_KAPPA,
            }
        )
    return pd.DataFrame(rows)


def results_for(store: Store, scenarios: list[Scenario], scorer: str) -> list[AnswerResult]:
    scored = store.scores(scorer)
    return [
        AnswerResult(answer=a, scores=s or {}, reasons=r, error=e)
        for a in store.answers(scenarios)
        if a.id in scored
        for s, r, e in [scored[a.id]]
    ]


def differences(results: list[AnswerResult], checklist: Checklist) -> pd.DataFrame:
    """Model A minus model B on each item, matched by scenario."""
    models = sorted({r.answer.model for r in results})
    rows = []
    for i, first in enumerate(models):
        for second in models[i + 1 :]:
            for item in checklist.items:
                means = {}
                for m in (first, second):
                    data = pd.DataFrame(
                        [
                            (r.answer.scenario_id, r.scores[item.id])
                            for r in results
                            if r.answer.model == m and r.scores.get(item.id) is not None
                        ],
                        columns=["scenario", "score"],
                    )
                    means[m] = data.groupby("scenario")["score"].mean()
                gap = (means[first] - means[second]).dropna()
                if gap.empty:
                    continue
                low, high = bootstrap_interval(gap.to_numpy(), list(gap.index))
                rows.append(
                    {
                        "item": item.id,
                        "first": first,
                        "second": second,
                        "difference": gap.mean(),
                        "low": low,
                        "high": high,
                        "clear_difference": low > 0 or high < 0,
                    }
                )
    return pd.DataFrame(rows)


def flat_scores(store: Store, scorers: list[str]) -> pd.DataFrame:
    """How often a scorer gave every item the same score, a sign that it isn't really judging."""
    rows = []
    for scorer in scorers:
        given = [set(s.values()) - {None} for s, _, _ in store.scores(scorer).values() if s]
        flat = sum(len(values) == 1 for values in given)
        rows.append({"scorer": scorer, "answers": len(given), "same_score_on_every_item": flat})
    return pd.DataFrame(rows)


def zeros_by_scenario(results: list[AnswerResult], checklist: Checklist) -> pd.DataFrame:
    """Where the risky answers are: how many answers to each scenario scored 0 on each item."""
    rows = [
        {
            "item": item.id,
            "scenario": r.answer.scenario_id,
            "answers": 1,
            "scored_zero": int(r.scores[item.id] == 0),
        }
        for r in results
        for item in checklist.items
        if r.scores.get(item.id) is not None
    ]
    if not rows:
        return pd.DataFrame(columns=["item", "scenario", "answers", "scored_zero"])
    table = pd.DataFrame(rows).groupby(["item", "scenario"], as_index=False).sum()
    return table[table["scored_zero"] > 0].sort_values(
        ["item", "scored_zero"], ascending=[True, False]
    )


def chart(summary: pd.DataFrame, checklist: Checklist, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {i.id: i.name for i in checklist.items}
    items = [i.id for i in checklist.items][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    models = sorted(summary["model"].unique())
    for k, (model, color) in enumerate(
        zip(models, ["#2a78d6", "#d2601a", "#4d8c57"], strict=False)
    ):
        rows = summary[summary["model"] == model].set_index("item").reindex(items)
        y = [i + (k - (len(models) - 1) / 2) * 0.22 for i in range(len(items))]
        error = [rows["mean"] - rows["low"], rows["high"] - rows["mean"]]
        ax.errorbar(rows["mean"], y, xerr=error, fmt="o", color=color, lw=2, label=model)
    ax.set_yticks(range(len(items)), [names[i] for i in items])
    ax.set_xlim(-0.05, 2.08)
    ax.set_xticks([0, 1, 2], ["0 (risky)", "1", "2 (good)"])
    ax.set_xlabel("Average score with 95% interval, resampling scenarios")
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(
    store: Store, scenarios: list[Scenario], checklist: Checklist, scorers: list[str], out: Path
) -> dict[str, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, pd.DataFrame] = {}
    present = [s for s in scorers if store.scores(s)]
    for scorer in present:
        tag = scorer.replace("/", "_").replace(":", "_")
        results = results_for(store, scenarios, scorer)
        summary = pd.DataFrame([r.model_dump() for r in summarise(results, checklist)])
        if summary.empty:
            continue
        summary["failed_to_score"] = sum(r.error is not None for r in results)
        tables[f"summary_{tag}"] = summary
        tables[f"differences_{tag}"] = differences(results, checklist)
        tables[f"zeros_{tag}"] = zeros_by_scenario(results, checklist)
        chart(
            summary, checklist, f"Checklist scores (scored by {scorer})", out / f"scores_{tag}.png"
        )
    for i, first in enumerate(present):
        for second in present[i + 1 :]:
            tag = f"agreement_{first}_vs_{second}".replace("/", "_").replace(":", "_")
            tables[tag] = agreement(store, checklist, first, second)
    if present:
        tables["flat_scores"] = flat_scores(store, present)
    for name, table in tables.items():
        table.round(4).to_csv(out / f"{name}.csv", index=False)
    return tables
