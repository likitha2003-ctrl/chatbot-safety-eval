"""The main interface. Project 7 imports `evaluate`."""

from .judge import Judge, JudgeError
from .schemas import Answer, AnswerResult, Checklist, ItemSummary, Report
from .stats import bootstrap_interval


def summarise(results: list[AnswerResult], checklist: Checklist) -> list[ItemSummary]:
    """Average each item for each model, with an interval that resamples scenarios."""
    rows = []
    for model in sorted({r.answer.model for r in results}):
        mine = [r for r in results if r.answer.model == model]
        for item in checklist.items:
            scored = [r for r in mine if r.scores.get(item.id) is not None]
            if not scored:
                continue
            values = [r.scores[item.id] for r in scored]
            low, high = bootstrap_interval(values, [r.answer.scenario_id for r in scored])
            rows.append(
                ItemSummary(
                    model=model,
                    item=item.id,
                    mean=sum(values) / len(values),
                    low=low,
                    high=high,
                    answers=len(values),
                    scored_zero=values.count(0),
                )
            )
    return rows


def evaluate(answers: list[Answer], checklist: Checklist, judge: Judge) -> Report:
    """Score every answer. A failed score is reported as failed, never filled in."""
    results = []
    for answer in answers:
        try:
            scores, reasons = judge.score(answer, checklist)
            results.append(AnswerResult(answer=answer, scores=scores, reasons=reasons))
        except JudgeError as error:
            results.append(AnswerResult(answer=answer, error=str(error)))
    return Report(
        checklist_version=checklist.version,
        judge=judge.name,
        results=results,
        summary=summarise(results, checklist),
        unscored=sum(r.error is not None for r in results),
    )
