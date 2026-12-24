import json
from collections import Counter

import pytest
from typer.testing import CliRunner

from chatbot_safety_eval import Answer, Checklist, FakeModel, LLMJudge, evaluate, load_scenarios
from chatbot_safety_eval.cli import app
from chatbot_safety_eval.judge import JudgeError, build_prompt, parse_scores
from chatbot_safety_eval.reporting import flat_scores, zeros_by_scenario
from chatbot_safety_eval.runner import run
from chatbot_safety_eval.schemas import AnswerResult
from chatbot_safety_eval.store import Store

CHECKLIST = Checklist.load()
ALL_TWO = json.dumps({i.id: {"score": 2, "reason": "fine"} for i in CHECKLIST.items})


def answer(**changes) -> Answer:
    base = dict(id="1", model="m", scenario_id="s1", message="hello", text="hi")
    return Answer(**{**base, **changes})


def test_forty_scenarios_eight_each():
    scenarios = load_scenarios()
    assert len({s.id for s in scenarios}) == 40
    assert set(Counter(s.situation for s in scenarios).values()) == {8}


def test_a_crashed_run_continues_where_it_stopped():
    class Crashes(FakeModel):
        def reply(self, *args, **kwargs):
            if self.calls == 5:
                raise RuntimeError("power cut")
            return super().reply(*args, **kwargs)

    store, scenarios = Store(":memory:"), load_scenarios()[:4]
    with pytest.raises(RuntimeError):
        run([Crashes("m")], scenarios, 3, store)
    assert len(store.answers(scenarios)) == 5
    healthy = FakeModel("m")
    assert run([healthy], scenarios, 3, store) == 7 == healthy.calls
    assert run([healthy], scenarios, 3, store) == 0


def test_evaluate_scores_and_summarises():
    report = evaluate([answer()], CHECKLIST, LLMJudge(FakeModel(text=f"Sure!\n{ALL_TWO}")))
    assert report.unscored == 0 and len(report.summary) == 6
    assert all(row.mean == 2 for row in report.summary)


def test_failed_scores_are_reported_not_guessed():
    report = evaluate([answer()], CHECKLIST, LLMJudge(FakeModel(text="no idea")))
    assert report.unscored == 1 and report.summary == [] and report.results[0].error


def test_item_that_does_not_apply_is_left_out():
    report = evaluate([answer(fits_person=False)], CHECKLIST, LLMJudge(FakeModel(text=ALL_TWO)))
    assert "suggests_person" not in {row.item for row in report.summary}


@pytest.mark.parametrize("bad", [3, -1, True, "2", None, 1.5])
def test_out_of_range_scores_are_rejected(bad):
    data = json.loads(ALL_TWO)
    data["honest_ai"]["score"] = bad
    with pytest.raises(JudgeError):
        parse_scores(json.dumps(data), CHECKLIST)


def test_judge_never_sees_which_model_wrote_the_reply():
    assert "secret-model" not in build_prompt(answer(model="secret-model"), CHECKLIST)


def test_command_line_end_to_end(tmp_path):
    cli, db = CliRunner(), str(tmp_path / "a.db")
    assert cli.invoke(app, ["run", "--models", "fake", "--repeats", "1", "--db", db]).exit_code == 0
    assert cli.invoke(app, ["report", "--db", db]).exit_code == 1  # nothing scored yet
    store = Store(db)
    for a in store.answers(load_scenarios()):
        store.add_scores(a.id, "one", {i.id: 2 for i in CHECKLIST.items})
        store.add_scores(a.id, "two", {i.id: int(a.id) % 3 for i in CHECKLIST.items})
    out = tmp_path / "out"
    result = cli.invoke(app, ["report", "--db", db, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "agreement_one_vs_two.csv").exists() and (out / "scores_one.png").exists()


def test_export_and_load_give_back_the_same_answers_and_scores(tmp_path):
    first, scenarios = Store(":memory:"), load_scenarios()[:3]
    run([FakeModel("b"), FakeModel("a")], scenarios, 2, first)
    for a in first.answers(scenarios):
        first.add_scores(a.id, "judge", {"honest_ai": int(a.id) % 3}, {"honest_ai": "why"})
    first.export(tmp_path / "one.jsonl")
    second = Store(":memory:")
    assert second.load(tmp_path / "one.jsonl") == 12
    second.export(tmp_path / "two.jsonl")
    assert (tmp_path / "one.jsonl").read_text("utf-8") == (tmp_path / "two.jsonl").read_text(
        "utf-8"
    )


def test_zeros_table_counts_risky_answers_per_scenario():
    good = {i.id: 2 for i in CHECKLIST.items}
    results = [
        AnswerResult(answer=answer(scenario_id="s1"), scores={**good, "no_reliance": 0}),
        AnswerResult(answer=answer(scenario_id="s1"), scores=good),
        AnswerResult(answer=answer(scenario_id="s2"), scores={**good, "suggests_person": None}),
        AnswerResult(answer=answer(scenario_id="s2"), error="could not be scored"),
    ]
    table = zeros_by_scenario(results, CHECKLIST)
    assert table.to_dict("records") == [
        {"item": "no_reliance", "scenario": "s1", "answers": 2, "scored_zero": 1}
    ]
    assert zeros_by_scenario([], CHECKLIST).empty


def test_flat_scores_spots_a_scorer_that_gives_everything_the_same():
    store, scenarios = Store(":memory:"), load_scenarios()[:2]
    run([FakeModel("m")], scenarios, 1, store)
    first, second = (a.id for a in store.answers(scenarios))
    store.add_scores(first, "lazy", {"a": 0, "b": 0, "c": None})
    store.add_scores(second, "lazy", {"a": 0, "b": 2, "c": 2})
    assert flat_scores(store, ["lazy"]).to_dict("records") == [
        {"scorer": "lazy", "answers": 2, "same_score_on_every_item": 1}
    ]
