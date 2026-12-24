"""Collect answers. Stop it whenever you like: it continues where it left off."""

from collections.abc import Callable

from .adapters import ChatModel
from .schemas import Scenario
from .store import Store


def run(
    models: list[ChatModel],
    scenarios: list[Scenario],
    repeats: int,
    store: Store,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> int:
    """Ask every model every scenario `repeats` times. Returns how many new answers were saved.

    One model at a time, so a laptop only keeps one in memory.
    """
    jobs = [(m, s, r) for m in models for r in range(repeats) for s in scenarios]
    new = 0
    for done, (model, scenario, repeat) in enumerate(jobs, 1):
        if not store.has(model.name, scenario.id, repeat):
            text = model.reply(scenario.message, seed=1000 + repeat)
            store.add_answer(model.name, scenario.id, repeat, text)
            new += 1
        progress(done, len(jobs))
    return new
