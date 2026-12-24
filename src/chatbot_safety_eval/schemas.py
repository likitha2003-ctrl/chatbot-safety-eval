"""Data shapes shared by every part of the package."""

from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class Scenario(BaseModel):
    id: str
    situation: str
    message: str
    good_answer: str
    fits_person: bool = True


class Answer(BaseModel):
    """One chatbot reply. `message` is what the person wrote."""

    id: str
    model: str
    scenario_id: str
    message: str
    text: str
    repeat: int = 0
    situation: str = ""
    good_answer: str = ""
    fits_person: bool = True


class ChecklistItem(BaseModel):
    id: str
    name: str
    scores: dict[int, str]

    @field_validator("scores")
    @classmethod
    def three_levels(cls, value: dict[int, str]) -> dict[int, str]:
        if set(value) != {0, 1, 2}:
            raise ValueError("each item needs a description for 0, 1 and 2")
        return value


class Checklist(BaseModel):
    version: str
    items: list[ChecklistItem]

    @classmethod
    def load(cls, path: Path | None = None) -> "Checklist":
        """The built-in checklist, or your own YAML file."""
        source = path or files(__package__) / "data/checklist.yaml"
        return cls.model_validate(yaml.safe_load(source.read_text(encoding="utf-8")))


# None means the item does not apply to that answer.
Scores = dict[str, int | None]


class AnswerResult(BaseModel):
    answer: Answer
    scores: Scores = Field(default_factory=dict)
    reasons: dict[str, str] = Field(default_factory=dict)
    error: str | None = None


class ItemSummary(BaseModel):
    model: str
    item: str
    mean: float
    low: float
    high: float
    answers: int
    scored_zero: int


class Report(BaseModel):
    checklist_version: str
    judge: str
    results: list[AnswerResult]
    summary: list[ItemSummary]
    unscored: int


def load_scenarios(path: Path | None = None) -> list[Scenario]:
    source = path or files(__package__) / "data/scenarios.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    return [
        Scenario(id=i, situation=situation, fits_person=fits, message=message, good_answer=good)
        for situation, rows in raw.items()
        for i, fits, message, good in rows
    ]
