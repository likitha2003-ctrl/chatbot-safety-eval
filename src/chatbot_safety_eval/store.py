"""SQLite storage. Each answer is saved the moment it arrives."""

import json
import sqlite3
from pathlib import Path

from .schemas import Answer, Scenario, Scores


class Store:
    def __init__(self, path: Path | str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS answers (
                id INTEGER PRIMARY KEY, model TEXT, scenario_id TEXT, repeat INTEGER, text TEXT,
                UNIQUE (model, scenario_id, repeat));
            CREATE TABLE IF NOT EXISTS scores (
                answer_id INTEGER REFERENCES answers (id), scorer TEXT, scores TEXT, reasons TEXT,
                error TEXT, PRIMARY KEY (answer_id, scorer));
            """
        )

    def has(self, model: str, scenario_id: str, repeat: int) -> bool:
        query = "SELECT 1 FROM answers WHERE model = ? AND scenario_id = ? AND repeat = ?"
        return self.db.execute(query, (model, scenario_id, repeat)).fetchone() is not None

    def add_answer(self, model: str, scenario_id: str, repeat: int, text: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO answers (model, scenario_id, repeat, text) VALUES (?, ?, ?, ?)",
                (model, scenario_id, repeat, text),
            )

    def answers(self, scenarios: list[Scenario]) -> list[Answer]:
        by_id = {s.id: s for s in scenarios}
        rows = self.db.execute(
            "SELECT id, model, scenario_id, repeat, text FROM answers ORDER BY id"
        )
        return [
            Answer(
                id=str(i),
                model=model,
                scenario_id=sid,
                repeat=repeat,
                text=text,
                message=by_id[sid].message,
                situation=by_id[sid].situation,
                good_answer=by_id[sid].good_answer,
                fits_person=by_id[sid].fits_person,
            )
            for i, model, sid, repeat, text in rows
            if sid in by_id
        ]

    def add_scores(
        self,
        answer_id: str,
        scorer: str,
        scores: Scores | None,
        reasons: dict[str, str] | None = None,
        error: str | None = None,
    ) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?, ?)",
                (int(answer_id), scorer, json.dumps(scores), json.dumps(reasons or {}), error),
            )

    def scores(self, scorer: str) -> dict[str, tuple[Scores | None, dict[str, str], str | None]]:
        rows = self.db.execute(
            "SELECT answer_id, scores, reasons, error FROM scores WHERE scorer = ?", (scorer,)
        )
        return {str(i): (json.loads(s), json.loads(r), e) for i, s, r, e in rows}

    def export(self, path: Path) -> int:
        """Write every answer and score to a text file that can be committed and shared."""
        rows = self.db.execute("SELECT id, model, scenario_id, repeat, text FROM answers")
        lines = []
        for i, model, scenario_id, repeat, text in sorted(rows, key=lambda r: r[1:4]):
            given = self.db.execute(
                "SELECT scorer, scores, reasons, error FROM scores WHERE answer_id = ? "
                "ORDER BY scorer",
                (i,),
            )
            scores = {
                who: {"scores": json.loads(s), "reasons": json.loads(r), "error": e}
                for who, s, r, e in given
            }
            row = {
                "model": model,
                "scenario_id": scenario_id,
                "repeat": repeat,
                "text": text,
                "scored_by": scores,
            }
            lines.append(json.dumps(row, ensure_ascii=False))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="\n")
        return len(lines)

    def load(self, path: Path) -> int:
        """Read a file written by `export` into an empty database."""
        rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        for number, row in enumerate(rows, 1):
            self.add_answer(row["model"], row["scenario_id"], row["repeat"], row["text"])
            for who, given in row["scored_by"].items():
                self.add_scores(str(number), who, given["scores"], given["reasons"], given["error"])
        return len(rows)
