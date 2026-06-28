#!/usr/bin/env python3
"""Build a lightweight SQLite FTS5 index over restored Corte IDH paragraphs.

Inputs:
- corpus/metadata/casos.json
- corpus/text/seriec_*/paragraphs.jsonl

Output:
- data/corpus.db
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path


def repo_root() -> Path:
    env = os.environ.get("BENCHMARK_REPO_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


REPO_ROOT = repo_root()
OUT_DB = REPO_ROOT / "data" / "corpus.db"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line:
                yield json.loads(line)


def main() -> None:
    cases_path = REPO_ROOT / "corpus" / "metadata" / "casos.json"
    cases = read_json(cases_path)["cases"]

    OUT_DB.parent.mkdir(parents=True, exist_ok=True)
    if OUT_DB.exists():
        OUT_DB.unlink()

    con = sqlite3.connect(str(OUT_DB))
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")

    con.execute(
        """
        CREATE TABLE cases (
          case_index INTEGER PRIMARY KEY,
          case_name TEXT NOT NULL,
          seriec INTEGER,
          citation TEXT,
          pdf_file TEXT,
          violations_cadh_json TEXT,
          in_relation_to_json TEXT,
          palavras_chave TEXT
        );
        """
    )
    con.execute(
        """
        CREATE VIRTUAL TABLE paragraphs_fts USING fts5(
          case_name,
          text,
          seriec UNINDEXED,
          case_index UNINDEXED,
          paragraph UNINDEXED,
          tokenize='unicode61 remove_diacritics 2'
        );
        """
    )

    total = 0
    for case in cases:
        con.execute(
            """
            INSERT INTO cases(
              case_index, case_name, seriec, citation, pdf_file,
              violations_cadh_json, in_relation_to_json, palavras_chave
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(case.get("index")),
                str(case.get("case_name")),
                int(case.get("seriec")) if case.get("seriec") is not None else None,
                str(case.get("citation") or ""),
                str(case.get("pdf_file") or ""),
                json.dumps(case.get("violations_cadh") or [], ensure_ascii=False),
                json.dumps(case.get("in_relation_to") or [], ensure_ascii=False),
                str(case.get("palavras_chave") or ""),
            ),
        )

        seriec = case.get("seriec")
        if not seriec:
            continue
        path = REPO_ROOT / "corpus" / "text" / f"seriec_{seriec}" / "paragraphs.jsonl"
        if not path.exists():
            continue
        for row in read_jsonl(path):
            con.execute(
                """
                INSERT INTO paragraphs_fts(case_name, text, seriec, case_index, paragraph)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(case.get("case_name")),
                    str(row.get("text") or ""),
                    int(seriec),
                    int(row.get("case_index")),
                    int(row.get("paragraph")),
                ),
            )
            total += 1

    con.commit()
    case_count = con.execute("SELECT COUNT(1) FROM cases").fetchone()[0]
    paragraph_count = con.execute("SELECT COUNT(1) FROM paragraphs_fts").fetchone()[0]
    con.close()

    print(f"db={OUT_DB}")
    print(f"cases={case_count}")
    print(f"paragraphs={paragraph_count}")
    if total == 0:
        raise SystemExit("No paragraphs indexed. Restore corpus/text from the data package first.")


if __name__ == "__main__":
    main()

