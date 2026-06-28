from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_score_closed_book_minimal(tmp_path: Path) -> None:
    benchmark = tmp_path / "items.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    cadh_map = tmp_path / "cadh_articles.json"
    out_dir = tmp_path / "scored"

    write_jsonl(
        benchmark,
        [
            {
                "benchmark_item_id": "v1_test_001",
                "task": "A_articles",
                "item_id": "case_violations",
                "target": {"violations_rights": ["Direito à vida"]},
                "input": {"case": {"case_name": "Caso Teste"}},
            }
        ],
    )
    write_jsonl(
        predictions,
        [
            {
                "benchmark_item_id": "v1_test_001",
                "response_json": {"violations_rights": ["Direito à vida"]},
            }
        ],
    )
    cadh_map.write_text('{"articles":[{"article":4,"title":"Direito à vida"}]}', encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "eval" / "score_closed_book.py"
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--benchmark",
            str(benchmark),
            "--predictions",
            str(predictions),
            "--cadh-map",
            str(cadh_map),
            "--out-dir",
            str(out_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "summary.json" in result.stdout
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["tasks"]["A_articles"]["rights_f1"] == 1.0
    assert (out_dir / "per_item.jsonl").exists()

