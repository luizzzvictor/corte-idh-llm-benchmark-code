import argparse
import csv
import json
import os
from typing import Any


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def join_list(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, list):
        return "; ".join(str(v) for v in x)
    return str(x)


def reparations_compact(target: dict[str, Any]) -> str:
    reps = target.get("reparations") or []
    out = []
    for r in reps:
        if not isinstance(r, dict):
            continue
        rep_no = r.get("rep_no")
        status = r.get("status")
        out.append(f"{rep_no}:{status}")
    return "; ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark/v1/items_closed_book.jsonl")
    ap.add_argument("--out", default="outputs/audit/closed_book_audit_sheet.csv")
    args = ap.parse_args()

    items = read_jsonl(args.benchmark)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "benchmark_item_id",
                "task",
                "item_id",
                "case_name",
                "question",
                "target_violations_rights",
                "target_violations_cadh",
                "target_in_relation_to_titles",
                "target_in_relation_to",
                "target_answer",
                "target_reparations_statuses",
                "model_id",
                "response_json",
                "response_text",
                "format_ok",
                "score_0_2",
                "missing",
                "extra",
                "uncertain_ok",
                "notes",
            ],
        )
        w.writeheader()

        for it in items:
            target = it.get("target") or {}
            inp = it.get("input") or {}
            case_name = (inp.get("case") or {}).get("case_name") or ""

            row = {
                "benchmark_item_id": it.get("benchmark_item_id") or "",
                "task": it.get("task") or "",
                "item_id": it.get("item_id") or "",
                "case_name": case_name,
                "question": inp.get("question") or "",
                "target_violations_rights": join_list(target.get("violations_rights")),
                "target_violations_cadh": join_list(target.get("violations_cadh")),
                "target_in_relation_to_titles": join_list(target.get("in_relation_to_titles")),
                "target_in_relation_to": join_list(target.get("in_relation_to")),
                "target_answer": target.get("answer") or "",
                "target_reparations_statuses": reparations_compact(target),
                "model_id": "",
                "response_json": "",
                "response_text": "",
                "format_ok": "",
                "score_0_2": "",
                "missing": "",
                "extra": "",
                "uncertain_ok": "",
                "notes": "",
            }
            w.writerow(row)

    print("Wrote", args.out, "rows=", len(items))


if __name__ == "__main__":
    main()

