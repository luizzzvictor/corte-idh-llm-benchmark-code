import json
from collections import Counter, defaultdict
from typing import Any


def read_jsonl(path: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def main() -> None:
    items = read_jsonl("benchmark/v1/items_closed_book.jsonl")
    task_counts = Counter([it.get("task") for it in items])
    per_case = defaultdict(int)
    for it in items:
        per_case[it.get("case_id")] += 1

    lines = []
    lines.append("# Benchmark v1 (closed-book) — Manifest")
    lines.append("")
    lines.append(f"- Total itens: {len(items)}")
    lines.append("- Tasks:")
    for t in ["A_articles", "C_evidence_qa", "B_reparations"]:
        if t in task_counts:
            lines.append(f"  - {t}: {task_counts[t]}")
    lines.append("")
    lines.append(f"- Casos cobertos: {len(per_case)} / 19")
    lines.append("")
    lines.append("## Itens por caso (case_id)")
    for case_id, n in sorted(per_case.items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"- {case_id}: {n}")
    lines.append("")

    with open("benchmark/v1/manifest_closed_book.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("Wrote benchmark/v1/manifest_closed_book.md")


if __name__ == "__main__":
    main()
