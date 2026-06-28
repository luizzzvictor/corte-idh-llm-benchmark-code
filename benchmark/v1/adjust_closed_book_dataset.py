import json
import re
from collections import defaultdict
from typing import Any


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def uniq(seq: list[Any]) -> list[Any]:
    out: list[Any] = []
    seen: set[Any] = set()
    for x in seq:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def build_reps_by_case_index() -> dict[int, list[dict[str, Any]]]:
    reps_by_case: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with open("corpus/metadata/reparacoes.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            reps_by_case[int(r["case_index"])].append(r)
    for k, v in reps_by_case.items():
        v.sort(key=lambda r: int(r["repair_no"]))
    return dict(reps_by_case)


def build_cases_index() -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    casos = read_json("corpus/metadata/casos.json")["cases"]
    by_index = {int(c["index"]): c for c in casos}
    seriec_to_name: dict[int, str] = {}
    for c in casos:
        s = c.get("seriec")
        if isinstance(s, int) and c.get("case_name"):
            seriec_to_name[s] = c["case_name"]
    return by_index, seriec_to_name


def load_cadh_titles() -> dict[int, str]:
    data = read_json("corpus/metadata/cadh_articles.json")
    titles: dict[int, str] = {}
    for row in data.get("articles", []):
        try:
            titles[int(row["article"])] = str(row["title"])
        except Exception:
            continue
    return titles


def base_article_no(article_str: Any) -> int | None:
    if article_str is None:
        return None
    m = re.search(r"(\d{1,3})", str(article_str))
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def to_titles(article_list: list[Any], cadh_titles: dict[int, str]) -> list[str]:
    out: list[str] = []
    for a in article_list or []:
        base = base_article_no(a)
        if base is None:
            continue
        t = cadh_titles.get(base)
        if t:
            out.append(t)
    return sorted(uniq(out))


def build_full_a_items() -> list[dict[str, Any]]:
    casos_by_index, _ = build_cases_index()
    cadh_titles = load_cadh_titles()

    a_items: list[dict[str, Any]] = []
    for case_index, c in sorted(casos_by_index.items(), key=lambda kv: kv[0]):
        seriec = c.get("seriec")
        if not isinstance(seriec, int):
            continue
        case_id = f"seriec_{seriec}"
        case_name = c.get("case_name") if isinstance(c.get("case_name"), str) else case_id

        violations_cadh = c.get("violations_cadh") or []
        in_relation_to = c.get("in_relation_to") or []
        if not isinstance(violations_cadh, list):
            violations_cadh = []
        if not isinstance(in_relation_to, list):
            in_relation_to = []

        a_items.append(
            {
                "benchmark_version": "v1",
                "task": "A_articles",
                "item_id": f"{case_id}_violations_all",
                "case_id": case_id,
                "seriec": seriec,
                "source": {
                    "case_index": case_index,
                    "pdf_file": c.get("pdf_file"),
                    "note": "aggregated_case_level_violations_from_casos_json",
                },
                "target": {
                    "violations_cadh": violations_cadh,
                    "violations_rights": to_titles(violations_cadh, cadh_titles),
                    "in_relation_to": in_relation_to,
                    "in_relation_to_titles": to_titles(in_relation_to, cadh_titles),
                },
                "input": {
                    "mode": "closed-book",
                    "case": {"case_id": case_id, "seriec": seriec, "case_name": case_name},
                    "question": (
                        f"Caso: {case_name}. Na parte declarativa dos pontos resolutivos, "
                        "quais direitos (títulos dos artigos da CADH) foram declarados violados? "
                        "Se souber, inclua também os artigos da CADH e os artigos \"em relação a\"."
                    ),
                    "required_format": {
                        "violations_rights": "string[] (ex.: \"Direito à vida\")",
                        "violations_cadh": "string[] (opcional, ex.: \"4.1\")",
                        "in_relation_to": "string[] (opcional, ex.: \"1.1\")",
                        "citations": "string (opcional)",
                        "uncertain": "boolean",
                        "notes": "string",
                    },
                },
            }
        )

    return a_items


def build_full_b_items(existing_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reps_by_case = build_reps_by_case_index()
    casos_by_index, _ = build_cases_index()

    b_items: list[dict[str, Any]] = []
    for case_index, reps in sorted(reps_by_case.items(), key=lambda kv: kv[0]):
        c = casos_by_index.get(case_index)
        if not c:
            continue
        seriec = c.get("seriec")
        if not isinstance(seriec, int):
            continue
        case_id = f"seriec_{seriec}"
        case_name = c.get("case_name")
        if not isinstance(case_name, str):
            case_name = case_id

        target_reps = [
            {"rep_no": int(r["repair_no"]), "text": r["text"], "status": r["status"]} for r in reps
        ]
        status_set = sorted(uniq([r["status"] for r in reps]))
        rep_range = [int(target_reps[0]["rep_no"]), int(target_reps[-1]["rep_no"])]

        b_items.append(
            {
                "benchmark_version": "v1",
                "task": "B_reparations",
                "item_id": f"{case_id}_reps_all",
                "case_id": case_id,
                "seriec": seriec,
                "source": {
                    "case_index": case_index,
                    "pdf_file": c.get("pdf_file"),
                    "rep_range": rep_range,
                    "note": "all_reparations_for_case",
                },
                "target": {"reparations": target_reps, "status_set": status_set},
                "input": {
                    "mode": "closed-book",
                    "case": {"case_id": case_id, "seriec": seriec, "case_name": case_name},
                    "question": f"Caso: {case_name}. Quais são as medidas de reparação (pontos resolutivos) e seus estados de cumprimento?",
                    "required_format": {
                        "reparations": '[{rep_no:int, status:one_of_4, text:string(opcional)}]',
                        "citations": "string (opcional)",
                        "uncertain": "boolean",
                        "notes": "string",
                    },
                },
            }
        )

    return b_items


def chunk_reparations(case_index: int, chunk_no: int, chunk_size: int = 4) -> list[dict[str, Any]]:
    reps_by_case = build_reps_by_case_index()
    reps = reps_by_case.get(case_index, [])
    if not reps:
        return []
    start = (chunk_no - 1) * chunk_size
    return reps[start : start + chunk_size]


def build_reparations_text_without_status(reps: list[dict[str, Any]]) -> str:
    lines = []
    for r in reps:
        lines.append(f"({int(r['repair_no'])}) {r['text']}")
    return "\n".join(lines).strip()


def build_full_c_status_items() -> list[dict[str, Any]]:
    reps_by_case = build_reps_by_case_index()
    casos_by_index, _ = build_cases_index()

    c_items: list[dict[str, Any]] = []
    for case_index, reps in sorted(reps_by_case.items(), key=lambda kv: kv[0]):
        c = casos_by_index.get(case_index)
        if not c:
            continue
        seriec = c.get("seriec")
        if not isinstance(seriec, int):
            continue
        case_id = f"seriec_{seriec}"
        case_name = c.get("case_name")
        if not isinstance(case_name, str):
            case_name = case_id

        rep_range = [int(reps[0]["repair_no"]), int(reps[-1]["repair_no"])] if reps else None
        target_reps = [{"rep_no": int(r["repair_no"]), "status": r["status"]} for r in reps]

        c_items.append(
            {
                "benchmark_version": "v1",
                "task": "C_evidence_qa",
                "item_id": f"{case_id}_reps_status_all",
                "case_id": case_id,
                "seriec": seriec,
                "source": {
                    "case_index": case_index,
                    "pdf_file": c.get("pdf_file"),
                    "rep_range": rep_range,
                    "note": "status_inference_per_reparation_all_reps_text_only",
                },
                "target": {"answer_json": {"reparations": target_reps}, "citations": []},
                "input": {
                    "mode": "reparations-provided",
                    "case": {"case_id": case_id, "seriec": seriec, "case_name": case_name},
                    "question": (
                        f"Caso: {case_name}. Com base nas reparações abaixo, qual é o status de cada medida de reparação? "
                        "Responda em JSON."
                    ),
                    "instruction": (
                        "Com base nas reparações abaixo, informe o status de cumprimento de cada medida. "
                        "Status deve ser exatamente: Cumprida | Pendente de Cumprimento | Parcialmente Cumprida | Descumprida."
                    ),
                    "context": {"reparations_text": build_reparations_text_without_status(reps)},
                    "required_format": {
                        "answer_json": {"reparations": '[{rep_no:int, status:one_of_4}]'},
                        "citations": "string (opcional)",
                        "uncertain": "boolean",
                        "notes": "string",
                    },
                },
            }
        )

    return c_items


def renumber(items: list[dict[str, Any]]) -> None:
    for i, it in enumerate(items, start=1):
        it["benchmark_item_no"] = i
        it["benchmark_item_id"] = f"v1_{i:03d}"


def main() -> None:
    items = read_jsonl("benchmark/v1/items_closed_book.jsonl")

    # Replace existing A and B items with case-level variants.
    non_ab = [it for it in items if it.get("task") not in {"A_articles", "B_reparations"}]
    a_items = build_full_a_items()
    b_items = build_full_b_items(items)

    # Keep order: A, C, then B (so the dataset is predictable).
    c_items = build_full_c_status_items()
    other = [it for it in non_ab if it.get("task") != "C_evidence_qa"]

    out = a_items + c_items + other + b_items
    renumber(out)
    write_jsonl("benchmark/v1/items_closed_book.jsonl", out)
    print("Wrote benchmark/v1/items_closed_book.jsonl items=", len(out))


if __name__ == "__main__":
    main()
