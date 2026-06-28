import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Optional

from utils import normalize_sim_nao, normalize_text, parse_json_loose, safe_get, to_set


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_cadh_titles(path: str) -> dict[str, str]:
    if not os.path.exists(path):
        return {}
    raw = json.load(open(path, "r", encoding="utf-8"))
    out: dict[str, str] = {}
    for r in raw.get("articles", []):
        try:
            out[str(int(r["article"]))] = r["title"]
        except Exception:
            continue
    return out


def article_base(s: Any) -> Optional[str]:
    if s is None:
        return None
    t = str(s).strip()
    num = ""
    for ch in t:
        if ch.isdigit():
            num += ch
        elif ch == ".":
            break
        elif num:
            break
    return num or None


def titles_from_articles(article_list: Any, cadh_titles: dict[str, str]) -> list[str]:
    titles = []
    if not isinstance(article_list, list):
        return titles
    for a in article_list:
        base = article_base(a)
        if not base:
            continue
        title = cadh_titles.get(base)
        if title:
            titles.append(title)
    # de-dup while keeping stable order
    seen = set()
    out = []
    for t in titles:
        nt = normalize_text(t)
        if nt and nt not in seen:
            seen.add(nt)
            out.append(t)
    return out


@dataclass
class SetScore:
    precision: float
    recall: float
    f1: float
    exact_match: bool


def score_sets(pred: set[str], gold: set[str]) -> SetScore:
    if not pred and not gold:
        return SetScore(precision=1.0, recall=1.0, f1=1.0, exact_match=True)
    if not pred and gold:
        return SetScore(precision=0.0, recall=0.0, f1=0.0, exact_match=False)
    if pred and not gold:
        return SetScore(precision=0.0, recall=0.0, f1=0.0, exact_match=False)
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return SetScore(precision=precision, recall=recall, f1=f1, exact_match=(pred == gold))

def normalize_counts_obj(obj: Any) -> dict[str, int]:
    if not isinstance(obj, dict):
        return {}
    out: dict[str, int] = {}
    for k, v in obj.items():
        kk = normalize_text(k)
        if not kk:
            continue
        try:
            vv = int(v)
        except Exception:
            try:
                vv = int(str(v).strip())
            except Exception:
                continue
        out[kk] = vv
    return out

def score_counts(pred: dict[str, int], gold: dict[str, int]) -> tuple[bool, int]:
    keys = set(gold.keys()) | set(pred.keys())
    l1 = 0
    for k in keys:
        l1 += abs(int(pred.get(k, 0)) - int(gold.get(k, 0)))
    return (pred == gold), l1

def normalize_status(s: Any) -> str:
    t = normalize_text(s)
    if not t:
        return ""
    # keep key words to reduce accent/spacing noise
    if "descumpr" in t:
        return "Descumprida"
    if "cumprida" in t and "parcial" not in t:
        return "Cumprida"
    if "pendente" in t:
        return "Pendente de Cumprimento"
    if "parcial" in t:
        return "Parcialmente Cumprida"
    return str(s).strip()

def score_rep_status_list(pred_list: Any, gold_list: Any) -> tuple[float, float, dict[int, str], dict[int, str]]:
    gold_by_no: dict[int, str] = {}
    pred_by_no: dict[int, str] = {}
    if isinstance(gold_list, list):
        for r in gold_list:
            if isinstance(r, dict) and r.get("rep_no") is not None:
                gold_by_no[int(r["rep_no"])] = normalize_status(r.get("status"))
    if isinstance(pred_list, list):
        for r in pred_list:
            if isinstance(r, dict) and r.get("rep_no") is not None:
                pred_by_no[int(r["rep_no"])] = normalize_status(r.get("status"))
    total = len(gold_by_no)
    if total == 0:
        return 1.0, 1.0, gold_by_no, pred_by_no
    correct = 0
    seen = 0
    for rep_no, gold_status in gold_by_no.items():
        if rep_no in pred_by_no:
            seen += 1
            if pred_by_no.get(rep_no) == gold_status:
                correct += 1
    acc = correct / total
    completeness = seen / total
    return acc, completeness, gold_by_no, pred_by_no


def parse_prediction_row(row: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str], str]:
    response_json = row.get("response_json")
    if isinstance(response_json, dict):
        return response_json, None, "dict"

    response_text = row.get("response_text") or row.get("text") or ""
    parsed, err = parse_json_loose(response_text) if isinstance(response_text, str) else (None, "no_text")
    if isinstance(parsed, dict):
        return parsed, None, "parsed"
    return None, (err or "parse_failed"), "failed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark/v1/items_closed_book.jsonl")
    ap.add_argument("--predictions", required=True, help="JSONL with benchmark_item_id + response_text or response_json")
    ap.add_argument("--cadh-map", default="corpus/metadata/cadh_articles.json")
    ap.add_argument("--out-dir", default="outputs/evals/closed_book")
    args = ap.parse_args()

    items = read_jsonl(args.benchmark)
    preds = read_jsonl(args.predictions)
    cadh_titles = load_cadh_titles(args.cadh_map)

    item_by_id = {it.get("benchmark_item_id"): it for it in items}
    pred_by_id = {p.get("benchmark_item_id"): p for p in preds if p.get("benchmark_item_id")}

    os.makedirs(args.out_dir, exist_ok=True)
    per_item_path = os.path.join(args.out_dir, "per_item.jsonl")
    summary_path = os.path.join(args.out_dir, "summary.json")

    task_totals: dict[str, dict[str, float]] = {}
    task_counts: dict[str, int] = {}

    def add(task: str, key: str, val: float) -> None:
        task_totals.setdefault(task, {})
        task_totals[task][key] = task_totals[task].get(key, 0.0) + val

    with open(per_item_path, "w", encoding="utf-8") as out:
        for bid, it in item_by_id.items():
            task = it.get("task") or "unknown"
            task_counts[task] = task_counts.get(task, 0) + 1

            pr = pred_by_id.get(bid)
            parsed_json = None
            parse_error = None
            parse_mode = None
            if pr is None:
                parse_error = "missing_prediction"
            else:
                parsed_json, parse_error, parse_mode = parse_prediction_row(pr)

            result: dict[str, Any] = {
                "benchmark_item_id": bid,
                "task": task,
                "item_id": it.get("item_id"),
                "case_name": safe_get(it, "input", "case", "case_name"),
                "parse_ok": parsed_json is not None,
                "parse_error": parse_error,
                "parse_mode": parse_mode,
            }

            target = it.get("target") or {}

            if task == "A_articles":
                gold_rights = to_set(target.get("violations_rights"))
                pred_rights = set()
                if parsed_json:
                    pred_rights = to_set(parsed_json.get("violations_rights"))
                    if not pred_rights:
                        pred_titles = titles_from_articles(parsed_json.get("violations_cadh") or [], cadh_titles)
                        pred_rights = to_set(pred_titles)
                s = score_sets(pred_rights, gold_rights)
                add(task, "rights_precision", s.precision)
                add(task, "rights_recall", s.recall)
                add(task, "rights_f1", s.f1)
                add(task, "rights_em", 1.0 if s.exact_match else 0.0)
                result.update(
                    {
                        "rights_precision": s.precision,
                        "rights_recall": s.recall,
                        "rights_f1": s.f1,
                        "rights_em": s.exact_match,
                        "gold_rights": sorted(gold_rights),
                        "pred_rights": sorted(pred_rights),
                    }
                )

            elif task == "B_reparations":
                gold_reps = target.get("reparations") or []
                pred_list = []
                if parsed_json:
                    pred_list = parsed_json.get("reparations") or []
                acc, completeness, gold_by_no, pred_by_no = score_rep_status_list(pred_list, gold_reps)
                add(task, "status_acc", acc)
                add(task, "status_completeness", completeness)
                result.update(
                    {
                        "status_acc": acc,
                        "status_completeness": completeness,
                        "gold_rep_status": gold_by_no,
                        "pred_rep_status": pred_by_no,
                    }
                )

            elif task == "C_evidence_qa":
                # Binary answer
                if isinstance(target.get("answer"), str):
                    gold = normalize_sim_nao(target.get("answer"))
                    pred_val = None
                    if parsed_json:
                        pred_val = normalize_sim_nao(parsed_json.get("answer"))
                        if pred_val is None:
                            # allow models to put it inside answer_json or notes
                            pred_val = normalize_sim_nao(parsed_json.get("answer_json"))
                    ok = 1.0 if (gold is not None and pred_val == gold) else 0.0
                    add(task, "answer_acc", ok)
                    result.update({"answer_acc": ok, "gold_answer": gold, "pred_answer": pred_val})
                else:
                    # Structured: score rights if present
                    gold_aj = target.get("answer_json") if isinstance(target.get("answer_json"), dict) else None
                    pred_aj = None
                    if parsed_json and isinstance(parsed_json.get("answer_json"), dict):
                        pred_aj = parsed_json.get("answer_json")
                    if gold_aj and ("violations_rights" in gold_aj):
                        gold_rights = to_set(gold_aj.get("violations_rights"))
                        pred_rights = to_set(pred_aj.get("violations_rights") if pred_aj else None)
                        if not pred_rights and pred_aj:
                            pred_titles = titles_from_articles(pred_aj.get("violations_cadh") or [], cadh_titles)
                            pred_rights = to_set(pred_titles)
                        s = score_sets(pred_rights, gold_rights)
                        add(task, "rights_f1", s.f1)
                        result.update(
                            {
                                "rights_f1": s.f1,
                                "gold_rights": sorted(gold_rights),
                                "pred_rights": sorted(pred_rights),
                            }
                        )
                    if gold_aj and ("counts" in gold_aj):
                        gold_counts = normalize_counts_obj(gold_aj.get("counts"))
                        pred_counts_raw = None
                        if pred_aj and isinstance(pred_aj.get("counts"), dict):
                            pred_counts_raw = pred_aj.get("counts")
                        elif parsed_json and isinstance(parsed_json.get("counts"), dict):
                            pred_counts_raw = parsed_json.get("counts")
                        pred_counts = normalize_counts_obj(pred_counts_raw)
                        em, l1 = score_counts(pred_counts, gold_counts)
                        add(task, "counts_em", 1.0 if em else 0.0)
                        add(task, "counts_l1", float(l1))
                        result.update(
                            {
                                "counts_em": em,
                                "counts_l1": l1,
                                "gold_counts": gold_counts,
                                "pred_counts": pred_counts,
                            }
                        )
                    if gold_aj and ("reparations" in gold_aj):
                        gold_list = gold_aj.get("reparations")
                        pred_list = None
                        if pred_aj and isinstance(pred_aj.get("reparations"), list):
                            pred_list = pred_aj.get("reparations")
                        elif parsed_json and isinstance(parsed_json.get("reparations"), list):
                            pred_list = parsed_json.get("reparations")
                        acc, completeness, gold_by_no, pred_by_no = score_rep_status_list(pred_list, gold_list)
                        add(task, "rep_status_acc", acc)
                        add(task, "rep_status_completeness", completeness)
                        result.update(
                            {
                                "rep_status_acc": acc,
                                "rep_status_completeness": completeness,
                                "gold_rep_status": gold_by_no,
                                "pred_rep_status": pred_by_no,
                            }
                        )

            out.write(json.dumps(result, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {"benchmark": args.benchmark, "predictions": args.predictions, "tasks": {}}
    for task, totals in task_totals.items():
        n = task_counts.get(task, 0) or 1
        summary["tasks"][task] = {k: v / n for k, v in totals.items()}
        summary["tasks"][task]["n_items"] = task_counts.get(task, 0)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Wrote", per_item_path)
    print("Wrote", summary_path)


if __name__ == "__main__":
    main()
