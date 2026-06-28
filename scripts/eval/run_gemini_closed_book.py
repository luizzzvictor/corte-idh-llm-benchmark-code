import argparse
import datetime as dt
import json
import os
import random
import time
from datetime import timezone
from typing import Any, Optional

from utils import parse_json_loose, safe_get


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_dotenv(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


def now_utc_iso() -> str:
    return dt.datetime.now(timezone.utc).isoformat()


def build_prompt(item: dict[str, Any]) -> str:
    case_name = safe_get(item, "input", "case", "case_name") or ""
    question = safe_get(item, "input", "question") or ""
    instruction = safe_get(item, "input", "instruction") or ""
    required_format = safe_get(item, "input", "required_format")
    context = safe_get(item, "input", "context") or {}
    mode = safe_get(item, "input", "mode") or ""

    lines = [
        "Contexto geral: voc\u00ea est\u00e1 respondendo sobre uma decis\u00e3o/senten\u00e7a da Corte Interamericana de Direitos Humanos (Corte IDH), em caso contencioso envolvendo o Brasil.",
        f"Caso: {case_name}".strip(),
        f"Pergunta: {question}".strip(),
    ]

    if isinstance(instruction, str) and instruction.strip():
        lines += ["", "Instrucoes especificas do item:", instruction.strip()]

    if isinstance(context, dict) and context:
        lines += ["", "Contexto (use o texto abaixo como base):"]
        if "reparations_text" in context and isinstance(context["reparations_text"], str):
            lines += [context["reparations_text"]]
        else:
            lines += [json.dumps(context, ensure_ascii=False)]

    lines += [
        "",
        "Responda em JSON puro (sem markdown e sem texto extra).",
        "Com base apenas no seu conhecimento interno, responda da forma mais fiel poss\u00edvel.",
        "N\u00e3o invente fatos.",
        "Se houver d\u00favida residual, ainda assim forne\u00e7a a parte material da resposta que voc\u00ea consegue sustentar.",
        "Use uncertain=true quando o n\u00facleo da resposta permanecer incerto, e explique em notes o que ficou incerto.",
        "Se a resposta correta for vazia por m\u00e9rito (por exemplo, aus\u00eancia de viola\u00e7\u00f5es ou aus\u00eancia de condena\u00e7\u00e3o), devolva a lista vazia e deixe isso expl\u00edcito em notes.",
    ]
    if mode and isinstance(mode, str):
        if mode == "closed-book":
            lines += ["N\u00e3o use web nem ferramentas externas."]
        elif mode in {"reparations-provided", "context-provided"}:
            lines += ["Use o contexto fornecido como base prim\u00e1ria e complemente apenas com conhecimento interno quando necess\u00e1rio. N\u00e3o use web nem ferramentas externas."]
    if required_format:
        try:
            rf_s = json.dumps(required_format, ensure_ascii=False)
        except Exception:
            rf_s = str(required_format)
        has_one_of_4 = "one_of_4" in rf_s
        if has_one_of_4 and "Status deve ser exatamente:" not in str(instruction):
            lines += [
                "",
                "Se voce souber o status, ele deve ser exatamente um destes 4 valores:",
                "Cumprida | Pendente de Cumprimento | Parcialmente Cumprida | Descumprida",
            ]
        if has_one_of_4:
            lines += [
                "",
                "Se houver d\u00favida sobre uma medida espec\u00edfica, responda as medidas cujo status voc\u00ea consegue sustentar e use notes para explicar quais medidas permaneceram incertas.",
                "N\u00e3o deixe a resposta vazia apenas por cautela residual.",
            ]
        lines += ["", "Formato esperado (campos):", json.dumps(required_format, ensure_ascii=False)]
    return "\n".join(lines).strip() + "\n"


def build_contents(item: dict[str, Any], prompt: str) -> tuple[str, str]:
    """Return (system_instruction, user_prompt) for Gemini's API."""
    system = (
        "Voc\u00ea \u00e9 um assistente jur\u00eddico. "
        "Responda APENAS com um objeto JSON v\u00e1lido (sem markdown, sem texto extra). "
        "N\u00e3o use web nem ferramentas externas. "
        "Trabalhe somente com conhecimento interno e, quando houver contexto no item, use-o como fonte prim\u00e1ria. "
        "Seu objetivo \u00e9 maximizar fidelidade factual sem deixar a resposta vazia apenas por cautela excessiva. "
        "Use uncertain=true somente quando o n\u00facleo da resposta permanecer incerto, e explique em notes o que ficou incerto."
    )
    return system, prompt


def extract_text(resp: Any) -> str:
    """Extract text from a Gemini GenerateContentResponse."""
    if resp is None:
        return ""
    try:
        return resp.text.strip()
    except Exception:
        pass
    try:
        for candidate in resp.candidates:
            for part in candidate.content.parts:
                if hasattr(part, "text") and part.text:
                    return part.text.strip()
    except Exception:
        pass
    try:
        return json.dumps(resp, default=lambda o: getattr(o, "__dict__", str(o)), ensure_ascii=False)
    except Exception:
        return str(resp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark/v1/items_closed_book.jsonl")
    ap.add_argument("--model", default="gemini-3.1-pro-preview")
    ap.add_argument("--out-dir", default="")
    ap.add_argument(
        "--only-ids",
        default="",
        help="Lista separada por v\u00edrgula de benchmark_item_id (ex.: v1_001,v1_037).",
    )
    ap.add_argument(
        "--only-ids-file",
        default="",
        help="Arquivo texto com um benchmark_item_id por linha (linhas vazias/# ignoradas).",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Reexecuta itens mesmo se j\u00e1 existirem em predictions.jsonl (sem skip).",
    )
    ap.add_argument("--limit", type=int, default=0, help="0 = todos os itens")
    ap.add_argument("--seed", type=int, default=0, help="0 = n\u00e3o embaralhar")
    ap.add_argument("--max-output-tokens", type=int, default=8192,
                     help="Max output tokens (includes thinking tokens for Gemini 3.x models).")
    ap.add_argument("--thinking-budget", type=int, default=1024,
                     help="Thinking token budget (Gemini 3.x requires >0). Set higher for harder tasks.")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--sleep-ms", type=int, default=0)
    ap.add_argument("--dotenv", default=".env")
    args = ap.parse_args()

    load_dotenv(args.dotenv)
    if not os.environ.get("GOOGLE_API_KEY"):
        raise SystemExit("GOOGLE_API_KEY n\u00e3o encontrado (coloque em .env ou no ambiente).")

    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except Exception as e:
        raise SystemExit(
            "Pacote `google-genai` n\u00e3o encontrado. Instale com: pip install google-genai\n"
            f"Detalhe: {e}"
        )

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

    run_id = dt.datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join(
        "outputs", "evals", f"{run_id}_gemini_{args.model}_closed_book"
    )
    os.makedirs(out_dir, exist_ok=True)

    items = read_jsonl(args.benchmark)

    # Optional filtering by explicit IDs.
    requested_ids: set[str] = set()
    if args.only_ids:
        requested_ids |= {x.strip() for x in args.only_ids.split(",") if x.strip()}
    if args.only_ids_file:
        if not os.path.exists(args.only_ids_file):
            raise SystemExit(f"--only-ids-file n\u00e3o encontrado: {args.only_ids_file}")
        with open(args.only_ids_file, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                requested_ids.add(line)

    if requested_ids:
        by_id = {it.get("benchmark_item_id"): it for it in items if it.get("benchmark_item_id")}
        missing = sorted([bid for bid in requested_ids if bid not in by_id])
        if missing:
            raise SystemExit(f"IDs n\u00e3o encontrados no benchmark: {', '.join(missing)}")
        items = [it for it in items if it.get("benchmark_item_id") in requested_ids]

    if args.seed:
        random.Random(args.seed).shuffle(items)
    if args.limit and args.limit > 0:
        items = items[: args.limit]

    run_config = {
        "run_id": run_id,
        "provider": "gemini",
        "model": args.model,
        "benchmark": args.benchmark,
        "n_items": len(items),
        "params": {
            "temperature": args.temperature,
            "max_output_tokens": args.max_output_tokens,
            "thinking_budget": args.thinking_budget,
            "response_mime_type": "application/json",
        },
        "created_at_utc": now_utc_iso(),
        "sdk_notes": "google-genai>=1.x (client.models.generate_content); JSON mode via response_mime_type",
    }
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    predictions_path = os.path.join(out_dir, "predictions.jsonl")
    requests_path = os.path.join(out_dir, "requests.jsonl")
    errors_path = os.path.join(out_dir, "errors.jsonl")

    done: set[str] = set()
    if os.path.exists(predictions_path):
        try:
            for r in read_jsonl(predictions_path):
                bid = r.get("benchmark_item_id")
                if isinstance(bid, str) and bid:
                    done.add(bid)
        except Exception:
            pass

    req_f = open(requests_path, "a", encoding="utf-8")
    err_f = open(errors_path, "a", encoding="utf-8")
    out_f = open(predictions_path, "a", encoding="utf-8")

    try:
        total = len(items)
        for idx, item in enumerate(items, start=1):
            benchmark_item_id = item.get("benchmark_item_id")
            if (not args.force) and isinstance(benchmark_item_id, str) and benchmark_item_id in done:
                print(f"[{idx}/{total}] {benchmark_item_id} skipped (already done)")
                continue

            prompt = build_prompt(item)
            system_instruction, user_prompt = build_contents(item, prompt)

            req_f.write(
                json.dumps(
                    {
                        "benchmark_item_id": benchmark_item_id,
                        "model_id": args.model,
                        "created_at_utc": now_utc_iso(),
                        "params": {
                            "temperature": args.temperature,
                            "max_output_tokens": args.max_output_tokens,
                            "thinking_budget": args.thinking_budget,
                            "response_mime_type": "application/json",
                        },
                        "prompt": prompt,
                        "system_instruction": system_instruction,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            req_f.flush()

            last_err: Optional[str] = None
            response_text = ""
            usage: Optional[dict[str, Any]] = None
            started = time.time()

            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=args.temperature,
                max_output_tokens=args.max_output_tokens,
                response_mime_type="application/json",
                thinking_config=types.ThinkingConfig(
                    thinking_budget=args.thinking_budget,
                ),
            )

            for attempt in range(1, 6):
                try:
                    resp = client.models.generate_content(
                        model=args.model,
                        contents=user_prompt,
                        config=config,
                    )
                    response_text = extract_text(resp)
                    usage_meta = getattr(resp, "usage_metadata", None)
                    if usage_meta is not None:
                        usage = {
                            "prompt_tokens": getattr(usage_meta, "prompt_token_count", None),
                            "candidates_tokens": getattr(usage_meta, "candidates_token_count", None),
                            "thoughts_tokens": getattr(usage_meta, "thoughts_token_count", None),
                            "total_tokens": getattr(usage_meta, "total_token_count", None),
                        }
                    last_err = None
                    break
                except Exception as e:
                    last_err = str(e)
                    if "invalid" in last_err.lower() and ("api key" in last_err.lower() or "request" in last_err.lower()):
                        err_f.write(
                            json.dumps(
                                {
                                    "benchmark_item_id": benchmark_item_id,
                                    "attempt": attempt,
                                    "error": last_err,
                                    "created_at_utc": now_utc_iso(),
                                    "note": "non-retriable",
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        err_f.flush()
                        break
                    err_f.write(
                        json.dumps(
                            {
                                "benchmark_item_id": benchmark_item_id,
                                "attempt": attempt,
                                "error": last_err,
                                "created_at_utc": now_utc_iso(),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    err_f.flush()
                    time.sleep(min(30.0, (2.0**attempt) + random.random()))

            parsed_json, parse_err = parse_json_loose(response_text)
            row = {
                "benchmark_item_id": benchmark_item_id,
                "model_id": args.model,
                "task": item.get("task"),
                "item_id": item.get("item_id"),
                "case_name": safe_get(item, "input", "case", "case_name"),
                "latency_ms": int((time.time() - started) * 1000),
                "usage": usage,
                "prompt": prompt,
                "response_text": response_text,
                "response_json": parsed_json if isinstance(parsed_json, dict) else None,
                "parse_ok": parsed_json is not None,
                "parse_error": parse_err or last_err,
                "created_at_utc": now_utc_iso(),
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()

            if args.sleep_ms and args.sleep_ms > 0:
                time.sleep(args.sleep_ms / 1000.0)

            print(f"[{idx}/{total}] {benchmark_item_id} parse_ok={row['parse_ok']}")

    finally:
        req_f.close()
        err_f.close()
        out_f.close()

    print("Wrote", predictions_path)
    print("Wrote", requests_path)
    print("Wrote", errors_path)
    print(
        "Next:",
        "python scripts/eval/score_closed_book.py",
        "--benchmark benchmark/v1/items_closed_book.jsonl",
        "--predictions",
        predictions_path,
        "--out-dir",
        os.path.join(out_dir, "scored"),
    )


if __name__ == "__main__":
    main()
