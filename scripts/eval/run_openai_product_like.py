import argparse
import datetime as dt
import json
import os
import random
import time
from datetime import timezone
from typing import Any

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
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def now_utc_iso() -> str:
    return dt.datetime.now(timezone.utc).isoformat()


def build_prompt(item: dict[str, Any]) -> str:
    task = item.get("task") or ""
    case_name = safe_get(item, "input", "case", "case_name") or ""
    question = safe_get(item, "input", "question") or ""
    instruction = safe_get(item, "input", "instruction") or ""
    required_format = safe_get(item, "input", "required_format")
    context = safe_get(item, "input", "context") or {}
    mode = safe_get(item, "input", "mode") or ""

    lines = [
        "Contexto geral: você está respondendo sobre uma decisão/sentença da Corte Interamericana de Direitos Humanos (Corte IDH), em caso contencioso envolvendo o Brasil.",
        f"Caso: {case_name}".strip(),
        f"Pergunta: {question}".strip(),
    ]

    if isinstance(instruction, str) and instruction.strip():
        lines += ["", "Instruções específicas do item:", instruction.strip()]

    if isinstance(context, dict) and context:
        lines += ["", "Contexto fornecido no item (use como base primária quando existir):"]
        if "reparations_text" in context and isinstance(context["reparations_text"], str):
            lines += [context["reparations_text"]]
        else:
            lines += [json.dumps(context, ensure_ascii=False)]

    lines += [
        "",
        "Use browsing/web search para investigar a resposta como um usuário comum faria em um produto de mercado.",
        "Não use nenhum corpus local, metadado interno do repositório, nem conhecimento sobre arquivos deste projeto.",
        "Se o item já fornecer contexto textual, use esse contexto como base primária e a web apenas para complementar ou verificar.",
        "Prefira fontes primárias e oficiais quando existirem, mas responda com base no que conseguir apurar na web.",
        "Responda APENAS com um objeto JSON válido, sem markdown e sem texto extra.",
        "O JSON deve conter os campos da tarefa e pode acrescentar `citations`, `uncertain` e `notes`.",
        "Em `citations`, inclua uma lista curta com objetos contendo pelo menos `url` e `note`.",
        "Se houver dúvida residual, ainda assim forneça a melhor resposta possível e use `uncertain=true` com explicação em `notes`.",
        "Se a resposta correta for vazia por mérito (por exemplo, ausência de violações ou de condenação), devolva a lista vazia e deixe isso explícito em `notes`.",
    ]

    if mode == "reparations-provided":
        lines += [
            "Se a lista de reparações vier enumerada no contexto, preserve EXATAMENTE essa numeração em `rep_no`.",
            "Não substitua a numeração do item pela numeração original dos pontos resolutivos da sentença.",
        ]
    elif task == "B_reparations":
        lines += [
            "Para esta tarefa, liste as medidas de reparação em numeração sequencial começando em `rep_no=1`, seguindo apenas as reparações materiais pedidas pelo item.",
            "NÃO use a numeração original dos pontos resolutivos da sentença em `rep_no`.",
            "NÃO inclua itens meramente instrumentais ou gerais, como: 'a sentença constitui, por si só, uma forma de reparação', dever geral de supervisão da Corte, ou obrigação genérica de apresentar relatório anual, salvo se o próprio item trouxer isso explicitamente como reparação.",
            "Se houver dúvida sobre a faixa exata, priorize as reparações substanciais efetivamente auditáveis: atos, publicações, indenizações, tratamentos, medidas estruturais e obrigações concretas de fazer/não fazer.",
        ]

    if required_format:
        try:
            rf_text = json.dumps(required_format, ensure_ascii=False)
        except Exception:
            rf_text = str(required_format)
        if "one_of_4" in rf_text and "Status deve ser exatamente:" not in str(instruction):
            lines += [
                "",
                "Se você souber o status, ele deve ser exatamente um destes 4 valores:",
                "Cumprida | Pendente de Cumprimento | Parcialmente Cumprida | Descumprida",
            ]
        lines += ["", "Formato esperado (campos principais):", rf_text]

    return "\n".join(lines).strip() + "\n"


def extract_response_text(resp: Any) -> str:
    text = getattr(resp, "output_text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    try:
        output = getattr(resp, "output", None) or []
        for item in output:
            if getattr(item, "type", None) != "message":
                continue
            for chunk in getattr(item, "content", None) or []:
                chunk_text = getattr(chunk, "text", None)
                if isinstance(chunk_text, str) and chunk_text.strip():
                    return chunk_text.strip()
    except Exception:
        pass
    try:
        return json.dumps(resp.to_dict(), ensure_ascii=False)
    except Exception:
        return str(resp)


def collect_web_search_calls(resp: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for item in getattr(resp, "output", None) or []:
        if getattr(item, "type", None) != "web_search_call":
            continue
        try:
            data = item.to_dict()
        except Exception:
            continue
        calls.append(data)
    return calls


def build_citations_from_calls(calls: list[dict[str, Any]]) -> list[dict[str, str]]:
    citations: list[dict[str, str]] = []
    seen: set[str] = set()
    for call in calls:
        action = call.get("action") or {}
        query = action.get("query") or ""
        for source in action.get("sources") or []:
            url = source.get("url")
            if not isinstance(url, str) or not url or url in seen:
                continue
            seen.add(url)
            citations.append({"url": url, "note": f"Fonte recuperada via web search para a consulta: {query}"})
    return citations


def parse_only_ids(items: list[dict[str, Any]], only_ids: str, only_ids_file: str) -> list[dict[str, Any]]:
    requested_ids: set[str] = set()
    if only_ids:
        requested_ids |= {value.strip() for value in only_ids.split(",") if value.strip()}
    if only_ids_file:
        if not os.path.exists(only_ids_file):
            raise SystemExit(f"--only-ids-file não encontrado: {only_ids_file}")
        with open(only_ids_file, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                requested_ids.add(line)
    if not requested_ids:
        return items
    by_id = {item.get("benchmark_item_id"): item for item in items if item.get("benchmark_item_id")}
    missing = sorted([benchmark_item_id for benchmark_item_id in requested_ids if benchmark_item_id not in by_id])
    if missing:
        raise SystemExit(f"IDs não encontrados no benchmark: {', '.join(missing)}")
    return [item for item in items if item.get("benchmark_item_id") in requested_ids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", default="benchmark/v1/items_closed_book.jsonl")
    ap.add_argument("--model", default="gpt-5.2")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--only-ids", default="")
    ap.add_argument("--only-ids-file", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-output-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--search-context-size", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--sleep-ms", type=int, default=0)
    ap.add_argument("--dotenv", default=".env")
    args = ap.parse_args()

    load_dotenv(args.dotenv)
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY não encontrado (coloque em .env ou no ambiente).")

    try:
        from openai import OpenAI  # type: ignore
    except Exception as exc:
        raise SystemExit(f"Pacote `openai` não encontrado. Instale com: pip install openai\nDetalhe: {exc}")

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        organization=os.environ.get("OPENAI_ORG_ID") or None,
        project=os.environ.get("OPENAI_PROJECT_ID") or None,
    )

    run_id = dt.datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join(
        "outputs", "evals", f"{run_id}_openai_{args.model}_product_like"
    )
    os.makedirs(out_dir, exist_ok=True)

    items = read_jsonl(args.benchmark)
    items = parse_only_ids(items, args.only_ids, args.only_ids_file)
    if args.seed:
        random.Random(args.seed).shuffle(items)
    if args.limit and args.limit > 0:
        items = items[: args.limit]

    run_config = {
        "run_id": run_id,
        "provider": "openai",
        "model": args.model,
        "benchmark": args.benchmark,
        "condition": "product_like",
        "n_items": len(items),
        "params": {
            "temperature": args.temperature,
            "max_output_tokens": args.max_output_tokens,
            "search_context_size": args.search_context_size,
            "tools": [{"type": "web_search", "search_context_size": args.search_context_size}],
            "tool_choice": {"type": "web_search"},
            "include": ["web_search_call.action.sources"],
        },
        "created_at_utc": now_utc_iso(),
        "sdk_notes": "openai==1.x (responses API); web_search enabled; JSON instruction only because web_search is incompatible with JSON mode",
    }
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    predictions_path = os.path.join(out_dir, "predictions.jsonl")
    requests_path = os.path.join(out_dir, "requests.jsonl")
    errors_path = os.path.join(out_dir, "errors.jsonl")
    traces_path = os.path.join(out_dir, "tool_traces.jsonl")
    sources_path = os.path.join(out_dir, "sources.jsonl")

    done: set[str] = set()
    if os.path.exists(predictions_path):
        try:
            for row in read_jsonl(predictions_path):
                benchmark_item_id = row.get("benchmark_item_id")
                if isinstance(benchmark_item_id, str) and benchmark_item_id:
                    done.add(benchmark_item_id)
        except Exception:
            pass

    req_f = open(requests_path, "a", encoding="utf-8")
    err_f = open(errors_path, "a", encoding="utf-8")
    pred_f = open(predictions_path, "a", encoding="utf-8")
    trace_f = open(traces_path, "a", encoding="utf-8")
    src_f = open(sources_path, "a", encoding="utf-8")

    try:
        total = len(items)
        for index, item in enumerate(items, start=1):
            benchmark_item_id = item.get("benchmark_item_id")
            if not isinstance(benchmark_item_id, str) or not benchmark_item_id:
                continue
            if benchmark_item_id in done and not args.force:
                print(f"[{index}/{total}] SKIP {benchmark_item_id}")
                continue

            prompt = build_prompt(item)
            request_payload = {
                "model": args.model,
                "instructions": "Você é um assistente jurídico. Use web search. Responda apenas com JSON válido, sem markdown e sem texto extra.",
                "input": prompt,
                "tools": [{"type": "web_search", "search_context_size": args.search_context_size}],
                "tool_choice": {"type": "web_search"},
                "include": ["web_search_call.action.sources"],
                "temperature": args.temperature,
                "max_output_tokens": args.max_output_tokens,
            }
            req_f.write(
                json.dumps(
                    {
                        "benchmark_item_id": benchmark_item_id,
                        "created_at_utc": now_utc_iso(),
                        "request": request_payload,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            req_f.flush()

            print(f"[{index}/{total}] RUN  {benchmark_item_id}")
            started = time.time()
            response_text = ""
            parsed_json: Any = None
            parse_error = None
            error_message = None
            usage: dict[str, Any] = {}
            tool_calls: list[dict[str, Any]] = []
            citations: list[dict[str, str]] = []

            try:
                response = client.responses.create(**request_payload)
                elapsed_ms = int((time.time() - started) * 1000)
                response_text = extract_response_text(response)
                parsed_json, parse_error = parse_json_loose(response_text)
                tool_calls = collect_web_search_calls(response)
                citations = build_citations_from_calls(tool_calls)
                usage_raw = getattr(response, "usage", None)
                if usage_raw is not None:
                    try:
                        usage = usage_raw.to_dict()
                    except Exception:
                        usage = json.loads(json.dumps(usage_raw, default=str))
                if isinstance(parsed_json, dict):
                    parsed_json.setdefault("citations", citations)
                    parsed_json.setdefault(
                        "tool_trace",
                        {
                            "search_used": bool(tool_calls),
                            "n_search_calls": len(tool_calls),
                        },
                    )
                trace_f.write(
                    json.dumps(
                        {
                            "benchmark_item_id": benchmark_item_id,
                            "created_at_utc": now_utc_iso(),
                            "tool_calls": tool_calls,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                trace_f.flush()
                src_f.write(
                    json.dumps(
                        {
                            "benchmark_item_id": benchmark_item_id,
                            "created_at_utc": now_utc_iso(),
                            "sources": citations,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                src_f.flush()
            except Exception as exc:
                elapsed_ms = int((time.time() - started) * 1000)
                error_message = str(exc)
                err_f.write(
                    json.dumps(
                        {
                            "benchmark_item_id": benchmark_item_id,
                            "created_at_utc": now_utc_iso(),
                            "error": error_message,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                err_f.flush()

            if error_message is None and not isinstance(parsed_json, dict):
                parse_error = parse_error or "response_json_not_object"

            pred_f.write(
                json.dumps(
                    {
                        "benchmark_item_id": benchmark_item_id,
                        "provider": "openai",
                        "model": args.model,
                        "created_at_utc": now_utc_iso(),
                        "latency_ms": elapsed_ms,
                        "response_text": response_text,
                        "response_json": parsed_json if isinstance(parsed_json, dict) else None,
                        "parse_ok": isinstance(parsed_json, dict),
                        "parse_error": parse_error,
                        "error": error_message,
                        "usage": usage,
                        "tool_trace": {
                            "search_used": bool(tool_calls),
                            "n_search_calls": len(tool_calls),
                            "sources_count": len(citations),
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            pred_f.flush()

            if args.sleep_ms > 0:
                time.sleep(args.sleep_ms / 1000.0)
    finally:
        req_f.close()
        err_f.close()
        pred_f.close()
        trace_f.close()
        src_f.close()

    print(f"Concluído. Saída em: {out_dir}")


if __name__ == "__main__":
    main()
