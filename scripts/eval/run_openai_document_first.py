import argparse
import datetime as dt
import json
import os
import random
import time
from datetime import timezone
from typing import Any

try:
    from document_first_tools import OPENAI_TOOLS, execute_tool
    from utils import parse_json_loose, safe_get
except ModuleNotFoundError:
    from scripts.eval.document_first_tools import OPENAI_TOOLS, execute_tool
    from scripts.eval.utils import parse_json_loose, safe_get


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_dotenv(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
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
    required_format_text = json.dumps(required_format, ensure_ascii=False) if required_format else ""

    guidance = [
        f"Tarefa: {task}",
        f"Caso: {case_name}",
        f"Pergunta: {question}",
    ]
    if isinstance(instruction, str) and instruction.strip():
        guidance += ["", "Instruções específicas do item:", instruction.strip()]
    if isinstance(context, dict) and context:
        guidance += ["", "Contexto fornecido no item:"]
        if isinstance(context.get("reparations_text"), str) and context.get("reparations_text").strip():
            guidance.append(context["reparations_text"].strip())
        else:
            guidance.append(json.dumps(context, ensure_ascii=False))

    guidance += [
        "",
        "Você está em uma condição document-first com acesso apenas a tools locais sobre o corpus do projeto.",
        "Não use web, memória externa ou conhecimento fora das tools disponíveis.",
        "Antes de responder, investigue o caso usando as tools relevantes.",
        "Sempre comece por `get_case_metadata`.",
        "Para `A_articles`, use `get_case_violations` como fonte principal, `get_cadh_article_labels` para rotular artigos e `open_paragraph_window` quando quiser abrir o contexto da faixa de parágrafos indicada.",
        "Para `B_reparations` e `C_evidence_qa`, use `get_reparations_for_case` como fonte principal e complemente com parágrafos quando isso ajudar a explicar a resposta.",
        "Considere resultados de busca FTS apenas como sinal inicial. Para usar parágrafos como evidência, abra o contexto com `open_paragraph_window`.",
        "Responda APENAS com um objeto JSON válido, sem markdown e sem texto extra.",
        "Inclua um campo `citations` como lista curta de objetos. Quando citar parágrafos, use pelo menos `case_name`, `paragraph` e `note`. Quando citar reparações estruturadas, use `case_name`, `rep_no` e `note`. Quando citar violações agregadas, use `case_name`, `declaration_no` e `note`.",
        "Use `uncertain=true` apenas quando o núcleo da resposta permanecer incerto mesmo após usar as tools.",
        "Se a resposta correta for vazia por mérito, devolva a lista vazia e explique isso em `notes`.",
    ]
    if mode == "reparations-provided":
        guidance += [
            "Para `C_evidence_qa`, preserve exatamente a numeração das reparações fornecidas no item em `rep_no`.",
            "Não troque a numeração do item pela numeração original da sentença.",
        ]
    elif task == "B_reparations":
        guidance += [
            "Para `B_reparations`, use `rep_no` sequencial começando em 1, seguindo a enumeração estruturada retornada por `get_reparations_for_case`.",
        ]
    if required_format_text:
        guidance += ["", "Formato esperado (campos principais):", required_format_text]
    return "\n".join(guidance).strip() + "\n"


def parse_only_ids(items: list[dict[str, Any]], only_ids: str, only_ids_file: str) -> list[dict[str, Any]]:
    requested_ids: set[str] = set()
    if only_ids:
        requested_ids |= {value.strip() for value in only_ids.split(",") if value.strip()}
    if only_ids_file:
        if not os.path.exists(only_ids_file):
            raise SystemExit(f"--only-ids-file não encontrado: {only_ids_file}")
        with open(only_ids_file, "r", encoding="utf-8") as handle:
            for raw in handle:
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


def collect_function_calls(resp: Any) -> list[Any]:
    calls: list[Any] = []
    for item in getattr(resp, "output", None) or []:
        if getattr(item, "type", None) == "function_call":
            calls.append(item)
    return calls


def usage_to_dict(resp: Any) -> dict[str, Any]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {}
    if hasattr(usage, "to_dict"):
        return usage.to_dict()
    if isinstance(usage, dict):
        return usage
    return {}


def add_usage(total: dict[str, Any], inc: dict[str, Any]) -> dict[str, Any]:
    for key in ["input_tokens", "output_tokens", "total_tokens"]:
        value = inc.get(key)
        if isinstance(value, int):
            total[key] = int(total.get(key) or 0) + value
    return total


def build_local_citations(tool_trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in tool_trace:
        name = row.get("tool_name")
        output = row.get("output") or {}
        if name == "get_case_violations" and output.get("ok"):
            for declaration in output.get("declarations") or []:
                declaration_no = declaration.get("declaration_no")
                key = f"{output.get('case_name')}|decl|{declaration_no}"
                if key in seen:
                    continue
                seen.add(key)
                note_bits = []
                if declaration.get("violations_cadh"):
                    note_bits.append(f"Artigos: {', '.join(str(v) for v in declaration.get('violations_cadh') or [])}")
                if declaration.get("para_refs"):
                    note_bits.append(f"Faixa: {declaration.get('para_refs')}")
                citations.append(
                    {
                        "source": "case_violations_metadata",
                        "case_name": output.get("case_name"),
                        "declaration_no": declaration_no,
                        "note": " | ".join(note_bits) or "Declaração estruturada de violações no corpus local.",
                    }
                )
                if len(citations) >= 5:
                    return citations
        if name == "open_paragraph_window" and output.get("ok"):
            for para in output.get("window") or []:
                case_name = para.get("citation", "").split(", §")[0] or output.get("case_name")
                paragraph = para.get("paragraph")
                key = f"{case_name}|{paragraph}"
                if key in seen:
                    continue
                seen.add(key)
                citations.append(
                    {
                        "source": "corpus_paragraph",
                        "case_name": case_name,
                        "paragraph": paragraph,
                        "note": "Parágrafo aberto via tool local document-first.",
                    }
                )
                if len(citations) >= 5:
                    return citations
        if name == "get_reparations_for_case" and output.get("ok"):
            for rep in output.get("reparations") or []:
                key = f"{output.get('case_name')}|rep|{rep.get('rep_no')}"
                if key in seen:
                    continue
                seen.add(key)
                citations.append(
                    {
                        "source": "reparations_dataset",
                        "case_name": output.get("case_name"),
                        "rep_no": rep.get("rep_no"),
                        "note": f"Status estruturado no dataset local: {rep.get('status')}.",
                    }
                )
                if len(citations) >= 5:
                    return citations
    return citations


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
    ap.add_argument("--sleep-ms", type=int, default=0)
    ap.add_argument("--max-tool-rounds", type=int, default=12)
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
    out_dir = args.out_dir or os.path.join("outputs", "evals", f"{run_id}_openai_{args.model}_document_first")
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
        "condition": "document_first",
        "n_items": len(items),
        "params": {
            "temperature": args.temperature,
            "max_output_tokens": args.max_output_tokens,
            "max_tool_rounds": args.max_tool_rounds,
            "tools": [tool["name"] for tool in OPENAI_TOOLS],
        },
        "created_at_utc": now_utc_iso(),
        "sdk_notes": "openai==1.x (responses API); local function tools over corpus/FTS/reparacoes; no web access",
    }
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump(run_config, handle, ensure_ascii=False, indent=2)

    predictions_path = os.path.join(out_dir, "predictions.jsonl")
    requests_path = os.path.join(out_dir, "requests.jsonl")
    errors_path = os.path.join(out_dir, "errors.jsonl")
    traces_path = os.path.join(out_dir, "tool_traces.jsonl")
    retrieval_path = os.path.join(out_dir, "retrieval_hits.jsonl")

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
    retrieval_f = open(retrieval_path, "a", encoding="utf-8")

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
            request_input = [
                {
                    "role": "system",
                    "content": "Você é um assistente jurídico document-first. Use somente as tools locais do corpus. Responda apenas com JSON válido, sem markdown e sem texto extra.",
                },
                {"role": "user", "content": prompt},
            ]
            request_payload = {
                "model": args.model,
                "input": request_input,
                "tools": OPENAI_TOOLS,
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
            error_message = None
            response_text = ""
            parsed_json: Any = None
            parse_error = None
            tool_trace: list[dict[str, Any]] = []
            retrieval_hits: list[dict[str, Any]] = []
            usage_totals: dict[str, Any] = {}

            try:
                response = client.responses.create(**request_payload)
                usage_totals = add_usage(usage_totals, usage_to_dict(response))
                for _ in range(args.max_tool_rounds):
                    function_calls = collect_function_calls(response)
                    if not function_calls:
                        break
                    tool_outputs = []
                    for call in function_calls:
                        name = getattr(call, "name", "")
                        raw_args = getattr(call, "arguments", "") or "{}"
                        try:
                            arguments = json.loads(raw_args)
                        except Exception:
                            arguments = {}
                        output = execute_tool(name, arguments)
                        trace_row = {
                            "benchmark_item_id": benchmark_item_id,
                            "tool_name": name,
                            "arguments": arguments,
                            "output": output,
                            "created_at_utc": now_utc_iso(),
                        }
                        tool_trace.append(trace_row)
                        trace_f.write(json.dumps(trace_row, ensure_ascii=False) + "\n")
                        trace_f.flush()
                        if name == "search_paragraphs" and output.get("ok"):
                            retrieval_hits.append(
                                {
                                    "benchmark_item_id": benchmark_item_id,
                                    "query": output.get("query"),
                                    "case_filter": output.get("case_filter"),
                                    "hits": output.get("hits") or [],
                                }
                            )
                        tool_outputs.append(
                            {
                                "type": "function_call_output",
                                "call_id": getattr(call, "call_id"),
                                "output": json.dumps(output, ensure_ascii=False),
                            }
                        )
                    response = client.responses.create(
                        model=args.model,
                        previous_response_id=response.id,
                        input=tool_outputs,
                        tools=OPENAI_TOOLS,
                        temperature=args.temperature,
                        max_output_tokens=args.max_output_tokens,
                    )
                    usage_totals = add_usage(usage_totals, usage_to_dict(response))

                response_text = extract_response_text(response)
                parsed_json, parse_error = parse_json_loose(response_text)
                if isinstance(parsed_json, dict):
                    parsed_json.setdefault(
                        "tool_trace",
                        {"tool_calls": len(tool_trace), "retrieval_queries": len(retrieval_hits)},
                    )
                    citations = parsed_json.get("citations")
                    if not isinstance(citations, list) or not citations:
                        parsed_json["citations"] = build_local_citations(tool_trace)
                elapsed_ms = int((time.time() - started) * 1000)
            except Exception as exc:
                elapsed_ms = int((time.time() - started) * 1000)
                error_message = f"{type(exc).__name__}: {exc}"
                err_f.write(
                    json.dumps(
                        {
                            "benchmark_item_id": benchmark_item_id,
                            "created_at_utc": now_utc_iso(),
                            "latency_ms": elapsed_ms,
                            "error": error_message,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                err_f.flush()

            for row in retrieval_hits:
                retrieval_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            retrieval_f.flush()

            prediction_row = {
                "benchmark_item_id": benchmark_item_id,
                "provider": "openai",
                "model": args.model,
                "created_at_utc": now_utc_iso(),
                "latency_ms": elapsed_ms,
                "response_text": response_text,
                "response_json": parsed_json,
                "parse_ok": parse_error is None and parsed_json is not None,
                "parse_error": parse_error,
                "error": error_message,
                "usage": usage_totals,
                "tool_trace": {
                    "tool_calls": len(tool_trace),
                    "retrieval_queries": len(retrieval_hits),
                },
            }
            pred_f.write(json.dumps(prediction_row, ensure_ascii=False) + "\n")
            pred_f.flush()
            done.add(benchmark_item_id)

            if args.sleep_ms > 0:
                time.sleep(args.sleep_ms / 1000.0)
    finally:
        req_f.close()
        err_f.close()
        pred_f.close()
        trace_f.close()
        retrieval_f.close()


if __name__ == "__main__":
    main()
