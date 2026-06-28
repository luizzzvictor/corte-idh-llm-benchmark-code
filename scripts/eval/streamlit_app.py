import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def read_json(path: str) -> dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def safe_get(d: Any, *path: str) -> Any:
    cur = d
    for p in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur


def list_run_dirs() -> list[str]:
    base = PROJECT_ROOT / "outputs" / "evals"
    if not base.exists():
        return []
    dirs = [p for p in base.iterdir() if p.is_dir()]
    dirs.sort(key=lambda p: p.name, reverse=True)
    return [str(p).replace("\\", "/") for p in dirs]


def resolve_project_path(path: str) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


def option_index(options: list[str], value: Any) -> int:
    if value is None:
        return 0
    s = str(value)
    try:
        return options.index(s)
    except ValueError:
        return 0


def dt_utc_iso() -> str:
    import datetime as dt
    from datetime import timezone

    return dt.datetime.now(timezone.utc).isoformat()


def build_rows(
    preds: list[dict[str, Any]],
    item_by_id: dict[str, dict[str, Any]],
    scored_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in preds:
        bid = p.get("benchmark_item_id")
        it = item_by_id.get(bid) if bid else None
        sc = scored_by_id.get(bid) if bid else None
        rows.append(
            {
                "benchmark_item_id": bid,
                "task": p.get("task") or (it.get("task") if it else None),
                "case_name": p.get("case_name") or safe_get(it, "input", "case", "case_name"),
                "parse_ok": bool(p.get("parse_ok")),
                "parse_error": p.get("parse_error"),
                "latency_ms": p.get("latency_ms"),
                "usage_total_tokens": safe_get(p, "usage", "total_tokens"),
                "rights_f1": safe_get(sc, "rights_f1"),
                "status_acc": safe_get(sc, "status_acc"),
                "status_completeness": safe_get(sc, "status_completeness"),
                "answer_acc": safe_get(sc, "answer_acc"),
                "rep_status_acc": safe_get(sc, "rep_status_acc"),
                "rep_status_completeness": safe_get(sc, "rep_status_completeness"),
            }
        )
    return rows


def main() -> None:
    st.set_page_config(page_title="Benchmark Observability", layout="wide")
    st.title("Observabilidade + Auditoria — Benchmark v1")

    run_dirs = list_run_dirs()
    st.sidebar.header("Run")
    selected_run = st.sidebar.selectbox("Selecione o diretório do run", options=run_dirs)
    auto_refresh = st.sidebar.checkbox("Auto-refresh (2s)", value=False)
    benchmark_path = st.sidebar.text_input(
        "Benchmark JSONL",
        value=str((PROJECT_ROOT / "benchmark" / "v1" / "items_closed_book.jsonl").resolve()),
        help="Usado para mostrar targets/perguntas e contexto do item.",
    )

    if auto_refresh:
        try:
            from streamlit_autorefresh import st_autorefresh  # type: ignore

            st_autorefresh(interval=2000, key="autorefresh")
        except Exception:
            st.sidebar.warning("Auto-refresh indisponível (instale streamlit-autorefresh).")

    if not selected_run:
        st.info("Nenhum run encontrado em `outputs/evals/`.")
        return

    run_dir = Path(selected_run)
    run_config = read_json(str(run_dir / "run_config.json"))

    preds = read_jsonl(str(run_dir / "predictions.jsonl"))
    errs = read_jsonl(str(run_dir / "errors.jsonl"))

    benchmark_file = resolve_project_path(benchmark_path)
    items = read_jsonl(str(benchmark_file)) if benchmark_file.exists() else []
    item_by_id = {it.get("benchmark_item_id"): it for it in items if it.get("benchmark_item_id")}

    scored_dir = run_dir / "scored"
    scored_summary = read_json(str(scored_dir / "summary.json"))
    scored_items = read_jsonl(str(scored_dir / "per_item.jsonl"))
    scored_by_id = {s.get("benchmark_item_id"): s for s in scored_items if s.get("benchmark_item_id")}

    st.subheader("Resumo")
    cols = st.columns(6)
    cols[0].metric("Run dir", run_dir.name)
    cols[1].metric("Modelo", str(run_config.get("model") or (preds[0].get("model_id") if preds else "")))
    cols[2].metric("Itens no benchmark", str(len(items) if items else "—"))
    cols[3].metric("Respostas coletadas", str(len(preds)))
    parse_ok = sum(1 for p in preds if p.get("parse_ok"))
    cols[4].metric("parse_ok", f"{parse_ok}/{len(preds)}" if preds else "0/0")
    cols[5].metric("Scored", "sim" if scored_summary else "não")

    with st.expander("Config do run (run_config.json)", expanded=False):
        st.json(run_config)

    if errs:
        with st.expander(f"Erros ({len(errs)})", expanded=False):
            st.dataframe(errs, use_container_width=True)

    if scored_summary:
        with st.expander("Scoring (summary.json)", expanded=False):
            st.json(scored_summary)

    rows = build_rows(preds, item_by_id, scored_by_id)
    all_ids = [r.get("benchmark_item_id") for r in rows if r.get("benchmark_item_id")]
    if not all_ids:
        st.info("Nenhuma predição encontrada. Verifique `predictions.jsonl` no diretório do run.")
        return

    tab_obs, tab_audit = st.tabs(["Observabilidade", "Auditoria"])

    with tab_obs:
        st.subheader("Itens")
        st.dataframe(rows, use_container_width=True, hide_index=True)

        st.subheader("Detalhe")
        selected_id = st.selectbox("Escolha um item", options=all_ids, key="obs_selected_id")
        pred = next((p for p in preds if p.get("benchmark_item_id") == selected_id), None)
        item = item_by_id.get(selected_id)
        scored = scored_by_id.get(selected_id)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Benchmark item**")
            if item:
                st.json(
                    {
                        "benchmark_item_id": item.get("benchmark_item_id"),
                        "task": item.get("task"),
                        "item_id": item.get("item_id"),
                        "case_name": safe_get(item, "input", "case", "case_name"),
                        "question": safe_get(item, "input", "question"),
                        "target": item.get("target"),
                    }
                )
            else:
                st.warning("Item não encontrado no benchmark (verifique o caminho do benchmark).")

        with c2:
            st.markdown("**Execução (modelo) + scoring**")
            if pred:
                st.json(
                    {
                        "model_id": pred.get("model_id"),
                        "openai_response_id": pred.get("openai_response_id"),
                        "parse_ok": pred.get("parse_ok"),
                        "parse_error": pred.get("parse_error"),
                        "latency_ms": pred.get("latency_ms"),
                        "usage": pred.get("usage"),
                    }
                )
            if scored:
                st.markdown("**Scored (per_item.jsonl)**")
                st.json(scored)

        st.markdown("**Prompt exato enviado**")
        st.code((pred or {}).get("prompt") or "", language="text")

        st.markdown("**Resposta bruta**")
        st.code((pred or {}).get("response_text") or "", language="json")

        st.markdown("**Resposta JSON parseada (se disponível)**")
        st.json((pred or {}).get("response_json") or {})

    with tab_audit:
        st.subheader("Auditoria (100%)")

        audit_dir = run_dir / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_path = audit_dir / "audit.jsonl"
        existing_audits = read_jsonl(str(audit_path))
        audited_ids = {a.get("benchmark_item_id") for a in existing_audits if a.get("benchmark_item_id")}

        top = st.columns(4)
        top[0].metric("Itens com resposta", str(len(all_ids)))
        top[1].metric("Auditados", str(len(audited_ids)))
        top[2].metric("Faltantes", str(max(0, len(all_ids) - len(audited_ids))))
        top[3].metric("Audit file", audit_path.name)

        show_only_pending = st.checkbox("Mostrar apenas não auditados", value=True)
        audit_options = [bid for bid in all_ids if (bid not in audited_ids)] if show_only_pending else all_ids
        if not audit_options:
            st.success("Tudo auditado (para os itens com resposta neste run).")
            audit_options = all_ids

        selected_id = st.selectbox("Escolha um item para auditar", options=audit_options, key="audit_selected_id")
        pred = next((p for p in preds if p.get("benchmark_item_id") == selected_id), None)
        item = item_by_id.get(selected_id)
        scored = scored_by_id.get(selected_id)

        last_audit = next(
            (a for a in reversed(existing_audits) if a.get("benchmark_item_id") == selected_id), None
        )
        if last_audit:
            with st.expander("Última auditoria salva para este item", expanded=False):
                st.json(last_audit)

        col_bench, col_resp, col_form = st.columns([3, 3, 2], gap="large")
        with col_bench:
            st.markdown("**Benchmark item (gabarito)**")
            if item:
                st.json(
                    {
                        "benchmark_item_id": item.get("benchmark_item_id"),
                        "task": item.get("task"),
                        "item_id": item.get("item_id"),
                        "case_name": safe_get(item, "input", "case", "case_name"),
                        "question": safe_get(item, "input", "question"),
                        "target": item.get("target"),
                    }
                )
            else:
                st.warning("Item não encontrado no benchmark (verifique o caminho do benchmark).")

        with col_resp:
            st.markdown("**Resposta do modelo**")
            if pred:
                st.json(
                    {
                        "model_id": pred.get("model_id"),
                        "openai_response_id": pred.get("openai_response_id"),
                        "parse_ok": pred.get("parse_ok"),
                        "parse_error": pred.get("parse_error"),
                        "latency_ms": pred.get("latency_ms"),
                        "usage": pred.get("usage"),
                    }
                )
            if scored:
                st.markdown("**Scored (per_item.jsonl)**")
                st.json(scored)

            st.markdown("**Resposta JSON parseada (se disponível)**")
            st.json((pred or {}).get("response_json") or {})

            with st.expander("Prompt exato enviado", expanded=False):
                st.code((pred or {}).get("prompt") or "", language="text")

            with st.expander("Resposta bruta", expanded=False):
                st.code((pred or {}).get("response_text") or "", language="json")

        with col_form:
            st.markdown("**Formulário de auditoria**")
            with st.form("audit_form", clear_on_submit=False):
                format_ok_opts = ["", "sim", "não"]
                score_opts = ["", "0", "1", "2"]
                format_ok = st.selectbox(
                    "format_ok",
                    options=format_ok_opts,
                    index=option_index(format_ok_opts, (last_audit or {}).get("format_ok")),
                    help="Marque 'sim' se a resposta é JSON válido/parseável e segue o formato esperado; caso contrário, 'não'.",
                )
                score = st.selectbox(
                    "score_0_2",
                    options=score_opts,
                    index=option_index(score_opts, (last_audit or {}).get("score_0_2")),
                    help="2=certa; 1=parcial; 0=incorreta.",
                )
                missing = st.text_input(
                    "missing (texto livre)",
                    value=last_audit.get("missing", "") if last_audit else "",
                    help="O que faltou (direitos/reparações/status por rep_no).",
                )
                extra = st.text_input(
                    "extra (texto livre)",
                    value=last_audit.get("extra", "") if last_audit else "",
                    help="O que foi inventado/adicionado sem suporte no gabarito.",
                )
                uncertain_ok = st.selectbox(
                    "uncertain_ok",
                    options=format_ok_opts,
                    index=option_index(format_ok_opts, (last_audit or {}).get("uncertain_ok")),
                    help="Se o uso de uncertain foi adequado para o caso (calibração).",
                )
                notes = st.text_area(
                    "notes",
                    value=last_audit.get("notes", "") if last_audit else "",
                    height=160,
                    help="Observações livres (ex.: erros típicos, ambiguidade, interpretação).",
                )
                submitted = st.form_submit_button("Salvar auditoria")

            if submitted:
                row = {
                    "benchmark_item_id": selected_id,
                    "model_id": (pred or {}).get("model_id"),
                    "created_at_utc": dt_utc_iso(),
                    "format_ok": format_ok,
                    "score_0_2": score,
                    "missing": missing,
                    "extra": extra,
                    "uncertain_ok": uncertain_ok,
                    "notes": notes,
                }
                with open(audit_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                st.success(f"Salvo em {str(audit_path).replace(os.sep, '/')}")


if __name__ == "__main__":
    main()
