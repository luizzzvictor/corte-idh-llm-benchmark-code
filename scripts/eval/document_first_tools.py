import json
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    from utils import normalize_text
except ModuleNotFoundError:
    from scripts.eval.utils import normalize_text


REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_ROOT = REPO_ROOT / "corpus"
DATA_ROOT = REPO_ROOT / "data"
FTS_DB = DATA_ROOT / "corpus.db"
SECTION_SPANS_PATH = CORPUS_ROOT / "metadata" / "section_spans.json"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _normalize_case_key(value: str) -> str:
    text = normalize_text(value)
    text = text.replace(" xukuru ", " xucuru ").replace(" xukuru", " xucuru")
    text = text.replace(" e outros ", " ").replace(" e outros", " ")
    text = text.replace(" e outro ", " ").replace(" e outro", " ")
    text = " ".join(text.split())
    return text


SEARCH_STOPWORDS = {
    "a",
    "ao",
    "aos",
    "as",
    "com",
    "contra",
    "corte",
    "da",
    "das",
    "de",
    "do",
    "dos",
    "e",
    "em",
    "entre",
    "idh",
    "na",
    "nas",
    "no",
    "nos",
    "o",
    "os",
    "para",
    "por",
    "brasil",
    "rio",
    "vs",
}


THEME_HINTS = {
    "saude mental": [
        "psiquiatr",
        "interna",
        "hospital",
        "clinica",
        "contenc",
        "deficien",
        "saude mental",
    ],
    "trabalho forcado escravidao": [
        "trabalho escravo",
        "fazenda",
        "servid",
        "divid",
        "gato",
        "alici",
        "resgate",
        "trabalho forcado",
    ],
    "violencia policial": [
        "policial",
        "operac",
        "favela",
        "confront",
        "execu",
        "auto de resistencia",
    ],
    "execucoes sumarias extrajudiciais ou arbitrarias": [
        "execu",
        "confront",
        "letal",
        "mortes",
        "operac",
    ],
    "violencia sexual": [
        "violencia sexual",
        "sexual",
        "estupro",
        "mulheres",
        "domicilio",
    ],
}

def _query_tokens(value: str) -> list[str]:
    tokens: list[str] = []
    for token in normalize_text(value).split():
        if len(token) < 3:
            continue
        if token in SEARCH_STOPWORDS:
            continue
        if token not in tokens:
            tokens.append(token)
    return tokens


def _theme_hint_score(normalized_query: str, themes: list[str]) -> float:
    if not normalized_query:
        return 0.0
    score = 0.0
    for theme in themes:
        normalized_theme = normalize_text(theme)
        hints = THEME_HINTS.get(normalized_theme, [])
        if not hints:
            continue
        matches = 0
        for hint in hints:
            normalized_hint = normalize_text(hint)
            if normalized_hint and normalized_hint in normalized_query:
                matches += 1
        if matches:
            score += 3.0 + (1.5 * matches)
    return score


@dataclass(frozen=True)
class CaseRecord:
    index: int
    case_name: str
    seriec: int | None
    citation: str
    pdf_file: str
    palavras_chave: str
    violations_cadh: list[str]
    in_relation_to: list[str]
    violations_detail: list[dict[str, Any]]
    violations_evidence: dict[str, Any]


@lru_cache(maxsize=1)
def load_cases() -> list[CaseRecord]:
    data = _read_json(CORPUS_ROOT / "metadata" / "casos.json")
    out: list[CaseRecord] = []
    for raw in data.get("cases") or []:
        out.append(
            CaseRecord(
                index=int(raw.get("index")),
                case_name=str(raw.get("case_name") or ""),
                seriec=int(raw.get("seriec")) if raw.get("seriec") is not None else None,
                citation=str(raw.get("citation") or ""),
                pdf_file=str(raw.get("pdf_file") or ""),
                palavras_chave=str(raw.get("palavras_chave") or ""),
                violations_cadh=[str(v) for v in raw.get("violations_cadh") or []],
                in_relation_to=[str(v) for v in raw.get("in_relation_to") or []],
                violations_detail=[dict(v) for v in raw.get("violations_detail") or []],
                violations_evidence=dict(raw.get("violations_evidence") or {}),
            )
        )
    return out


@lru_cache(maxsize=1)
def load_reparations() -> list[dict[str, Any]]:
    return _read_jsonl(CORPUS_ROOT / "metadata" / "reparacoes.jsonl")


@lru_cache(maxsize=1)
def load_themes_by_case() -> dict[str, list[str]]:
    path = DATA_ROOT / "themes_by_case.json"
    if not path.exists():
        return {}
    data = _read_json(path)
    out: dict[str, list[str]] = {}
    for raw in data.get("cases") or []:
        out[_normalize_case_key(str(raw.get("case_name") or ""))] = [str(v) for v in raw.get("themes") or []]
    return out


@lru_cache(maxsize=1)
def load_cadh_titles() -> dict[int, str]:
    data = _read_json(CORPUS_ROOT / "metadata" / "cadh_articles.json")
    out: dict[int, str] = {}
    for raw in data.get("articles") or []:
        article = raw.get("article")
        title = raw.get("title")
        if article is None or title is None:
            continue
        out[int(article)] = str(title)
    return out


@lru_cache(maxsize=None)
def load_paragraphs(seriec: int) -> list[dict[str, Any]]:
    path = CORPUS_ROOT / "text" / f"seriec_{seriec}" / "paragraphs.jsonl"
    if not path.exists():
        return []
    rows = _read_jsonl(path)
    rows.sort(key=lambda row: int(row.get("paragraph") or 0))
    return rows


@lru_cache(maxsize=None)
def load_section_paragraphs(seriec: int) -> list[dict[str, Any]]:
    path = CORPUS_ROOT / "sections" / f"seriec_{seriec}" / "paragraphs_full.jsonl"
    if not path.exists():
        return []
    rows = _read_jsonl(path)
    rows.sort(key=lambda row: int(row.get("paragraph") or 0))
    return rows


@lru_cache(maxsize=1)
def load_section_spans() -> dict[int, dict[str, Any]]:
    if not SECTION_SPANS_PATH.exists():
        return {}
    payload = _read_json(SECTION_SPANS_PATH)
    out: dict[int, dict[str, Any]] = {}
    for case in payload.get("cases") or []:
        seriec = case.get("seriec")
        if seriec is None:
            continue
        out[int(seriec)] = dict(case)
    return out


@lru_cache(maxsize=1)
def case_lookup() -> dict[str, CaseRecord]:
    out: dict[str, CaseRecord] = {}
    for case in load_cases():
        out[_normalize_case_key(case.case_name)] = case
        out[str(case.index)] = case
        if case.seriec is not None:
            out[str(case.seriec)] = case
            out[f"seriec_{case.seriec}"] = case
    return out


def find_case(query: str) -> CaseRecord | None:
    if not query:
        return None
    lookup = case_lookup()
    key = _normalize_case_key(query)
    if key in lookup:
        return lookup[key]
    candidates = load_cases()
    exactish = [case for case in candidates if key == _normalize_case_key(case.case_name)]
    if exactish:
        return exactish[0]
    inclusion = [case for case in candidates if key in _normalize_case_key(case.case_name) or _normalize_case_key(case.case_name) in key]
    if inclusion:
        inclusion.sort(key=lambda case: len(_normalize_case_key(case.case_name)))
        return inclusion[0]
    return None


def _paragraph_excerpt(text: str, max_chars: int = 240) -> str:
    collapsed = " ".join(str(text or "").replace("\r", " ").replace("\n", " ").split())
    return collapsed[:max_chars].rstrip() + ("..." if len(collapsed) > max_chars else "")


def _parse_para_refs(value: str) -> dict[str, int] | None:
    if not value:
        return None
    import re

    match = re.search(r"(\d+)\s*a\s*(\d+)", str(value), flags=re.IGNORECASE)
    if not match:
        return None
    return {"start": int(match.group(1)), "end": int(match.group(2))}


def _normalize_section_id(value: str) -> str:
    text = normalize_text(value)
    aliases = {
        "fatos": "facts",
        "facts": "facts",
        "fatos provados": "facts",
        "merito": "merits",
        "mérito": "merits",
        "merits": "merits",
        "reparacoes": "reparations",
        "reparações": "reparations",
        "reparations": "reparations",
        "pontos resolutivos": "operative",
        "operative": "operative",
        "prova": "evidence",
        "evidence": "evidence",
        "introducao": "introduction",
        "introdução": "introduction",
        "procedimento": "procedure",
        "competencia": "competence",
        "competência": "competence",
        "excecoes preliminares": "preliminary_objections",
        "exceções preliminares": "preliminary_objections",
    }
    return aliases.get(text, text)


def get_case_metadata(case_query: str) -> dict[str, Any]:
    case = find_case(case_query)
    if case is None:
        return {"ok": False, "error": f"case_not_found: {case_query}"}
    themes = load_themes_by_case().get(_normalize_case_key(case.case_name), [])
    return {
        "ok": True,
        "case_index": case.index,
        "case_name": case.case_name,
        "seriec": case.seriec,
        "citation": case.citation,
        "pdf_file": case.pdf_file,
        "palavras_chave": case.palavras_chave,
        "violations_cadh": case.violations_cadh,
        "in_relation_to": case.in_relation_to,
        "themes": themes,
    }


def search_cases(query: str, limit: int = 5) -> dict[str, Any]:
    normalized_query = normalize_text(query)
    if not normalized_query:
        return {"ok": False, "error": "empty_query"}
    tokens = _query_tokens(query)
    if not tokens:
        tokens = [token for token in normalized_query.split() if token]
    token_document_frequency: dict[str, int] = {}
    case_fields: dict[int, dict[str, str]] = {}
    themes_by_case = load_themes_by_case()
    for case in load_cases():
        themes = themes_by_case.get(_normalize_case_key(case.case_name), [])
        fields = {
            "title": normalize_text(case.case_name),
            "citation": normalize_text(case.citation),
            "keywords": normalize_text(case.palavras_chave),
            "themes": normalize_text(" ".join(themes)),
            "violations": normalize_text(" ".join(case.violations_cadh)),
        }
        case_fields[case.index] = fields
        combined = " ".join(fields.values())
        for token in tokens:
            if token in combined:
                token_document_frequency[token] = token_document_frequency.get(token, 0) + 1

    def token_weight(token: str) -> float:
        return 1.0 / max(1, token_document_frequency.get(token, 1))

    hits: list[dict[str, Any]] = []
    for case in load_cases():
        themes = themes_by_case.get(_normalize_case_key(case.case_name), [])
        fields = case_fields[case.index]
        combined = " ".join(fields.values())
        score = 0.0
        for token in tokens:
            weight = token_weight(token)
            if token in fields["title"]:
                score += 8.0 * weight
            if token in fields["themes"]:
                score += 6.0 * weight
            if token in fields["keywords"]:
                score += 5.0 * weight
            if token in fields["citation"]:
                score += 3.0 * weight
            if token in fields["violations"]:
                score += 2.0 * weight
        if normalized_query in combined:
            score += max(4.0, float(len(tokens)))
        phrase_tokens = [token for token in tokens if len(token) >= 5]
        for left, right in zip(phrase_tokens, phrase_tokens[1:]):
            phrase = f"{left} {right}"
            if phrase in fields["title"]:
                score += 6.0
            if phrase in fields["themes"] or phrase in fields["keywords"]:
                score += 4.0
        score += _theme_hint_score(normalized_query, themes)
        if score <= 0:
            continue
        hits.append(
            {
                "case_index": case.index,
                "case_name": case.case_name,
                "seriec": case.seriec,
                "citation": case.citation,
                "themes": themes,
                "palavras_chave": case.palavras_chave,
                "score": round(score, 3),
            }
        )
    hits.sort(key=lambda row: (-float(row["score"]), row["case_name"]))
    return {"ok": True, "query": query, "hits": hits[: int(limit)]}


def list_case_sections(case_query: str) -> dict[str, Any]:
    case = find_case(case_query)
    if case is None or case.seriec is None:
        return {"ok": False, "error": f"case_not_found: {case_query}"}
    spans = load_section_spans().get(case.seriec, {})
    sections = [dict(row) for row in spans.get("sections") or []]
    rows = load_section_paragraphs(case.seriec)
    available_ids = {str(row.get("section_id") or "") for row in rows}
    for section in sections:
        section["available"] = section["section_id"] in available_ids
    return {
        "ok": True,
        "case_name": case.case_name,
        "seriec": case.seriec,
        "sections": sections,
    }


def get_case_violations(case_query: str) -> dict[str, Any]:
    case = find_case(case_query)
    if case is None:
        return {"ok": False, "error": f"case_not_found: {case_query}"}
    declarations: list[dict[str, Any]] = []
    for raw in case.violations_detail or []:
        para_refs = str(raw.get("para_refs") or "")
        declarations.append(
            {
                "declaration_no": int(raw.get("declaration_no")) if raw.get("declaration_no") is not None else None,
                "violations_cadh": [str(v) for v in raw.get("violations_cadh") or []],
                "in_relation_to": [str(v) for v in raw.get("in_relation_to") or []],
                "para_refs": para_refs or None,
                "paragraph_range": _parse_para_refs(para_refs),
            }
        )
    return {
        "ok": True,
        "case_name": case.case_name,
        "citation": case.citation,
        "violations_cadh": case.violations_cadh,
        "in_relation_to": case.in_relation_to,
        "declarations": declarations,
        "violations_evidence": case.violations_evidence or {},
    }


def list_case_themes(case_query: str) -> dict[str, Any]:
    meta = get_case_metadata(case_query)
    if not meta.get("ok"):
        return meta
    return {
        "ok": True,
        "case_name": meta["case_name"],
        "themes": meta.get("themes") or [],
    }


def get_reparations_for_case(case_query: str) -> dict[str, Any]:
    case = find_case(case_query)
    if case is None:
        return {"ok": False, "error": f"case_not_found: {case_query}"}
    rows = [
        {
            "rep_no": int(row.get("repair_no")),
            "status": str(row.get("status") or ""),
            "text": str(row.get("text") or ""),
        }
        for row in load_reparations()
        if int(row.get("case_index")) == case.index
    ]
    rows.sort(key=lambda row: row["rep_no"])
    return {"ok": True, "case_name": case.case_name, "reparations": rows}


def get_cadh_article_labels(codes: list[str]) -> dict[str, Any]:
    labels: list[dict[str, str]] = []
    titles = load_cadh_titles()
    for code in codes or []:
        value = str(code or "").strip()
        if not value:
            continue
        article_str = value.split(".", 1)[0]
        try:
            article = int(article_str)
        except ValueError:
            labels.append({"code": value, "label": value})
            continue
        title = titles.get(article)
        if title:
            labels.append({"code": value, "label": f"{value} — {title}"})
        else:
            labels.append({"code": value, "label": value})
    return {"ok": True, "labels": labels}


def open_section_paragraphs(
    case_query: str,
    section_id: str,
    *,
    paragraph: int | None = None,
    radius: int = 2,
    limit: int = 8,
) -> dict[str, Any]:
    case = find_case(case_query)
    if case is None or case.seriec is None:
        return {"ok": False, "error": f"case_not_found: {case_query}"}
    normalized_section = _normalize_section_id(section_id)
    rows = [row for row in load_section_paragraphs(case.seriec) if str(row.get("section_id") or "") == normalized_section]
    if not rows:
        return {"ok": False, "error": f"section_not_found: {section_id}", "case_name": case.case_name}

    if paragraph is not None:
        by_no = {int(row.get("paragraph") or 0): row for row in rows}
        selected: list[dict[str, Any]] = []
        for para_no in range(int(paragraph) - int(radius), int(paragraph) + int(radius) + 1):
            row = by_no.get(para_no)
            if row is None:
                continue
            selected.append(row)
    else:
        selected = rows[: int(limit)]

    section_title = str(selected[0].get("section_title") or rows[0].get("section_title") or normalized_section)
    return {
        "ok": True,
        "case_name": case.case_name,
        "seriec": case.seriec,
        "section_id": normalized_section,
        "section_title": section_title,
        "paragraph": int(paragraph) if paragraph is not None else None,
        "rows": [
            {
                "paragraph": int(row.get("paragraph") or 0),
                "citation": f"{case.case_name}, §{int(row.get('paragraph') or 0)}",
                "text": str(row.get("text") or ""),
            }
            for row in selected
        ],
    }


def open_paragraph_window(case_query: str, paragraph: int, radius: int = 2) -> dict[str, Any]:
    case = find_case(case_query)
    if case is None or case.seriec is None:
        return {"ok": False, "error": f"case_not_found: {case_query}"}
    rows = load_paragraphs(case.seriec)
    by_no = {int(row.get("paragraph")): row for row in rows}
    out: list[dict[str, Any]] = []
    for para_no in range(int(paragraph) - int(radius), int(paragraph) + int(radius) + 1):
        row = by_no.get(para_no)
        if row is None:
            continue
        out.append(
            {
                "paragraph": para_no,
                "citation": f"{case.case_name}, §{para_no}",
                "text": str(row.get("text") or ""),
            }
        )
    return {
        "ok": True,
        "case_name": case.case_name,
        "seriec": case.seriec,
        "center_paragraph": int(paragraph),
        "radius": int(radius),
        "window": out,
    }


def search_paragraphs(query: str, case_query: str = "", limit: int = 8) -> dict[str, Any]:
    if not FTS_DB.exists():
        return {"ok": False, "error": f"fts_db_not_found: {FTS_DB}"}
    sql = (
        "SELECT case_name, seriec, paragraph, snippet(paragraphs_fts, 1, '[', ']', '…', 18) as snip, "
        "bm25(paragraphs_fts) as score "
        "FROM paragraphs_fts WHERE paragraphs_fts MATCH ? "
    )
    params: list[Any] = [query]
    case_name_filter = ""
    if case_query:
        case = find_case(case_query)
        if case is not None:
            case_name_filter = case.case_name
        else:
            case_name_filter = case_query
        sql += " AND case_name LIKE ? "
        params.append(f"%{case_name_filter}%")
    sql += " ORDER BY score LIMIT ?"
    params.append(int(limit))

    con = sqlite3.connect(str(FTS_DB))
    try:
        rows = con.execute(sql, params).fetchall()
    finally:
        con.close()

    out: list[dict[str, Any]] = []
    for case_name, seriec, paragraph, snip, score in rows:
        themes = load_themes_by_case().get(_normalize_case_key(str(case_name)), [])
        out.append(
            {
                "case_name": str(case_name),
                "seriec": int(seriec) if seriec is not None else None,
                "paragraph": int(paragraph),
                "citation": f"{case_name}, §{paragraph}",
                "score": float(score),
                "snippet": str(snip),
                "themes": themes,
            }
        )
    return {
        "ok": True,
        "query": query,
        "case_filter": case_name_filter or None,
        "hits": out,
    }


def search_section_paragraphs(query: str, section_id: str = "", case_query: str = "", limit: int = 8) -> dict[str, Any]:
    normalized_query = normalize_text(query)
    if not normalized_query:
        return {"ok": False, "error": "empty_query"}
    normalized_section = _normalize_section_id(section_id) if section_id else ""
    tokens = [token for token in normalized_query.split() if token]

    cases: list[CaseRecord]
    if case_query:
        case = find_case(case_query)
        if case is None or case.seriec is None:
            return {"ok": False, "error": f"case_not_found: {case_query}"}
        cases = [case]
    else:
        cases = [case for case in load_cases() if case.seriec is not None]

    hits: list[dict[str, Any]] = []
    for case in cases:
        rows = load_section_paragraphs(int(case.seriec))
        for row in rows:
            if normalized_section and str(row.get("section_id") or "") != normalized_section:
                continue
            haystack = normalize_text(row.get("text") or "")
            if normalized_query not in haystack and not all(token in haystack for token in tokens):
                continue
            score = sum(1 for token in tokens if token in haystack)
            hits.append(
                {
                    "case_name": case.case_name,
                    "seriec": case.seriec,
                    "paragraph": int(row.get("paragraph") or 0),
                    "section_id": str(row.get("section_id") or ""),
                    "section_title": str(row.get("section_title") or ""),
                    "citation": f"{case.case_name}, §{int(row.get('paragraph') or 0)}",
                    "score": score,
                    "snippet": _paragraph_excerpt(str(row.get("text") or "")),
                }
            )

    hits.sort(key=lambda row: (-int(row["score"]), row["case_name"], int(row["paragraph"])))
    return {
        "ok": True,
        "query": query,
        "section_filter": normalized_section or None,
        "case_filter": case_query or None,
        "hits": hits[: int(limit)],
    }


TOOLS_REGISTRY = {
    "search_cases": search_cases,
    "get_case_metadata": get_case_metadata,
    "get_case_violations": get_case_violations,
    "list_case_sections": list_case_sections,
    "list_case_themes": list_case_themes,
    "get_reparations_for_case": get_reparations_for_case,
    "get_cadh_article_labels": get_cadh_article_labels,
    "open_paragraph_window": open_paragraph_window,
    "open_section_paragraphs": open_section_paragraphs,
    "search_paragraphs": search_paragraphs,
    "search_section_paragraphs": search_section_paragraphs,
}


OPENAI_TOOLS = [
    {
        "type": "function",
        "name": "search_cases",
        "description": "Busca casos brasileiros da Corte IDH por palavras-chave, temas, nome do caso e artigos associados.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_case_metadata",
        "description": "Retorna metadados do caso a partir do nome do caso, série C ou índice.",
        "parameters": {
            "type": "object",
            "properties": {"case_query": {"type": "string"}},
            "required": ["case_query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_case_violations",
        "description": "Retorna a estrutura agregada de violações declaradas do caso, com número da declaração, artigos, relações e faixas de parágrafos.",
        "parameters": {
            "type": "object",
            "properties": {"case_query": {"type": "string"}},
            "required": ["case_query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "list_case_themes",
        "description": "Retorna os temas associados ao caso.",
        "parameters": {
            "type": "object",
            "properties": {"case_query": {"type": "string"}},
            "required": ["case_query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "list_case_sections",
        "description": "Lista as seções heurísticas disponíveis para um caso a partir da camada derivada em corpus/sections.",
        "parameters": {
            "type": "object",
            "properties": {"case_query": {"type": "string"}},
            "required": ["case_query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_reparations_for_case",
        "description": "Retorna a lista estruturada de reparações do caso, com rep_no, status e texto.",
        "parameters": {
            "type": "object",
            "properties": {"case_query": {"type": "string"}},
            "required": ["case_query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "get_cadh_article_labels",
        "description": "Mapeia códigos de artigos da CADH para seus títulos.",
        "parameters": {
            "type": "object",
            "properties": {
                "codes": {
                    "type": "array",
                    "items": {"type": "string"},
                }
            },
            "required": ["codes"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "search_paragraphs",
        "description": "Busca parágrafos no índice FTS local. Os resultados são apenas sinal inicial; use open_paragraph_window para ler o contexto.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "case_query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 12},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "search_section_paragraphs",
        "description": "Busca parágrafos na camada de seções derivadas, com filtro opcional por seção e caso.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "section_id": {"type": "string"},
                "case_query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 12},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "open_paragraph_window",
        "description": "Abre uma janela contígua de parágrafos de um caso a partir de um parágrafo central.",
        "parameters": {
            "type": "object",
            "properties": {
                "case_query": {"type": "string"},
                "paragraph": {"type": "integer"},
                "radius": {"type": "integer", "minimum": 0, "maximum": 4},
            },
            "required": ["case_query", "paragraph"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "open_section_paragraphs",
        "description": "Abre parágrafos de uma seção heurística de um caso. Pode retornar o início da seção ou uma janela local ao redor de um parágrafo.",
        "parameters": {
            "type": "object",
            "properties": {
                "case_query": {"type": "string"},
                "section_id": {"type": "string"},
                "paragraph": {"type": "integer"},
                "radius": {"type": "integer", "minimum": 0, "maximum": 4},
                "limit": {"type": "integer", "minimum": 1, "maximum": 12},
            },
            "required": ["case_query", "section_id"],
            "additionalProperties": False,
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    fn = TOOLS_REGISTRY.get(name)
    if fn is None:
        return {"ok": False, "error": f"tool_not_found: {name}"}
    try:
        return fn(**arguments)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
