import json
import re
import unicodedata
from typing import Any, Optional, Tuple


def sanitize_text(s: Any) -> str:
    if s is None:
        return ""
    if not isinstance(s, str):
        s = str(s)
    s = re.sub(
        r"\x00([0-9a-fA-F]{2})",
        lambda match: bytes.fromhex(match.group(1)).decode("latin-1"),
        s,
    )
    s = s.replace("\x00", "")
    s = re.sub(r"[\x01-\x08\x0B-\x1F\x7F]", " ", s)
    return s


def sanitize_tool_payload(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, list):
        return [sanitize_tool_payload(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_tool_payload(item) for key, item in value.items()}
    return value


def normalize_text(s: Any) -> str:
    s = sanitize_text(s)
    s = s.strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("’", "'").replace("`", "'")
    s = re.sub(r"[\s\u00A0]+", " ", s)
    s = re.sub(r"[^a-z0-9 %/._-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_sim_nao(s: Any) -> Optional[str]:
    t = normalize_text(s)
    if not t:
        return None
    if t in {"sim", "s"}:
        return "SIM"
    if t in {"nao", "não", "n"}:
        return "NÃO"
    # tolerate full JSON with answer inside
    if "sim" in t and "nao" not in t and "não" not in t:
        return "SIM"
    if ("nao" in t or "não" in t) and "sim" not in t:
        return "NÃO"
    return None


def parse_json_loose(text: str) -> Tuple[Optional[Any], Optional[str]]:
    if not text or not isinstance(text, str):
        return None, "empty"
    try:
        return json.loads(text), None
    except Exception:
        pass

    # Try to extract the first {...} block.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            return json.loads(snippet), None
        except Exception as e:
            return None, f"json_extract_failed: {e}"
    return None, "json_parse_failed"


def to_set(values: Any) -> set[str]:
    if values is None:
        return set()
    if isinstance(values, str):
        return {normalize_text(values)} if normalize_text(values) else set()
    if isinstance(values, list):
        out: set[str] = set()
        for v in values:
            nv = normalize_text(v)
            if nv:
                out.add(nv)
        return out
    return {normalize_text(values)} if normalize_text(values) else set()


def safe_get(d: Any, *path: str) -> Any:
    cur = d
    for p in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur
