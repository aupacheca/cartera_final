"""
Metadatos de presentación del catálogo de instrumentos (sector, región, país, etc.).

Solo para Catálogo / Análisis futuro. No intervienen en FIFO, fiscalidad ni
cálculo de plusvalías: el motor fiscal sigue usando movimientos + ISIN.

Las etiquetas (clase, sector, región, país) las define el usuario; no hay enums fijos.
"""
from __future__ import annotations

from typing import Any

CATALOG_META_COLUMNS: tuple[str, ...] = (
    "asset_class",
    "sector",
    "industry",
    "region",
    "country",
    "currency_exposure",
    "empresa_id",
    "tags",
)


def _norm_meta_text(val: Any, *, upper: bool = False, max_len: int = 64) -> str:
    s = str(val or "").strip()
    # Evitar el marcador interno de «crear nuevo»
    if s.startswith("➕"):
        s = ""
    if upper:
        s = s.upper()
    if len(s) > max_len:
        s = s[:max_len]
    return s


def _norm_label(val: Any, *, max_len: int = 48) -> str:
    """Etiqueta libre (clase/sector/región/país): trim, colapsa espacios."""
    s = " ".join(str(val or "").strip().split())
    if s.startswith("➕"):
        return ""
    if len(s) > max_len:
        s = s[:max_len]
    return s


def _norm_empresa_id(val: Any) -> str:
    """Slug simple: minúsculas, espacios → guión bajo."""
    s = str(val or "").strip().casefold()
    out = []
    prev_us = False
    for ch in s:
        if ch.isalnum():
            out.append(ch)
            prev_us = False
        elif ch in (" ", "-", "_", ".", "/"):
            if out and not prev_us:
                out.append("_")
                prev_us = True
    return "".join(out).strip("_")[:64]


def _norm_tags(val: Any) -> str:
    """Lista separada por comas → normalizada, máx. 5 tags."""
    raw = str(val or "").strip()
    if not raw:
        return ""
    parts = []
    seen = set()
    for p in raw.replace(";", ",").split(","):
        t = p.strip().casefold().replace(" ", "_")
        if not t or t in seen:
            continue
        seen.add(t)
        parts.append(t[:32])
        if len(parts) >= 5:
            break
    return ", ".join(parts)


def normalize_catalog_meta(
    *,
    asset_class: str = "",
    sector: str = "",
    industry: str = "",
    region: str = "",
    country: str = "",
    currency_exposure: str = "",
    empresa_id: str = "",
    tags: str = "",
) -> dict[str, str]:
    ccy = _norm_meta_text(currency_exposure, upper=True, max_len=8)
    if ccy and (len(ccy) < 3 or not ccy.isalpha()):
        ccy = ""
    return {
        "asset_class": _norm_label(asset_class),
        "sector": _norm_label(sector),
        "industry": _norm_label(industry),
        "region": _norm_label(region),
        "country": _norm_label(country),
        "currency_exposure": ccy,
        "empresa_id": _norm_empresa_id(empresa_id),
        "tags": _norm_tags(tags),
    }


def catalog_meta_has_values(meta: dict[str, str]) -> bool:
    return any(str(meta.get(k) or "").strip() for k in CATALOG_META_COLUMNS)


def collect_catalog_label_pool(values) -> list[str]:
    """Valores únicos no vacíos, ordenados (casefold) para selectores creables."""
    seen: dict[str, str] = {}
    for v in values:
        s = _norm_label(v)
        if not s:
            continue
        k = s.casefold()
        if k not in seen:
            seen[k] = s
    return sorted(seen.values(), key=lambda x: x.casefold())
