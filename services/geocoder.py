"""
Geocoding via Nominatim (OpenStreetMap) — zero API key.
Converte endereço/bairro em coordenadas (lat, lon).

Cache em memória por sessão + arquivo JSON persistente para
evitar bater na API repetidamente entre reinicios do servidor.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

from logger_config import get_logger

log = get_logger("propvision.geocoder")

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
CACHE_FILE = Path(__file__).parent.parent / "data" / ".geocache.json"
_MEMORY_CACHE: dict[str, tuple[float, float] | None] = {}


def _load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_cache(cache: dict) -> None:
    try:
        CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def geocode(query: str) -> tuple[float, float] | None:
    """
    Geocoda uma string de endereço via Nominatim.
    Retorna (lat, lon) ou None se não encontrar.
    """
    key = query.strip().lower()

    # Cache em memória
    if key in _MEMORY_CACHE:
        log.debug("[geocoder] Cache hit (memória): %r", query[:60])
        return _MEMORY_CACHE[key]

    # Cache em arquivo
    file_cache = _load_cache()
    if key in file_cache:
        log.debug("[geocoder] Cache hit (arquivo): %r", query[:60])
        result = file_cache[key]
        _MEMORY_CACHE[key] = tuple(result) if result else None  # type: ignore
        return _MEMORY_CACHE[key]

    # Requisição à Nominatim
    log.debug("[geocoder] Consultando Nominatim: %r", query)
    try:
        resp = httpx.get(
            NOMINATIM_URL,
            params={"q": query, "format": "json", "limit": 1},
            headers={
                "User-Agent": "PropVision/1.0 hackathon",
                "Accept-Language": "pt-BR",
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        if data:
            lat = float(data[0]["lat"])
            lon = float(data[0]["lon"])
            result: tuple[float, float] | None = (lat, lon)
            log.info("[geocoder] OK %r -> (%.4f, %.4f)", query[:60], lat, lon)
        else:
            log.warning("[geocoder] Sem resultado para: %r", query[:80])
            result = None
    except Exception as exc:
        log.error("[geocoder] Erro ao geocodar %r: %s", query[:80], exc)
        result = None

    # Persiste nos dois caches
    _MEMORY_CACHE[key] = result
    file_cache[key] = list(result) if result else None
    _save_cache(file_cache)

    # Nominatim pede mínimo 1s entre requisições
    time.sleep(1.1)

    return result


def geocode_imovel(street: str, neighborhood: str, city: str, state: str) -> tuple[float, float] | None:
    """
    Tenta geocodar um imóvel com fallback progressivo:
    1. Endereço completo
    2. Bairro + cidade
    3. Cidade apenas
    """
    if street and street.strip():
        full = f"{street.strip()}, {neighborhood}, {city}, {state}, Brasil"
        result = geocode(full)
        if result:
            return result

    if neighborhood and neighborhood.strip():
        bairro_query = f"{neighborhood.strip()}, {city}, {state}, Brasil"
        result = geocode(bairro_query)
        if result:
            return result

    city_query = f"{city}, {state}, Brasil"
    return geocode(city_query)
