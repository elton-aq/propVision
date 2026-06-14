"""
Cache persistente de POIs (Points of Interest) da Overpass API.

Estratégia:
- Chave: hash de (lat arredondada, lon arredondada, raios)
- TTL: 7 dias (POIs de rua raramente mudam em menos de uma semana)
- Camadas: memória (sessão) → arquivo JSON (cross-restart)
- Arquivo: data/.poi_cache.json

Formato do arquivo:
{
  "<cache_key>": {
    "cached_at": "2026-06-14T12:00:00.000000",   # ISO 8601 UTC
    "lat": -23.5629,
    "lon": -46.6839,
    "pois": { "escola": [...], "mercado": [...], ... }
  }
}
"""
from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone, timedelta
from pathlib import Path

from logger_config import get_logger

log = get_logger("propvision.poi_cache")

# ── Configurações ──────────────────────────────────────────────────────────
CACHE_FILE = Path(__file__).parent.parent / "data" / ".poi_cache.json"
TTL_DAYS = 7                            # dados válidos por 7 dias
COORD_PRECISION = 4                     # ~11m de resolução; imóveis no mesmo bloco compartilham cache
_MEMORY_CACHE: dict[str, dict] = {}    # cache em memória para a sessão atual


# ── Helpers internos ───────────────────────────────────────────────────────

def _cache_key(lat: float, lon: float, raios: dict[str, int]) -> str:
    """Gera chave determinística a partir das coordenadas e raios de busca."""
    lat_r = round(lat, COORD_PRECISION)
    lon_r = round(lon, COORD_PRECISION)
    # Serializa os raios de forma ordenada para garantir mesma chave independente de ordem
    raios_str = json.dumps(raios, sort_keys=True)
    raw = f"{lat_r}:{lon_r}:{raios_str}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _now_utc() -> datetime:
    return datetime.now(tz=timezone.utc)


def _is_valid(entry: dict) -> bool:
    """Verifica se a entrada do cache ainda está dentro do TTL."""
    try:
        cached_at = datetime.fromisoformat(entry["cached_at"])
        # Garante timezone-aware comparison
        if cached_at.tzinfo is None:
            cached_at = cached_at.replace(tzinfo=timezone.utc)
        age = _now_utc() - cached_at
        valid = age < timedelta(days=TTL_DAYS)
        if not valid:
            log.debug("[poi_cache] Entrada expirada: %.1f dias de idade (TTL=%d dias)", age.total_seconds() / 86400, TTL_DAYS)
        return valid
    except (KeyError, ValueError):
        return False


def _load_file() -> dict:
    """Lê o arquivo de cache do disco. Retorna {} em caso de erro."""
    if not CACHE_FILE.exists():
        return {}
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        log.warning("[poi_cache] Falha ao ler arquivo de cache: %s", exc)
        return {}


def _save_file(data: dict) -> None:
    """Persiste o cache no disco de forma segura."""
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        log.warning("[poi_cache] Falha ao salvar cache: %s", exc)


# ── API pública ────────────────────────────────────────────────────────────

def get(lat: float, lon: float, raios: dict[str, int]) -> dict[str, list[dict]] | None:
    """
    Tenta recuperar POIs do cache.

    Returns:
        Dict de POIs se cache válido existir, None caso contrário.
    """
    key = _cache_key(lat, lon, raios)

    # 1. Cache em memória (mais rápido, dentro da mesma sessão)
    if key in _MEMORY_CACHE:
        entry = _MEMORY_CACHE[key]
        if _is_valid(entry):
            log.debug("[poi_cache] HIT (memória) key=%s (%.4f, %.4f)", key, lat, lon)
            return entry["pois"]
        log.debug("[poi_cache] MISS (memória expirada) key=%s", key)
        del _MEMORY_CACHE[key]

    # 2. Cache em arquivo (persiste entre reinicializações do servidor)
    file_data = _load_file()
    if key in file_data:
        entry = file_data[key]
        if _is_valid(entry):
            # Promove para memória para próximas consultas
            _MEMORY_CACHE[key] = entry
            age_h = (_now_utc() - datetime.fromisoformat(entry["cached_at"]).replace(tzinfo=timezone.utc)).total_seconds() / 3600
            log.info("[poi_cache] HIT (arquivo) key=%s (%.4f, %.4f) — idade: %.1fh", key, lat, lon, age_h)
            return entry["pois"]
        log.debug("[poi_cache] MISS (arquivo expirado) key=%s", key)

    log.debug("[poi_cache] MISS (nao encontrado) key=%s (%.4f, %.4f)", key, lat, lon)
    return None


def set(lat: float, lon: float, raios: dict[str, int], pois: dict[str, list[dict]]) -> None:
    """
    Salva POIs no cache (memória + arquivo).
    """
    key = _cache_key(lat, lon, raios)
    entry = {
        "cached_at": _now_utc().isoformat(),
        "lat": round(lat, COORD_PRECISION),
        "lon": round(lon, COORD_PRECISION),
        "pois": pois,
    }

    # Salva em memória
    _MEMORY_CACHE[key] = entry

    # Salva em arquivo
    file_data = _load_file()
    file_data[key] = entry
    _save_file(file_data)

    log.debug("[poi_cache] SET key=%s (%.4f, %.4f)", key, lat, lon)


def invalidate(lat: float, lon: float, raios: dict[str, int]) -> bool:
    """
    Invalida uma entrada específica do cache (força nova busca na próxima chamada).
    Útil para forçar refresh manual de um imóvel.

    Returns:
        True se a entrada existia e foi removida.
    """
    key = _cache_key(lat, lon, raios)
    removed = False

    if key in _MEMORY_CACHE:
        del _MEMORY_CACHE[key]
        removed = True

    file_data = _load_file()
    if key in file_data:
        del file_data[key]
        _save_file(file_data)
        removed = True

    if removed:
        log.info("[poi_cache] INVALIDATED key=%s (%.4f, %.4f)", key, lat, lon)
    return removed


def stats() -> dict:
    """
    Retorna estatísticas do cache para exibir no endpoint GET /cache/stats.
    """
    file_data = _load_file()
    now = _now_utc()
    valid = expired = 0

    for entry in file_data.values():
        if _is_valid(entry):
            valid += 1
        else:
            expired += 1

    return {
        "total_entries": len(file_data),
        "valid_entries": valid,
        "expired_entries": expired,
        "memory_entries": len(_MEMORY_CACHE),
        "ttl_days": TTL_DAYS,
        "cache_file": str(CACHE_FILE),
        "file_exists": CACHE_FILE.exists(),
        "file_size_kb": round(CACHE_FILE.stat().st_size / 1024, 1) if CACHE_FILE.exists() else 0,
    }


def purge_expired() -> int:
    """
    Remove entradas expiradas do arquivo de cache.

    Returns:
        Número de entradas removidas.
    """
    file_data = _load_file()
    before = len(file_data)
    file_data = {k: v for k, v in file_data.items() if _is_valid(v)}
    after = len(file_data)
    removed = before - after

    if removed > 0:
        _save_file(file_data)
        log.info("[poi_cache] Purge: %d entradas expiradas removidas (%d restantes)", removed, after)
    else:
        log.debug("[poi_cache] Purge: nenhuma entrada expirada encontrada")

    # Limpa da memória todas as entradas expiradas, independente do estado do arquivo
    expired_in_memory = [k for k, v in _MEMORY_CACHE.items() if not _is_valid(v)]
    for k in expired_in_memory:
        del _MEMORY_CACHE[k]
    if expired_in_memory:
        log.debug("[poi_cache] Purge memória: %d entrada(s) expirada(s) removida(s)", len(expired_in_memory))

    return removed
