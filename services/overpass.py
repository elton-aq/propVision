"""
Serviço de consulta à Overpass API (OpenStreetMap).
Busca POIs (Points of Interest) próximos a um imóvel por categoria.
"""
from __future__ import annotations

import json
import math
import re
import time as _time
import unicodedata
from pathlib import Path

import httpx

from logger_config import get_logger
from services import poi_cache

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_PLACES_CACHE = Path(__file__).parent.parent / "data" / ".places_cache.json"
_MEM_PLACES: dict[str, dict | None] = {}

_STOPWORDS = {
    "parque", "praca", "avenida", "av", "rua", "alameda",
    "travessa", "estadual", "municipal", "federal", "do", "da", "de",
    "dos", "das", "o", "a", "e", "shopping", "centro", "complexo",
    "largo", "jardim", "vila", "setor", "conjunto",
}

log = get_logger("propvision.overpass")

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Raio MÁXIMO de busca por categoria — além desse raio o POI não é considerado
RAIOS_PADRAO = {
    "metro":    1200,  # metrô: até 1.2km a pé é o limite real em SP
    "escola":   1000,  # escola: até 1km
    "mercado":   600,  # mercado "a pé" = até 600m
    "academia": 1000,
    "farmacia":  600,
    "parque":   3000,  # parques são grandes — Ibirapuera, Trianon, etc ficam até 3km
    "ciclovia": 1000,
}

# Raio IDEAL — distância onde o score é 1.0 (acima decai linearmente até RAIOS_PADRAO)
RAIOS_IDEAIS = {
    "metro":    400,
    "escola":   500,
    "mercado":  250,
    "academia": 500,
    "farmacia": 250,
    "parque":  1000,   # até 1km = ideal; acima penaliza progressivamente
    "ciclovia": 500,
}

CATEGORIAS_QUERY = {
    "escola": [
        'node["amenity"="school"]',
        'way["amenity"="school"]',
    ],
    "mercado": [
        'node["amenity"="supermarket"]',
        'way["amenity"="supermarket"]',
        'node["shop"="supermarket"]',
    ],
    "metro": [
        'node["railway"="station"]',
        'node["railway"="subway_entrance"]',
        'node["amenity"="subway_entrance"]',
    ],
    "academia": [
        'node["leisure"="fitness_centre"]',
        'way["leisure"="fitness_centre"]',
        'node["amenity"="gym"]',
    ],
    "farmacia": [
        'node["amenity"="pharmacy"]',
        'way["amenity"="pharmacy"]',
    ],
    "parque": [
        'node["leisure"="park"]',
        'way["leisure"="park"]',
        'relation["leisure"="park"]',
    ],
    "ciclovia": [
        'way["highway"="cycleway"]',
        'way["cycleway"="track"]',
        'way["bicycle"="designated"]',
    ],
}


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calcula distância em metros entre dois pontos usando a fórmula de Haversine."""
    R = 6_371_000  # raio da Terra em metros
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lam = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _build_query(lat: float, lon: float, raios: dict[str, int]) -> str:
    """Monta uma OverpassQL que busca todas as categorias numa única requisição."""
    linhas: list[str] = ["[out:json][timeout:40];", "("]
    for categoria, tipos in CATEGORIAS_QUERY.items():
        raio = raios.get(categoria, RAIOS_PADRAO.get(categoria, 1000))
        for tipo in tipos:
            linhas.append(f"  {tipo}(around:{raio},{lat},{lon});")
    linhas.append(");")
    linhas.append("out body center qt;")
    return "\n".join(linhas)


def _extrair_categoria(tags: dict) -> str | None:
    """Determina a categoria do POI a partir das tags OSM."""
    amenity  = tags.get("amenity", "")
    railway  = tags.get("railway", "")
    leisure  = tags.get("leisure", "")
    shop     = tags.get("shop", "")
    highway  = tags.get("highway", "")
    cycleway = tags.get("cycleway", "")
    bicycle  = tags.get("bicycle", "")

    if amenity == "school":
        return "escola"
    if amenity == "supermarket" or shop == "supermarket":
        return "mercado"
    if railway in ("station", "subway_entrance") or amenity == "subway_entrance":
        return "metro"
    if leisure == "fitness_centre" or amenity == "gym":
        return "academia"
    if amenity == "pharmacy":
        return "farmacia"
    if leisure == "park":
        return "parque"
    if highway == "cycleway" or cycleway == "track" or bicycle == "designated":
        return "ciclovia"
    return None


def fetch_pois_for_property(
    lat: float,
    lon: float,
    raios: dict[str, int] | None = None,
    force_refresh: bool = False,
) -> dict[str, list[dict]]:
    """
    Consulta a Overpass API e retorna POIs próximos organizados por categoria.
    Resultados são cacheados por 7 dias (TTL configurável em poi_cache.TTL_DAYS).

    Args:
        lat: Latitude do imóvel.
        lon: Longitude do imóvel.
        raios: Raios de busca por categoria em metros. Usa RAIOS_PADRAO se omitido.
        force_refresh: Se True, ignora cache e força nova consulta à Overpass API.

    Returns:
        Dict com chave = categoria, valor = lista de POIs com nome, lat, lon, distancia_m.
    """
    raios = raios or RAIOS_PADRAO

    # Verifica cache antes de chamar a API
    if not force_refresh:
        cached = poi_cache.get(lat, lon, raios)
        if cached is not None:
            log.info("[overpass] Cache HIT (%.4f, %.4f) — sem chamada a API", lat, lon)
            return cached

    log.debug("[overpass] Consultando Overpass API (%.4f, %.4f)", lat, lon)
    query = _build_query(lat, lon, raios)
    resultado: dict[str, list[dict]] = {cat: [] for cat in CATEGORIAS_QUERY}

    try:
        resp = httpx.post(
            OVERPASS_URL,
            data={"data": query},
            timeout=45.0,
            headers={"User-Agent": "PropVision/1.0 hackathon"},
        )
        resp.raise_for_status()
        data = resp.json()
        log.debug("[overpass] HTTP %d — %d elementos brutos", resp.status_code, len(data.get("elements", [])))
    except Exception as exc:  # pragma: no cover
        log.error("[overpass] Erro na requisicao (%.4f, %.4f): %s", lat, lon, exc)
        return resultado

    for element in data.get("elements", []):
        tags = element.get("tags", {})
        categoria = _extrair_categoria(tags)
        if categoria is None:
            continue

        # Coordenadas: `node` tem lat/lon direto; `way` usa o campo `center`
        el_lat = element.get("lat") or (element.get("center") or {}).get("lat")
        el_lon = element.get("lon") or (element.get("center") or {}).get("lon")
        if el_lat is None or el_lon is None:
            continue

        nome = (
            tags.get("name")
            or tags.get("name:pt")
            or tags.get("brand")
            or categoria.capitalize()
        )
        distancia = round(_haversine_m(lat, lon, el_lat, el_lon))

        resultado[categoria].append({
            "nome": nome,
            "lat": el_lat,
            "lon": el_lon,
            "distancia_m": distancia,
        })

    # Ordena cada categoria por distância e limita a 5 resultados para não poluir o mapa
    for cat in resultado:
        resultado[cat] = sorted(resultado[cat], key=lambda x: x["distancia_m"])[:5]

    resumo = {cat: len(lst) for cat, lst in resultado.items() if lst}
    log.info("[overpass] API (%.4f, %.4f) -> %s", lat, lon, resumo if resumo else "nenhum POI encontrado")

    # Salva no cache somente quando obtivemos dados reais da API
    poi_cache.set(lat, lon, raios, resultado)

    return resultado


# ═══════════════════════════════════════════════════════════════════════════════
# RESOLUÇÃO DE LUGARES NOMEADOS
# Funciona para qualquer entidade: parque, escola, rua, hospital, shopping, etc.
# Não depende do endereço do imóvel — usa apenas as coordenadas para calcular distância.
# ═══════════════════════════════════════════════════════════════════════════════

def _norm_nome(texto: str) -> str:
    """Normaliza: lowercase + remove acentos + remove pontuação + remove stopwords."""
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    texto = re.sub(r"[^a-z0-9\s]", " ", texto.lower())
    tokens = [t for t in texto.split() if t and t not in _STOPWORDS]
    return " ".join(tokens)


def semantic_match_score(nome_usuario: str, nome_osm: str) -> float:
    """
    Similaridade 0.0–1.0 por containment de tokens após normalização.
    Não usa embeddings — roda offline sem dependências extras.

    Score 1.0 = todos os tokens do usuário batem no nome OSM.
    Score 0.5 = metade dos tokens batem.
    Score 0.0 = nenhum token bate.
    """
    tu = set(_norm_nome(nome_usuario).split())
    to = set(_norm_nome(nome_osm).split())
    if not tu:
        return 0.0
    return round(len(tu & to) / len(tu), 3)


def _load_places_cache() -> dict:
    if _PLACES_CACHE.exists():
        try:
            return json.loads(_PLACES_CACHE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_places_cache(data: dict) -> None:
    try:
        _PLACES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _PLACES_CACHE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        log.warning("[places] Falha ao salvar cache: %s", exc)


def _nominatim_geocode(nome: str, cidade: str = "São Paulo") -> dict | None:
    """
    Geocodifica um nome próprio via Nominatim.
    Tenta encontrar o melhor match por similaridade semântica entre os candidatos.
    """
    cache_key = f"nom:{_norm_nome(nome)}:{cidade.lower()}"
    if cache_key in _MEM_PLACES:
        return _MEM_PLACES[cache_key]
    fc = _load_places_cache()
    if cache_key in fc:
        _MEM_PLACES[cache_key] = fc[cache_key]
        return fc[cache_key]

    # Tenta query progressivamente mais ampla se o match for fraco
    queries = [
        f"{nome}, {cidade}, Brasil",
        f"{nome}, Brasil",
        nome,
    ]
    melhor: dict | None = None
    melhor_sim = 0.0

    for q in queries:
        try:
            resp = httpx.get(
                NOMINATIM_URL,
                params={"q": q, "format": "json", "limit": 5, "countrycodes": "br"},
                headers={"User-Agent": "PropVision/1.0 hackathon", "Accept-Language": "pt-BR"},
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            log.error("[places] Nominatim erro %r: %s", nome, exc)
            break
        finally:
            _time.sleep(1.1)  # respeita rate-limit Nominatim

        for item in data:
            sim = semantic_match_score(nome, item.get("display_name", ""))
            if sim > melhor_sim:
                melhor_sim, melhor = sim, item

        if melhor_sim >= 0.4:
            break  # bom suficiente

    if melhor is None or melhor_sim < 0.2:
        log.warning("[places] Nominatim sem match %r (melhor sim=%.2f)", nome, melhor_sim)
        result = None
    else:
        result = {
            "lat": float(melhor["lat"]), "lon": float(melhor["lon"]),
            "display_name": melhor.get("display_name", nome)[:120],
            "sim_score": melhor_sim, "fonte": "nominatim",
        }
        log.info("[places] Nominatim %r -> sim=%.2f %r", nome, melhor_sim, result["display_name"][:60])

    _MEM_PLACES[cache_key] = result
    fc[cache_key] = result
    _save_places_cache(fc)
    return result


def _overpass_name_search(nome: str, lat: float, lon: float, raio_m: int) -> list[dict]:
    """
    Busca no OSM por elementos cujo campo "name" contenha o token principal do nome.
    Usado como fallback quando Nominatim não encontra ou retorna coordenadas distantes.
    """
    tokens = _norm_nome(nome).split()
    if not tokens:
        return []
    # Usa o token mais longo como âncora da regex (geralmente o mais específico)
    token = max(tokens, key=len)

    query = f"""
[out:json][timeout:25];
(
  node["name"~"{token}",i](around:{raio_m},{lat},{lon});
  way["name"~"{token}",i](around:{raio_m},{lat},{lon});
  relation["name"~"{token}",i](around:{raio_m},{lat},{lon});
);
out body center qt 10;
"""
    try:
        resp = httpx.post(OVERPASS_URL, data={"data": query}, timeout=30.0,
                          headers={"User-Agent": "PropVision/1.0 hackathon"})
        resp.raise_for_status()
        elements = resp.json().get("elements", [])
    except Exception as exc:
        log.error("[places] Overpass name search %r: %s", nome, exc)
        return []

    results: list[dict] = []
    for el in elements:
        el_name = el.get("tags", {}).get("name", "")
        if not el_name:
            continue
        el_lat = el.get("lat") or (el.get("center") or {}).get("lat")
        el_lon = el.get("lon") or (el.get("center") or {}).get("lon")
        if el_lat is None or el_lon is None:
            continue
        sim = semantic_match_score(nome, el_name)
        if sim < 0.2:
            continue
        dist = round(_haversine_m(lat, lon, el_lat, el_lon))
        results.append({"display_name": el_name, "lat": el_lat, "lon": el_lon,
                        "distancia_m": dist, "sim_score": sim, "fonte": "overpass"})

    results.sort(key=lambda x: (-x["sim_score"], x["distancia_m"]))
    return results[:5]


def resolve_lugar(
    nome: str,
    lat_imovel: float,
    lon_imovel: float,
    raio_max_m: int = 5000,
    cidade: str = "São Paulo",
) -> dict | None:
    """
    Resolve qualquer lugar nomeado (parque, escola, rua, hospital, shopping, etc.)
    e calcula a distância até as coordenadas do imóvel.

    NÃO usa o endereço do imóvel — usa apenas (lat, lon) para calcular distância.
    Funciona para:
        "Ibirapuera"                → Parque Estadual das Fontes do Ipiranga
        "Escola Estadual Dom Pedro" → escola específica
        "Hospital das Clínicas"    → hospital específico
        "Faria Lima"               → Avenida Brigadeiro Faria Lima
        "USP"                      → Universidade de São Paulo

    Estratégia:
        1. Nominatim geocoding → distância Haversine
        2. Overpass fuzzy por nome dentro do raio → candidatos ranqueados por sim_score
        3. Escolhe o melhor pelo rank = sim_score * (1 - 0.4 * dist_norm)

    Returns:
        {"nome": str, "display_name": str, "lat", "lon", "distancia_m": int,
         "sim_score": float, "fonte": str} ou None
    """
    candidatos: list[dict] = []

    # Camada 1: Nominatim (geocodifica o lugar globalmente)
    nom = _nominatim_geocode(nome, cidade)
    if nom:
        dist = round(_haversine_m(lat_imovel, lon_imovel, nom["lat"], nom["lon"]))
        candidatos.append({**nom, "nome": nome, "distancia_m": dist})

    # Camada 2: Overpass fuzzy dentro do raio do imóvel (captura variantes de nome)
    for r in _overpass_name_search(nome, lat_imovel, lon_imovel, raio_max_m):
        candidatos.append({**r, "nome": nome})

    if not candidatos:
        log.warning("[places] Nenhum resultado para %r", nome)
        return None

    # Rank combina similaridade semântica e distância
    for c in candidatos:
        dist_norm = min(c["distancia_m"] / max(raio_max_m, 1), 1.0)
        c["_rank"] = c["sim_score"] * (1.0 - 0.4 * dist_norm)

    melhor = max(candidatos, key=lambda c: c["_rank"])
    melhor.pop("_rank", None)

    log.info("[places] %r -> %r dist=%dm sim=%.2f [%s]",
             nome, melhor.get("display_name", "?")[:50],
             melhor.get("distancia_m", 0), melhor.get("sim_score", 0),
             melhor.get("fonte", "?"))
    return melhor
