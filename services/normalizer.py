"""
Normaliza o formato externo do data_example.json para o schema interno do PropVision.

Schema interno (compatível com imoveis.json original):
  id, nome, endereco, bairro, lat, lon, preco, quartos,
  modalidade, tipo, area_m2, descricao, imagens, link,
  condo_fees, bathrooms, parking_spaces, city, features
"""
from __future__ import annotations

import json
from pathlib import Path

from services.geocoder import geocode_imovel

DATA_FILE = Path(__file__).parent.parent / "data" / "data_example.json"

# Mapa de tipos (inglês -> português)
TIPO_MAP = {
    "apartment": "apartamento",
    "house":     "casa",
    "commercial": "comercial",
    "land":      "terreno",
    "studio":    "studio",
    "penthouse": "cobertura",
}


def _modalidade(record: dict) -> str:
    if record.get("rent"):
        return "aluguel"
    if record.get("buy"):
        return "venda"
    return "venda"


def _preco(record: dict) -> int:
    rent = record.get("price_rent") or 0
    buy  = record.get("price_buy")  or 0
    if record.get("rent") and rent:
        return int(rent)
    if buy:
        return int(buy)
    return int(rent or buy)


def _coords(record: dict) -> tuple[float | None, float | None]:
    """Extrai lat/lon do record; retorna (None, None) se ausentes."""
    try:
        lat_raw = record.get("lat", "")
        lon_raw = record.get("long", "")
        if lat_raw and str(lat_raw).strip() and lon_raw and str(lon_raw).strip():
            return float(lat_raw), float(lon_raw)
    except (ValueError, TypeError):
        pass
    return None, None


def normalize_record(record: dict, geocode: bool = True) -> dict | None:
    """
    Converte um registro do data_example.json para o schema interno.
    Retorna None se o registro não tiver preço ou for inválido.
    """
    preco = _preco(record)
    if preco == 0:
        return None

    client_id = record.get("client_listing_id") or ""
    neighborhood = (record.get("neighborhood") or "").strip()
    street = (record.get("street") or "").strip()
    city = (record.get("city") or "Campinas").strip().title()
    state = (record.get("state") or "SP").strip()

    lat, lon = _coords(record)

    # Geocoda apenas se não tiver coordenadas e geocode=True
    if (lat is None or lon is None) and geocode:
        coords = geocode_imovel(street, neighborhood, city, state)
        if coords:
            lat, lon = coords

    tipo_raw = record.get("type") or "apartment"
    tipo = TIPO_MAP.get(tipo_raw, tipo_raw)

    # Título limpo: remove prefixo genérico repetitivo
    titulo = (record.get("title") or "").strip()
    for prefixo in [
        "Oportunidade Unica em CAMPINAS - SP | Tipo: ",
        "Oportunidade Única em CAMPINAS - SP | Tipo: ",
        " | Negociação: Leilão  | Situação: Imóvel ",
        " | Negociacao: Leilao  | Situacao: Imovel ",
        " | Negociação: Licitação Aberta  | Situação: Imóvel ",
        " | Negociação: Venda Online  | Situação: Imóvel ",
        " | Negociação: Venda Direta Online  | Situação: Imóvel ",
        " | Negociação: Venda Direta  | Situação: Imóvel ",
    ]:
        titulo = titulo.replace(prefixo, "")
    if not titulo or len(titulo) > 80:
        tipo_pt = tipo.capitalize()
        bairro_cap = neighborhood.title() if neighborhood else city
        titulo = f"{tipo_pt} - {bairro_cap}"

    return {
        "id":             client_id or f"ext-{abs(hash(record.get('link', '')))}",
        "nome":           titulo,
        "endereco":       f"{street}, {neighborhood}, {city}" if street else f"{neighborhood}, {city}",
        "bairro":         neighborhood.title() if neighborhood else city,
        "city":           city,
        "state":          state,
        "lat":            lat,
        "lon":            lon,
        "preco":          preco,
        "quartos":        record.get("bedrooms") or 0,
        "bathrooms":      record.get("bathrooms") or 0,
        "parking_spaces": record.get("parking_spaces") or 0,
        "modalidade":     _modalidade(record),
        "tipo":           tipo,
        "area_m2":        record.get("area") or 0,
        "condo_fees":     record.get("condo_fees") or 0,
        "descricao":      (record.get("description") or "").strip()[:500],
        "features":       record.get("features") or [],
        "imagens":        (record.get("images") or [])[:5],
        "link":           record.get("link") or "",
    }


def load_campinas(geocode: bool = True, tipo_filtro: list[str] | None = None) -> list[dict]:
    """
    Carrega e normaliza todos os imóveis de data_example.json.

    Args:
        geocode: Se True, geocoda registros sem coordenadas via Nominatim.
        tipo_filtro: Se fornecido, filtra por tipo (ex: ["apartamento", "casa"]).

    Returns:
        Lista de imóveis no schema interno, com lat/lon preenchidos sempre que possível.
    """
    with open(DATA_FILE, encoding="utf-8") as f:
        raw = json.load(f)

    resultado = []
    for record in raw:
        norm = normalize_record(record, geocode=geocode)
        if norm is None:
            continue
        if tipo_filtro and norm["tipo"] not in tipo_filtro:
            continue
        # Só inclui imóveis com coordenadas (necessário para o mapa)
        if norm["lat"] is None or norm["lon"] is None:
            continue
        resultado.append(norm)

    return resultado


def load_campinas_fast() -> list[dict]:
    """
    Carrega sem geocoding — retorna só os registros que já têm coordenadas no JSON.
    Útil para startup rápido.
    """
    return load_campinas(geocode=False)
