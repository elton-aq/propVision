from typing import Any
from typing_extensions import TypedDict


class PropVisionState(TypedDict, total=False):
    """Estado compartilhado entre todos os nós do grafo LangGraph."""

    # Input do usuário
    filtros: dict[str, Any]
    query: str

    # Dados carregados do JSON
    imoveis_all: list[dict]

    # Resultado do nó filter_properties
    imoveis_filtrados: list[dict]

    # Resultado do nó extract_criteria (critérios estruturados extraídos do texto livre)
    criterios: dict[str, Any]

    # Resultado do nó fetch_pois (cada imóvel + campo "pois" com POIs encontrados)
    # Cada imóvel recebe "criterios_resultados": list[dict] com:
    #   - criterio: dict (Criterio schema)
    #   - resultado_aberto: list[dict]   — POIs Overpass por categoria
    #   - resultado_fechado: dict | None — resultado resolve_lugar (Nominatim)
    #   - fallback_ativado: bool         — True = fechado falhou, aberto usado como substituto
    imoveis_com_pois: list[dict]

    # Locais de referência extraídos dos critérios fechados (trabalho, estudo, etc.)
    # Cada entrada: {"nome", "display_name", "lat", "lon", "importancia"}
    # Populado pelo nó extract_reference_locations após fetch_pois.
    locais_referencia: list[dict]

    # Resultado final ordenado por score (com breakdown incluso)
    resultados: list[dict]
