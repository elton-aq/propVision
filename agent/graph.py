"""
Definição do grafo LangGraph para o PropVision.

Fluxo:
  START
    → filter_properties
    → extract_criteria              — extrai critérios (aberto/fechado/misto) via LLM
    → fetch_pois                   — busca POIs Overpass + geocodifica fechados via Nominatim
    → extract_reference_locations  — extrai lat/lon dos locais fechados (trabalho/estudo)
    → score_reference_locations    — score de commute com curva cúbica (range 0–15km)
    → score_properties             — score final = 70% POIs locais + 30% locais referência
    → generate_breakdown
    → return_results
  END

Aresta condicional: se filter_properties retornar lista vazia,
pula direto para return_results evitando chamadas desnecessárias
à Overpass API e ao LLM.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agent.state import PropVisionState
from agent.nodes import (
    extract_criteria,
    extract_reference_locations,
    fetch_pois,
    filter_properties,
    generate_breakdown,
    return_results,
    score_properties,
    score_reference_locations,
)
from logger_config import get_logger

log = get_logger("propvision.graph")


def _router_pos_filtro(state: PropVisionState) -> str:
    """
    Após filter_properties:
    - Se nenhum imóvel passou nos filtros → vai direto para return_results (lista vazia).
    - Caso contrário → continua o pipeline normal com extract_criteria.
    """
    imoveis_filtrados = state.get("imoveis_filtrados") or []
    if not imoveis_filtrados:
        log.warning("[graph] Lista filtrada vazia → atalho para return_results (sem chamadas LLM/Overpass)")
        return "return_results"
    log.info("[graph] %d imóvel(is) filtrado(s) → seguindo para extract_criteria", len(imoveis_filtrados))
    return "extract_criteria"


# ---------------------------------------------------------------------------
# Construção do grafo
# ---------------------------------------------------------------------------

builder = StateGraph(PropVisionState)

# Registra os nós
builder.add_node("filter_properties", filter_properties)
builder.add_node("extract_criteria", extract_criteria)
builder.add_node("fetch_pois", fetch_pois)
builder.add_node("extract_reference_locations", extract_reference_locations)
builder.add_node("score_reference_locations", score_reference_locations)
builder.add_node("score_properties", score_properties)
builder.add_node("generate_breakdown", generate_breakdown)
builder.add_node("return_results", return_results)

# Aresta de entrada
builder.add_edge(START, "filter_properties")

# Aresta condicional: lista vazia → pula direto; caso contrário → fluxo normal
builder.add_conditional_edges(
    "filter_properties",
    _router_pos_filtro,
    {
        "extract_criteria": "extract_criteria",
        "return_results": "return_results",
    },
)

# Fluxo linear principal
builder.add_edge("extract_criteria", "fetch_pois")
# Após fetch_pois: extrai locais de referência (lat/lon dos fechados já geocodificados)
# e calcula score de distância com curva cúbica antes do score final
builder.add_edge("fetch_pois", "extract_reference_locations")
builder.add_edge("extract_reference_locations", "score_reference_locations")
builder.add_edge("score_reference_locations", "score_properties")
builder.add_edge("score_properties", "generate_breakdown")
builder.add_edge("generate_breakdown", "return_results")
builder.add_edge("return_results", END)

# Compila o grafo (obrigatório antes de usar)
graph = builder.compile()
log.info("[graph] Grafo compilado: START -> filter_properties -> extract_criteria -> "
         "fetch_pois -> extract_reference_locations -> score_reference_locations -> "
         "score_properties -> generate_breakdown -> return_results -> END")