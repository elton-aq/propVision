"""
PropVision — entrypoint FastAPI

Endpoints:
  GET  /imoveis   → lista raw dos imóveis mockados
  POST /analyze   → executa o agente LangGraph e retorna imóveis ranqueados
"""
from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

# Carrega .env e configura logging antes de tudo
load_dotenv()

from logger_config import setup_logging, get_logger  # noqa: E402
setup_logging("DEBUG")
log = get_logger("propvision.main")

from agent.graph import graph  # noqa: E402
from services.normalizer import load_campinas_fast  # noqa: E402
from services import poi_cache  # noqa: E402

log.info("PropVision API inicializada")

# ---------------------------------------------------------------------------
# App FastAPI
# ---------------------------------------------------------------------------

app = FastAPI(
    title="PropVision API",
    description="Agente IA para busca e ranqueamento de imóveis com dados reais de POIs.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve o frontend estático
frontend_path = Path(__file__).parent / "frontend"
if frontend_path.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_path), html=True), name="frontend")


# Impede o browser de servir versão antiga do HTML/JS
class NoCacheStaticMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/app"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

app.add_middleware(NoCacheStaticMiddleware)

# Estado de sessão em memória (single-user, hackathon)
app.state.last_filtros: dict = {}
app.state.last_source: str = "sp"


# ---------------------------------------------------------------------------
# Modelos de request/response
# ---------------------------------------------------------------------------

class Filtros(BaseModel):
    preco_min: int | None = None
    preco_max: int | None = None
    quartos: int | None = None
    modalidade: str | None = None  # "aluguel" ou "venda"
    bairros: list[str] | None = None


class AnalyzeRequest(BaseModel):
    filtros: Filtros = Filtros()
    query: str = ""
    source: str = "sp"  # "sp" = Sao Paulo | "campinas" = data_example.json


class RefineRequest(BaseModel):
    query: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DATA_PATH_SP = Path(__file__).parent / "data" / "imoveis.json"


def _load_imoveis_sp() -> list[dict]:
    with open(DATA_PATH_SP, encoding="utf-8") as f:
        return json.load(f)


def _load_imoveis(source: str = "sp") -> list[dict]:
    if source == "campinas":
        return load_campinas_fast()
    return _load_imoveis_sp()


def _bairros_from_imoveis(imoveis: list[dict]) -> list[str]:
    return sorted({i.get("bairro", "") for i in imoveis if i.get("bairro")})


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/bairros", summary="Lista bairros disponiveis")
def get_bairros(source: str = Query(default="sp", description="sp | campinas")) -> dict:
    log.info("GET /bairros source=%s", source)
    imoveis = _load_imoveis(source)
    bairros = _bairros_from_imoveis(imoveis)
    log.debug("  → %d bairros | %d imóveis", len(bairros), len(imoveis))
    return {"source": source, "bairros": bairros, "total_imoveis": len(imoveis)}


@app.get("/imoveis", summary="Lista imóveis mockados")
def get_imoveis(source: str = Query(default="sp", description="sp | campinas")) -> list[dict]:
    """Retorna imoveis sem processamento (source=sp|campinas)."""
    log.info("GET /imoveis source=%s", source)
    imoveis = _load_imoveis(source)
    log.debug("  → %d imóveis retornados", len(imoveis))
    return imoveis


@app.post("/analyze", summary="Analisa imóveis com agente LangGraph")
def analyze(request: AnalyzeRequest) -> dict:
    """
    Executa o pipeline completo:
    1. Filtra imóveis pelos filtros estruturados
    2. Extrai critérios do texto livre via LLM
    3. Busca POIs via Overpass API
    4. Calcula scores
    5. Gera breakdowns via LLM
    6. Retorna lista ordenada por score
    """
    log.info("POST /analyze source=%s | filtros=%s | query=%r",
             request.source,
             request.filtros.model_dump(exclude_none=True),
             (request.query or ""))

    try:
        # Persiste filtros para uso pelo /analyze/refine
        app.state.last_filtros = request.filtros.model_dump(exclude_none=True)
        app.state.last_source = request.source

        imoveis_all = _load_imoveis(request.source)
        log.info("  Base carregada: %d imóveis (source=%s)", len(imoveis_all), request.source)

        state_input = {
            "filtros": request.filtros.model_dump(exclude_none=True),
            "query": request.query,
            "imoveis_all": imoveis_all,
        }

        log.debug("  Invocando grafo LangGraph...")
        final_state = graph.invoke(state_input)

        resultados = final_state.get("resultados") or []
        criterios = final_state.get("criterios") or {}
        total_filtrados = len(final_state.get("imoveis_filtrados") or [])

        log.info("  Pipeline concluído: %d/%d imóveis ranqueados", len(resultados), total_filtrados)

        return {
            "total_encontrados": len(resultados),
            "total_filtrados": total_filtrados,
            "criterios_extraidos": criterios,
            "source": request.source,
            "resultados": resultados,
        }

    except Exception as exc:
        log.exception("Erro no pipeline /analyze: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/analyze/refine", summary="Refina analise usando os filtros da ultima sessao")
def analyze_refine(request: RefineRequest) -> dict:
    """
    Reexecuta o pipeline com a nova query, reutilizando os filtros estruturados
    salvos pela ultima chamada a POST /analyze.
    Se nenhuma analise foi feita ainda, roda sem filtros.
    """
    filtros = app.state.last_filtros
    source = app.state.last_source
    log.info("POST /analyze/refine source=%s | filtros=%s | query=%r",
             source, filtros, request.query)

    try:
        imoveis_all = _load_imoveis(source)
        state_input = {
            "filtros": filtros,
            "query": request.query,
            "imoveis_all": imoveis_all,
        }
        final_state = graph.invoke(state_input)
        resultados = final_state.get("resultados") or []
        criterios = final_state.get("criterios") or {}
        total_filtrados = len(final_state.get("imoveis_filtrados") or [])
        log.info("  Refine concluído: %d/%d imóveis ranqueados", len(resultados), total_filtrados)
        return {
            "total_encontrados": len(resultados),
            "total_filtrados": total_filtrados,
            "criterios_extraidos": criterios,
            "source": source,
            "resultados": resultados,
        }
    except Exception as exc:
        log.exception("Erro no pipeline /analyze/refine: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/cache/stats", summary="Estatisticas do cache de POIs")
def cache_stats() -> dict:
    """
    Retorna estatisticas do cache persistente de POIs.
    - total_entries: entradas no arquivo
    - valid_entries: ainda dentro do TTL de 7 dias
    - expired_entries: expiradas (serao removidas no proximo purge)
    - memory_entries: entradas carregadas na memoria desta sessao
    """
    return poi_cache.stats()


@app.post("/cache/purge", summary="Remove entradas expiradas do cache de POIs")
def cache_purge() -> dict:
    """Remove do arquivo de cache todas as entradas com mais de 7 dias."""
    removed = poi_cache.purge_expired()
    log.info("Cache purge via API: %d entradas removidas", removed)
    return {"removed": removed, "message": f"{removed} entrada(s) expirada(s) removida(s)"}


@app.delete("/cache/invalidate", summary="Invalida cache de um imovel especifico")
def cache_invalidate(
    lat: float = Query(..., description="Latitude do imovel"),
    lon: float = Query(..., description="Longitude do imovel"),
) -> dict:
    """
    Invalida a entrada de cache de POIs para as coordenadas fornecidas,
    forcando nova consulta a Overpass API na proxima analise.
    """
    from services.overpass import RAIOS_PADRAO
    removed = poi_cache.invalidate(lat, lon, RAIOS_PADRAO)
    return {
        "invalidated": removed,
        "lat": lat, "lon": lon,
        "message": "Cache invalidado" if removed else "Nenhuma entrada encontrada para essas coordenadas",
    }


@app.get("/", summary="Redireciona para o frontend")
def root():
    return {"message": "PropVision API. Acesse /app para o frontend ou /docs para a documentacao."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
