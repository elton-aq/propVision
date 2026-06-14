"""
Implementação dos nós do grafo LangGraph para o PropVision.
Cada nó recebe o state completo e retorna um dict com apenas os campos que altera.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

from agent.state import PropVisionState
from logger_config import get_logger
from services.overpass import (
    RAIOS_PADRAO,
    RAIOS_IDEAIS,
    _haversine_m,
    fetch_pois_for_property,
    resolve_lugar,
)

log = get_logger("propvision.nodes")

# ---------------------------------------------------------------------------
# Configuração do LLM
# ---------------------------------------------------------------------------

def _get_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-haiku-4-5",
        max_tokens=50000,
        temperature=0,
    )


# ---------------------------------------------------------------------------
# Schemas Pydantic
# ---------------------------------------------------------------------------

class Criterio(BaseModel):
    """Critério de proximidade extraído ou inferido do texto do usuário."""
    tipo: str = Field(
        description="Categoria OSM: metro | escola | mercado | academia | farmacia | parque | ciclovia"
    )
    tipo_criterio: str = Field(
        description=(
            "'aberto' — categoria genérica (ex: 'perto de escolas'); "
            "'fechado' — nome próprio específico (ex: 'Escola João Pessoa'); "
            "'misto' — categoria + instância específica como preferência (ex: 'escola, de preferência o Colégio São Luís')"
        )
    )
    nome_especifico: str | None = Field(
        default=None,
        description="Nome próprio do local EXATO citado pelo usuário — preencher apenas para fechado/misto",
    )
    raio_max_km: float = Field(description="Distância máxima em km para considerar atendido")
    peso: int = Field(
        ge=1, le=10,
        description=(
            "Importância 1-10. "
            "Fechado base >= 7 (alta intenção), Aberto base 5, Inferido base 3. "
            "Qualificadores: 'essencial'=10, 'preciso'=7, 'prefiro'=5, 'seria legal'=3"
        ),
    )
    obrigatorio: bool = Field(
        description="True = elimina imóvel sem esse POI. NUNCA True para inferido ou fechado."
    )
    origem: str = Field(description="'declarado' | 'inferido'")
    descricao: str = Field(description="Frase curta em pt-BR descrevendo o critério")


class CriteriosResponse(BaseModel):
    """Lista unificada de critérios (abertos, fechados e mistos)."""
    criterios: list[Criterio]


# ── Schemas de breakdown ─────────────────────────────────────────────────────

class CriterioBreakdown(BaseModel):
    descricao: str = Field(description="Frase sobre o critério")
    atende: bool = Field(description="True se o POI/local foi encontrado dentro do raio")
    obrigatorio: bool
    origem: str  # "declarado" | "inferido"
    tipo_criterio: str  # "aberto" | "fechado" | "misto" | "misto_fallback"
    detalhe: str = Field(
        description=(
            "Para aberto: nome e distância do POI mais próximo. "
            "Para fechado: nome real encontrado e distância. "
            "Para misto_fallback: aviso de que o local específico não foi localizado + alternativa usada. "
            "Para não atendido: explicação clara."
        )
    )


class BreakdownImovelV2(BaseModel):
    id: str
    resumo: str = Field(description="1-2 frases sobre o fit geral com o perfil do usuário")
    criterios_breakdown: list[CriterioBreakdown]


class BreakdownResponseV2(BaseModel):
    breakdowns: list[BreakdownImovelV2]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_imoveis() -> list[dict]:
    """Carrega o arquivo de imóveis mockados."""
    path = Path(__file__).parent.parent / "data" / "imoveis.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _score_poi(distancia_m: int, raio_ideal_m: int, raio_max_m: int) -> float:
    """
    Score 0.0–1.0 baseado na distância real vs raios calibrados.
    - distancia <= raio_ideal  → 1.0 (score cheio)
    - raio_ideal < dist <= raio_max → decai linearmente até 0.0
    - distancia > raio_max → 0.0 (fora do alcance)
    """
    if distancia_m <= raio_ideal_m:
        return 1.0
    if distancia_m >= raio_max_m:
        return 0.0
    t = (distancia_m - raio_ideal_m) / max(raio_max_m - raio_ideal_m, 1)
    return round(max(0.0, 1.0 - t), 4)


def _score_distancia_referencia(
    dist_m: float,
    ideal_m: float = 300,
    max_m: float = 12_000,
) -> float:
    """
    Score 0.0–1.0 com expoente 1.5 para distância a um local de referência (trabalho/estudo).

    Mais íngreme que cúbica (t³≈0 em t pequeno) mas mais suave que linear:
    diferencia bem distâncias intermediárias sem penalizar demais.

    Zonas:
      0 → ideal_m (300m) → 1.0  (a pé, walking distance)
      ideal_m → max_m    → decai com t^1.5
      > max_m (15km)     → 0.0  (commute inviável no contexto de SP)

    Exemplos (ideal=300m, max=15km):
      300m → 1.00   1km → 0.94   3km → 0.87   5km → 0.75   8km → 0.47   12km → 0.00
    """
    if dist_m <= ideal_m:
        return 1.0
    if dist_m >= max_m:
        return 0.0
    t = (dist_m - ideal_m) / (max_m - ideal_m)
    return round(max(0.0, 1.0 - t ** 1.5), 4)


def _fetch_criterio_result(
    criterio: dict,
    lat: float,
    lon: float,
    raios_overpass: dict[str, int],
) -> dict:
    """
    Roteia a busca de um critério com base em tipo_criterio:
      - "aberto"  → Overpass por categoria
      - "fechado" → Nominatim/resolve_lugar pelo nome específico
      - "misto"   → ambos em paralelo; fallback para aberto se fechado falhar

    Retorna:
    {
        "criterio": dict,
        "resultado_aberto": list[dict],   # POIs de Overpass (pode ser [])
        "resultado_fechado": dict | None, # resultado de resolve_lugar
        "fallback_ativado": bool,         # True = fechado falhou, usou aberto
    }
    """
    tipo          = criterio.get("tipo", "")
    tipo_criterio = criterio.get("tipo_criterio", "aberto")
    nome_esp      = criterio.get("nome_especifico") or ""
    raio_max_m    = int(criterio.get("raio_max_km", 1.0) * 1000)

    resultado_aberto: list[dict] = []
    resultado_fechado: dict | None = None
    fallback_ativado = False

    # ── Caminho aberto (Overpass) ──────────────────────────────────────────
    if tipo_criterio in ("aberto", "misto"):
        pois_all = fetch_pois_for_property(lat=lat, lon=lon, raios=raios_overpass)
        resultado_aberto = [
            p for p in (pois_all.get(tipo) or [])
            if p.get("distancia_m", 9999) <= raio_max_m
        ]

    # ── Caminho fechado (Nominatim + Overpass fuzzy) ───────────────────────
    if tipo_criterio in ("fechado", "misto") and nome_esp:
        resultado_fechado = resolve_lugar(nome_esp, lat, lon, raio_max_m)
        if resultado_fechado is None:
            log.warning(
                "[fetch_criterio] Fechado '%s' nao resolvido — ativando fallback para aberto",
                nome_esp,
            )
            fallback_ativado = True
            # Garante que o caminho aberto foi executado mesmo em critério "fechado"
            if tipo_criterio == "fechado":
                pois_all = fetch_pois_for_property(lat=lat, lon=lon, raios=raios_overpass)
                resultado_aberto = [
                    p for p in (pois_all.get(tipo) or [])
                    if p.get("distancia_m", 9999) <= raio_max_m
                ]

    return {
        "criterio": criterio,
        "resultado_aberto": resultado_aberto,
        "resultado_fechado": resultado_fechado,
        "fallback_ativado": fallback_ativado,
    }


# ---------------------------------------------------------------------------
# Nó 1: filter_properties
# ---------------------------------------------------------------------------

def filter_properties(state: PropVisionState) -> dict:
    """Aplica filtros objetivos (preço, quartos, modalidade, bairros)."""
    imoveis: list[dict] = state.get("imoveis_all") or _load_imoveis()
    filtros: dict = state.get("filtros") or {}

    log.info("[filter_properties] Iniciando — total imóveis: %d | filtros: %s", len(imoveis), filtros)

    resultado = []
    for imovel in imoveis:
        preco = imovel.get("preco", 0)
        quartos = imovel.get("quartos", 0)
        modalidade = imovel.get("modalidade", "")
        bairro = imovel.get("bairro", "")

        # Filtro de preço
        if filtros.get("preco_min") and preco < filtros["preco_min"]:
            continue
        if filtros.get("preco_max") and preco > filtros["preco_max"]:
            continue

        # Filtro de quartos (mínimo)
        if filtros.get("quartos") and quartos < filtros["quartos"]:
            continue

        # Filtro de modalidade
        if filtros.get("modalidade") and modalidade != filtros["modalidade"]:
            continue

        # Filtro de bairros (lista)
        bairros_filtro: list[str] = filtros.get("bairros") or []
        if bairros_filtro:
            bairros_norm = [b.strip().lower() for b in bairros_filtro]
            if bairro.lower() not in bairros_norm:
                continue

        resultado.append(imovel)

    log.info("[filter_properties] Resultado: %d/%d imóveis passaram nos filtros", len(resultado), len(imoveis))
    for im in resultado:
        log.debug("  [OK] %s | R$%s | %s q | %s", im.get("nome"), im.get("preco"), im.get("quartos"), im.get("bairro"))
    return {"imoveis_filtrados": resultado, "imoveis_all": imoveis}


# ---------------------------------------------------------------------------
# Nó 2: extract_criteria
# ---------------------------------------------------------------------------

def extract_criteria(state: PropVisionState) -> dict:
    """Extrai e classifica critérios via LLM (aberto / fechado / misto)."""
    query: str = state.get("query") or ""
    log.info("[extract_criteria] Query: %r", query[:120] if query else "(vazia)")

    if not query.strip():
        log.info("[extract_criteria] Sem texto livre — lista vazia")
        return {"criterios": {"criterios": []}}

    llm = _get_llm()
    structured_llm = llm.with_structured_output(CriteriosResponse)

    prompt = f"""Você é um especialista em análise de perfil imobiliário.
Analise o texto do usuário e produza uma lista unificada de critérios de proximidade.

TEXTO DO USUÁRIO:
"{query}"

## CLASSIFICAÇÃO POR tipo_criterio

### "aberto" — categoria genérica
O usuário quer qualquer instância de um tipo de local.
Exemplos: "perto de escolas", "quero um mercado próximo", "gosto de parques".
- nome_especifico = null
- peso base: declarado=5, inferido=3

### "fechado" — nome próprio específico
O usuário menciona um local por nome próprio sem mencionar a categoria.
Exemplos: "perto do Ibirapuera", "ao lado da USP", "próximo ao Hospital das Clínicas", "trabalho na paulista".
- nome_especifico = nome EXATO como o usuário disse
- tipo = categoria mais provável (parque, escola, etc.)
- peso base: 7
- obrigatorio = SEMPRE false

### "misto" — categoria + instância específica
O usuário menciona a categoria E uma instância preferida.
Exemplos: "escola, de preferência o Colégio São Luís", "mercado — de preferência um Pão de Açúcar".
- nome_especifico = nome da instância preferida
- peso base: 8
- obrigatorio = false

## INFERÊNCIAS IMPLÍCITAS DE ROTINA (origem="inferido")

### Hábitos declarados → critério aberto
- "faço academia", "vou à academia", "malho", "pratico musculação" → tipo="academia", aberto, raio_max_km=0.8
- "pedalo", "ando de bike", "uso bicicleta" → tipo="ciclovia", aberto, raio_max_km=0.8
- "tenho filho(s)", "criança(s)", "bebê" → tipo="escola", aberto, raio_max_km=0.8
- "tenho pet", "cachorro", "gato" → tipo="parque", aberto, raio_max_km=1.0
- "idoso", "mobilidade reduzida", "remédio controlado" → tipo="farmacia", aberto, raio_max_km=0.5

### Localização de trabalho/estudo → critério FECHADO (origem="declarado", peso=8)
Se o usuário indica onde trabalha ou estuda com nome de local/via/bairro:
- "trabalho na/em/próximo a [LUGAR]" → fechado, nome_especifico=[LUGAR], tipo=categoria_mais_proxima
- "meu trabalho fica em/perto de [LUGAR]" → idem
- "estudo na/em [LUGAR]" → fechado, tipo="escola"
- "trabalho no centro / na Faria Lima / na Paulista / no Itaim" → fechado com o nome da via/bairro
  - tipo="metro" se for avenida/região com metrô conhecido (Faria Lima, Paulista, Consolação, etc.)
  - tipo="escola" se for universidade/faculdade
  - tipo="parque" se for nome de parque

ATENÇÃO: localização de trabalho é SEMPRE origem="declarado" pois o usuário declarou
explicitamente — nunca trate como inferido.

### Horário de trabalho fixo sem local → critério aberto
- "trabalho cedo", "horário comercial", "uso metrô todo dia" → tipo="metro", aberto, raio_max_km=0.6, inferido

## PESOS DECLARADOS
- "essencial", "fundamental", "não abro mão" → peso=10, obrigatorio=true (apenas aberto)
- "preciso", "necessito" → peso=7, obrigatorio=false
- "prefiro", "gostaria" → peso=5, obrigatorio=false
- "seria legal", "bônus" → peso=3, obrigatorio=false
- Localização de trabalho sem qualificador → peso=8

## TIPOS aceitos: metro, escola, mercado, academia, farmacia, parque, ciclovia
## RAIOS padrão: metro=0.6, escola=0.8, mercado=0.5, academia=0.8, farmacia=0.5, parque=1.5, ciclovia=0.8

## REGRAS
- Não repita o mesmo tipo+nome_especifico
- Critérios fechados/mistos NUNCA têm obrigatorio=true
- Inferidos NUNCA têm obrigatorio=true
- Se declarado e inferido conflitam no mesmo tipo, use o declarado
- Localização de trabalho/estudo com nome próprio = fechado + declarado (não inferido)
"""

    response: CriteriosResponse = structured_llm.invoke(prompt)
    criterios = response.model_dump()

    # Garante invariantes de segurança
    for c in criterios["criterios"]:
        if c.get("origem") == "inferido":
            c["obrigatorio"] = False
        if c.get("tipo_criterio") in ("fechado", "misto"):
            c["obrigatorio"] = False

    log.info("[extract_criteria] %d criterio(s): %s",
             len(criterios["criterios"]),
             [(c["tipo"], c["tipo_criterio"], c["peso"]) for c in criterios["criterios"]])
    return {"criterios": criterios}


# ---------------------------------------------------------------------------
# Nó 3: fetch_pois
# ---------------------------------------------------------------------------

def fetch_pois(state: PropVisionState) -> dict:
    """
    Para cada imóvel e cada critério, roteia a busca:
      aberto  → Overpass
      fechado → Nominatim + fallback Overpass
      misto   → ambos

    Cada imóvel recebe 'criterios_resultados': list[dict] com resultado por critério.
    """
    imoveis: list[dict] = state.get("imoveis_filtrados") or []
    if not imoveis:
        log.info("[fetch_pois] Nenhum imóvel — pulando")
        return {"imoveis_com_pois": []}

    criterios_list: list[dict] = (state.get("criterios") or {}).get("criterios", [])

    # Raios Overpass: máximo entre padrão e critério do usuário (para cache eficiente)
    raios_overpass: dict[str, int] = dict(RAIOS_PADRAO)
    for c in criterios_list:
        tipo = c.get("tipo", "")
        raio_m = int(c.get("raio_max_km", 1.0) * 1000)
        if tipo in raios_overpass:
            raios_overpass[tipo] = max(raios_overpass[tipo], raio_m)

    log.info("[fetch_pois] %d imóvel(is), %d criterio(s)", len(imoveis), len(criterios_list))

    imoveis_com_pois = []
    for i, imovel in enumerate(imoveis):
        lat = imovel.get("lat")
        lon = imovel.get("lon")

        if lat is None or lon is None:
            log.warning("[fetch_pois] %s sem coordenadas", imovel.get("id"))
            imoveis_com_pois.append({**imovel, "criterios_resultados": []})
            continue

        log.debug("[fetch_pois] (%d/%d) %s", i + 1, len(imoveis), imovel.get("nome"))

        # ── Busca completa por categoria (para o frontend e compatibilidade) ──
        # fetch_pois_for_property usa cache — não gera chamada extra à API
        pois_completo = fetch_pois_for_property(lat=lat, lon=lon, raios=raios_overpass)
        resumo = {cat: len(lst) for cat, lst in pois_completo.items() if lst}
        log.info("[fetch_pois] (%d/%d) %s | categorias: %s", i + 1, len(imoveis), imovel.get("nome"), resumo)

        criterios_resultados: list[dict] = []
        for j, criterio in enumerate(criterios_list):
            cr = _fetch_criterio_result(criterio, lat, lon, raios_overpass)
            criterios_resultados.append(cr)

            tipo_c = criterio.get("tipo_criterio", "aberto")
            if tipo_c in ("fechado", "misto") and j < len(criterios_list) - 1:
                time.sleep(1.1)  # respeita rate-limit Nominatim
            elif j < len(criterios_list) - 1:
                time.sleep(0.1)

        imoveis_com_pois.append({
            **imovel,
            "pois": _filtrar_pois_frontend(pois_completo),   # ← sem ciclovia/praças
            "criterios_resultados": criterios_resultados,
        })

        if i < len(imoveis) - 1:
            time.sleep(0.5)

    return {"imoveis_com_pois": imoveis_com_pois}


# ---------------------------------------------------------------------------
# Nó 3b: extract_reference_locations
# ---------------------------------------------------------------------------

def extract_reference_locations(state: PropVisionState) -> dict:
    """
    Extrai locais de referência (trabalho, estudo) dos critérios fechados/mistos
    já geocodificados pelo nó fetch_pois.

    Lê `resultado_fechado` do primeiro imóvel que tiver cada critério resolvido
    e monta `locais_referencia` com lat/lon do lugar + importância (peso do critério).
    Não faz chamadas externas — reaproveta os dados já obtidos pelo Nominatim.
    """
    criterios_list: list[dict] = (state.get("criterios") or {}).get("criterios", [])
    imoveis: list[dict] = state.get("imoveis_com_pois") or []

    locais: list[dict] = []
    for i, criterio in enumerate(criterios_list):
        if criterio.get("tipo_criterio") not in ("fechado", "misto"):
            continue

        nome_esp = criterio.get("nome_especifico") or ""
        if not nome_esp:
            continue

        # Pega lat/lon do lugar a partir do primeiro imóvel que tenha o resultado resolvido
        for imovel in imoveis:
            crs = imovel.get("criterios_resultados") or []
            if i >= len(crs):
                continue
            rf = crs[i].get("resultado_fechado")
            if rf and rf.get("lat") and rf.get("lon"):
                locais.append({
                    "nome": nome_esp,
                    "display_name": rf.get("display_name", nome_esp),
                    "lat": rf["lat"],
                    "lon": rf["lon"],
                    "importancia": criterio.get("peso", 5),
                })
                log.info(
                    "[extract_ref_locations] '%s' → '%s' (%.4f, %.4f) importancia=%d",
                    nome_esp,
                    rf.get("display_name", "?")[:60],
                    rf["lat"], rf["lon"],
                    criterio.get("peso", 5),
                )
                break  # mesmo lugar para todos os imóveis

    log.info("[extract_ref_locations] %d local(is) de referência extraído(s)", len(locais))
    return {"locais_referencia": locais}


# ---------------------------------------------------------------------------
# Nó 3c: score_reference_locations
# ---------------------------------------------------------------------------

def score_reference_locations(state: PropVisionState) -> dict:
    """
    Calcula `score_locais_referencia` (0–100) por imóvel usando curva cúbica suave.

    Para cada imóvel, mede a distância Haversine até cada local de referência e
    aplica _score_distancia_referencia() (range 0–15km, muito mais amplo que POIs locais).
    O score final é média ponderada pela importância de cada local.

    Armazena por imóvel:
      - imovel["score_locais_referencia"]: int (0–100)
      - imovel["scores_detalhados"]["locais_referencia"]: dict com detalhe por local
    """
    locais: list[dict] = state.get("locais_referencia") or []
    imoveis: list[dict] = state.get("imoveis_com_pois") or []

    if not locais:
        log.info("[score_ref_locations] Nenhum local de referência — pulando")
        return {"imoveis_com_pois": imoveis}

    peso_total = sum(l["importancia"] for l in locais) or 1.0
    log.info("[score_ref_locations] %d local(is), peso_total=%.1f", len(locais), peso_total)

    for imovel in imoveis:
        lat = imovel.get("lat")
        lon = imovel.get("lon")
        if lat is None or lon is None:
            imovel["score_locais_referencia"] = 0
            continue

        score_pond = 0.0
        detalhes: dict[str, dict] = {}

        for local in locais:
            dist = _haversine_m(lat, lon, local["lat"], local["lon"])
            sc = _score_distancia_referencia(dist)
            peso_norm = local["importancia"] / peso_total
            score_pond += sc * peso_norm
            detalhes[local["nome"]] = {
                "distancia_m": int(dist),
                "score": round(sc * 100),
                "display_name": local.get("display_name", local["nome"]),
            }
            log.debug(
                "[score_ref_locations] %s → '%s': dist=%dm score=%d",
                imovel.get("nome", "?")[:30], local["nome"], int(dist), round(sc * 100),
            )

            # Propaga a distância Haversine canônica para criterios_resultados,
            # substituindo resultado_fechado.distancia_m (que é o ponto Overpass
            # mais próximo do imóvel, podendo ser muito menor que o commute real).
            for cr in imovel.get("criterios_resultados") or []:
                criterio_cr = cr.get("criterio", {})
                if (
                    criterio_cr.get("nome_especifico") == local["nome"]
                    and cr.get("resultado_fechado")
                ):
                    cr["resultado_fechado"]["distancia_commute_m"] = int(dist)

        imovel["score_locais_referencia"] = round(score_pond * 100)
        imovel.setdefault("scores_detalhados", {})
        imovel["scores_detalhados"]["locais_referencia"] = detalhes

    return {"imoveis_com_pois": imoveis}


# ---------------------------------------------------------------------------
# Nó 4: score_properties
# ---------------------------------------------------------------------------

def score_properties(state: PropVisionState) -> dict:
    """
    Calcula score 0–100 por imóvel iterando sobre criterios_resultados.

    Fórmula por tipo_criterio:
      aberto       → score_poi(melhor_aberto)
      fechado      → score_poi(fechado.distancia_m)  [fallback → score_poi(melhor_aberto)]
      misto        → 0.7 * score_fechado + 0.3 * score_aberto
      misto_fallback → score_poi(melhor_aberto)  [avisa no breakdown]

    Peso efetivo = peso * (0.7 se declarado | 0.3 se inferido)
    score_final  = Σ(pe * sub_score) / Σ(pe) * 100
    Eliminação: apenas aberto com obrigatorio=True e sem POI.
    """
    imoveis: list[dict] = state.get("imoveis_com_pois") or []
    criterios_list: list[dict] = (state.get("criterios") or {}).get("criterios", [])

    log.info("[score_properties] %d imóvel(is), %d criterio(s)", len(imoveis), len(criterios_list))

    if not imoveis:
        return {"imoveis_com_pois": []}

    if not criterios_list:
        log.info("[score_properties] Sem criterios — score neutro 50")
        return {"imoveis_com_pois": [
            {**im, "score": 50, "score_por_categoria": {}, "eliminado": False}
            for im in imoveis
        ]}

    pesos_efetivos = [
        c["peso"] * (0.7 if c.get("origem") == "declarado" else 0.3)
        for c in criterios_list
    ]
    total_peso = sum(pesos_efetivos) or 1.0

    resultado = []
    for imovel in imoveis:
        crs: list[dict] = imovel.get("criterios_resultados") or []
        score_total = 0.0
        score_por_categoria: dict[str, float] = {}
        eliminado = False

        for cr, pe in zip(crs, pesos_efetivos):
            criterio      = cr.get("criterio", {})
            tipo          = criterio.get("tipo", "")
            tipo_criterio = criterio.get("tipo_criterio", "aberto")
            nome_esp      = criterio.get("nome_especifico") or tipo
            raio_max_m    = int(criterio.get("raio_max_km", 1.0) * 1000)
            raio_ideal_m  = RAIOS_IDEAIS.get(tipo, raio_max_m // 2)
            obrigatorio   = criterio.get("obrigatorio", False)

            res_aberto  = cr.get("resultado_aberto") or []
            res_fechado = cr.get("resultado_fechado")
            fallback    = cr.get("fallback_ativado", False)

            label = nome_esp if tipo_criterio != "aberto" else tipo

            def _score_fechado() -> float:
                if not res_fechado:
                    return 0.0
                dist = res_fechado.get("distancia_m", 9999)
                # sim_score vem do Nominatim; amplificado em 1.5 mas limitado a 1.0
                sim  = min(res_fechado.get("sim_score", 1.0) * 1.5, 1.0)
                return _score_poi(dist, raio_ideal_m, raio_max_m) * sim

            def _score_aberto() -> float:
                if not res_aberto:
                    return 0.0
                melhor = min(res_aberto, key=lambda p: p.get("distancia_m", 9999))
                return _score_poi(melhor["distancia_m"], raio_ideal_m, raio_max_m)

            if tipo_criterio == "aberto":
                sub = _score_aberto()
                if sub == 0.0 and obrigatorio:
                    eliminado = True
                    log.info("[score_properties] ELIMINADO '%s' — '%s' obrigatorio nao atendido",
                             imovel.get("nome", "?")[:35], criterio.get("descricao", tipo))
                    break

            elif tipo_criterio == "fechado":
                if fallback:
                    sub = _score_aberto()  # fallback para aberto
                else:
                    sub = _score_fechado()

            else:  # misto
                if fallback:
                    sub = _score_aberto()
                else:
                    sub = 0.7 * _score_fechado() + 0.3 * _score_aberto()

            contrib = round(pe * sub * 100 / total_peso, 2)
            score_por_categoria[label] = contrib
            score_total += contrib

        if eliminado:
            continue

        score_pois = min(100, round(score_total))

        # Blende score de locais de referência (trabalho/estudo) se disponível.
        # Peso de 30%: locais de referência importam mas não sobrepõem os POIs locais.
        score_ref = imovel.get("score_locais_referencia")
        locais_ref = state.get("locais_referencia") or []
        if score_ref is not None and locais_ref:
            _PESO_REF = 0.30
            score_final = round(score_pois * (1 - _PESO_REF) + score_ref * _PESO_REF)
        else:
            score_final = score_pois

        log.debug(
            "[score_properties] %s → pois=%d ref=%s final=%d",
            imovel.get("nome", "?")[:35],
            score_pois,
            score_ref if score_ref is not None else "n/a",
            score_final,
        )
        resultado.append({
            **imovel,
            "score": score_final,
            "score_pois": score_pois,
            "score_por_categoria": score_por_categoria,
            "eliminado": False,
        })

    log.info("[score_properties] %d/%d sobreviveram", len(resultado), len(imoveis))
    return {"imoveis_com_pois": resultado}


# ---------------------------------------------------------------------------
# Nó 5: generate_breakdown
# ---------------------------------------------------------------------------

def generate_breakdown(state: PropVisionState) -> dict:
    """Gera breakdown por critério com origem explícita (aberto/fechado/misto/fallback)."""
    imoveis: list[dict]        = state.get("imoveis_com_pois") or []
    criterios_list: list[dict] = (state.get("criterios") or {}).get("criterios", [])
    query: str = state.get("query") or ""

    log.info("[generate_breakdown] %d imóvel(is)", len(imoveis))
    if not imoveis:
        return {"imoveis_com_pois": []}

    llm = _get_llm()
    structured_llm = llm.with_structured_output(BreakdownResponseV2)

    blocos: list[str] = []
    for imovel in imoveis:
        crs: list[dict] = imovel.get("criterios_resultados") or []
        score = imovel.get("score", 0)

        linhas: list[str] = []
        for cr in crs:
            criterio      = cr.get("criterio", {})
            tipo_c        = criterio.get("tipo_criterio", "aberto")
            nome_esp      = criterio.get("nome_especifico") or ""
            res_aberto    = cr.get("resultado_aberto") or []
            res_fechado   = cr.get("resultado_fechado")
            fallback      = cr.get("fallback_ativado", False)

            if tipo_c == "aberto":
                top3 = ", ".join(f"{p['nome']} ({p['distancia_m']}m)" for p in res_aberto[:3])
                linhas.append(f"  [{tipo_c}] {criterio.get('tipo')}: {top3 or 'nenhum encontrado'}")
            elif tipo_c == "fechado":
                if fallback:
                    alt = ", ".join(f"{p['nome']} ({p['distancia_m']}m)" for p in res_aberto[:2])
                    linhas.append(f"  [misto_fallback] '{nome_esp}' NAO localizado — alternativa: {alt or 'nenhuma'}")
                elif res_fechado:
                    # Usa distancia_commute_m (Haversine canônico) se disponível;
                    # evita mostrar distância do ponto Overpass mais próximo (pode ser enganoso)
                    dist_exibir = res_fechado.get("distancia_commute_m") or res_fechado.get("distancia_m", 0)
                    linhas.append(
                        f"  [fechado] '{nome_esp}' → '{res_fechado.get('display_name','?')[:50]}' "
                        f"a {dist_exibir}m (sim={res_fechado.get('sim_score',0):.2f})"
                    )
                else:
                    linhas.append(f"  [fechado] '{nome_esp}' nao localizado")
            else:  # misto
                if fallback:
                    alt = ", ".join(f"{p['nome']} ({p['distancia_m']}m)" for p in res_aberto[:2])
                    linhas.append(f"  [misto_fallback] '{nome_esp}' NAO localizado — alternativa: {alt or 'nenhuma'}")
                else:
                    top_ab = ", ".join(f"{p['nome']} ({p['distancia_m']}m)" for p in res_aberto[:2])
                    dist_ref = (
                        res_fechado.get("distancia_commute_m") or res_fechado.get("distancia_m", 0)
                        if res_fechado else 0
                    )
                    fechado_txt = (
                        f"'{res_fechado.get('display_name','?')[:40]}' a {dist_ref}m"
                        if res_fechado else "nao localizado"
                    )
                    linhas.append(
                        f"  [misto] {criterio.get('tipo')} | específico: {fechado_txt} | "
                        f"categoria: {top_ab or 'nenhum'}"
                    )

        bloco = (
            f"ID: {imovel['id']} | {imovel['nome']} | {imovel.get('bairro')} "
            f"| R${imovel.get('preco')} | Score: {score}/100\n"
            + "\n".join(linhas)
        )
        blocos.append(bloco)

    criterios_txt = json.dumps(criterios_list, ensure_ascii=False, indent=2)

    prompt = f"""Você é um especialista em mercado imobiliário de São Paulo.

PERFIL DO USUÁRIO: "{query}"

CRITÉRIOS AVALIADOS:
{criterios_txt}

Para cada imóvel, gere:

1. resumo: 1-2 frases sobre o fit geral (mencione score e pontos mais relevantes)

2. criterios_breakdown: uma entrada por critério com:
   - descricao: frase descrevendo o critério
   - atende: true se encontrado dentro do raio
   - obrigatorio: conforme o critério
   - origem: "declarado" ou "inferido"
   - tipo_criterio: "aberto" | "fechado" | "misto" | "misto_fallback"
   - detalhe:
     * aberto atendido      → "POI_NOME a Xm"
     * fechado atendido     → "NOME_ESPECÍFICO encontrado como DISPLAY_NAME a Xm"
     * misto atendido       → "NOME_ESPECÍFICO a Xm (específico) + POI_MAIS_PRÓXIMO a Ym (categoria)"
     * misto_fallback       → "⚠️ NOME_ESPECÍFICO não localizado. Considerado POI_ALTERNATIVO a Xm"
     * nao atendido         → "Nenhum encontrado nas proximidades"

IMÓVEIS:
{chr(10).join(blocos)}"""

    response: BreakdownResponseV2 = structured_llm.invoke(prompt)
    bd_map = {b.id: b for b in response.breakdowns}

    imoveis_final = []
    for imovel in imoveis:
        bd = bd_map.get(imovel["id"])
        if bd:
            crit_dicts = [c.model_dump() for c in bd.criterios_breakdown]
            breakdown = {
                "resumo": bd.resumo,
                "criterios": crit_dicts,
                "pontos_positivos": [c.descricao for c in bd.criterios_breakdown if c.atende],
                "pontos_negativos": [c.descricao for c in bd.criterios_breakdown if not c.atende],
            }
        else:
            log.warning("[generate_breakdown] Sem breakdown para %s", imovel.get("id"))
            breakdown = {
                "resumo": "Análise indisponível.",
                "criterios": [],
                "pontos_positivos": [],
                "pontos_negativos": ["Análise não gerada"],
            }
        imoveis_final.append({**imovel, "breakdown": breakdown})

    return {"imoveis_com_pois": imoveis_final}


# ---------------------------------------------------------------------------
# Nó 6: return_results
# ---------------------------------------------------------------------------

def return_results(state: PropVisionState) -> dict:
    """Ordena os imóveis por score decrescente e retorna a lista final.
    Imóveis com score 0 são excluídos do ranking.
    """
    imoveis: list[dict] = state.get("imoveis_com_pois") or []

    visiveis = [im for im in imoveis if im.get("score", 0) > 0]
    excluidos = len(imoveis) - len(visiveis)
    if excluidos:
        log.info("[return_results] %d imóvel(is) com score=0 removido(s) do ranking", excluidos)

    ordenados = sorted(visiveis, key=lambda x: x.get("score", 0), reverse=True)

    if not ordenados:
        log.info("[return_results] Nenhum imóvel para retornar")
    else:
        log.info("[return_results] Ranking final (%d imóveis):", len(ordenados))
        for pos, im in enumerate(ordenados, 1):
            log.info("  #%d score=%-3d | %s | %s", pos, im.get("score", 0), im.get("nome", "?")[:40], im.get("bairro", "?"))

    return {"resultados": ordenados}


def _filtrar_pois_frontend(pois: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """
    Filtra os POIs para exibição no frontend:
    - Remove categorias pouco visuais (ciclovia — são segmentos de via, não pontos)
    - Limita a 3 POIs por categoria para não poluir o mapa
    """
    _CATEGORIAS_FRONTEND = {"escola", "mercado", "metro", "academia", "farmacia", "parque"}
    return {
        cat: lst[:3]
        for cat, lst in pois.items()
        if cat in _CATEGORIAS_FRONTEND and lst
    }
