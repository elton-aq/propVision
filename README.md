# PropVision

Agente de IA para busca e ranqueamento inteligente de imóveis com dados reais de pontos de interesse.

## Sobre o projeto

PropVision é um sistema de análise imobiliária que combina texto livre do usuário com dados geoespaciais reais para ranquear imóveis por aderência ao perfil de vida declarado. Em vez de filtros estáticos de preço e quartos, o sistema interpreta intenções — "trabalho na Faria Lima", "tenho dois filhos", "pedalo todo dia" — e traduz isso em critérios de proximidade ponderados, buscados em tempo real no OpenStreetMap.

O diferencial é a classificação tríplice de critérios: **abertos** (qualquer escola próxima), **fechados** (o Colégio São Luís especificamente) e **mistos** (escola, de preferência o Colégio São Luís), cada um com lógica de busca, fallback e pontuação própria. Isso permite que o sistema lide com ambiguidade da linguagem natural sem precisar pedir que o usuário preencha formulários rígidos.

---

## Stack utilizada

| Tecnologia | Papel no sistema |
|---|---|
| **FastAPI** | Framework HTTP do backend; expõe os endpoints REST consumidos pelo frontend |
| **LangGraph** | Orquestra o pipeline de análise como um grafo de nós com estado compartilhado |
| **LangChain Anthropic** | Wrapper para chamar o Claude com structured output (schemas Pydantic) |
| **Claude Haiku 4.5** (Anthropic) | LLM responsável pela extração de critérios e geração dos breakdowns textuais |
| **Overpass API** (OpenStreetMap) | Busca POIs (escolas, mercados, metrô, etc.) próximos a cada imóvel em tempo real |
| **Nominatim** (OpenStreetMap) | Geocodifica nomes próprios citados pelo usuário ("Ibirapuera", "USP", "Faria Lima") |
| **Leaflet.js** | Renderiza o mapa interativo no frontend com pins de imóveis e POIs |
| **Pydantic v2** | Define e valida os schemas de critérios, breakdowns e modelos de request/response |
| **httpx** | Cliente HTTP assíncrono usado para todas as chamadas a Overpass e Nominatim |
| **python-dotenv** | Carrega variáveis de ambiente do arquivo `.env` |
| **uvicorn** | Servidor ASGI para rodar o FastAPI |

---

## Como o sistema funciona

### Fluxo do LangGraph

O pipeline é um grafo linear com uma aresta condicional de curto-circuito:

<p align="center">
  <img src="fluxo.png" width="520" alt="Fluxo do pipeline PropVision" />
</p>

Cada nó recebe o estado completo e retorna apenas os campos que altera. O estado é um `TypedDict` compartilhado entre todos os nós.

### Extração e classificação de critérios

O nó `extract_criteria` envia o texto livre do usuário ao Claude com um prompt detalhado que instrui o modelo a produzir uma lista de objetos `Criterio`. Cada critério recebe:

- **`tipo_criterio`**: classifica o critério em um de três tipos:
  - `aberto` — o usuário quer qualquer instância de uma categoria ("perto de escolas")
  - `fechado` — o usuário cita um nome próprio sem mencionar a categoria ("próximo ao HC")
  - `misto` — o usuário menciona a categoria e uma instância preferida ("escola, de preferência o Colégio X")
- **`origem`**: `declarado` (o usuário disse explicitamente) ou `inferido` (deduzido do contexto, ex: "tenho filhos" → escola)
- **`peso`**: importância de 1 a 10, calibrada por qualificadores linguísticos ("essencial"=10, "seria legal"=3) e pelo tipo de critério (fechado base 7, aberto base 5, inferido base 3)
- **`obrigatorio`**: `true` apenas para critérios abertos declarados como essenciais; nunca para inferidos ou fechados
- **`raio_max_km`**: distância máxima aceitável, com padrões por categoria (metrô 600 m, parque 3 km, etc.)

Após retornar do LLM, o nó reforça invariantes de segurança: inferidos e fechados/mistos nunca ficam com `obrigatorio=True`, independente do que o modelo retornou.

### Lógica de scoring

O nó `score_properties` itera sobre `criterios_resultados` de cada imóvel e calcula um sub-score por critério, combinados em score final ponderado:

**Peso efetivo** = `peso × 0.7` se `origem=declarado`, `peso × 0.3` se `origem=inferido`. Critérios declarados têm mais de 2× o peso de inferidos com o mesmo valor nominal.

**Sub-score por tipo_criterio:**
- `aberto` → `score_poi(distancia_melhor_poi, raio_ideal, raio_max)`
- `fechado` → `score_poi(distancia_resultado_nominatim) × min(sim_score × 1.5, 1.0)` — o score de similaridade semântica penaliza matches fracos
- `fechado` com fallback (Nominatim falhou) → usa melhor POI aberto da categoria
- `misto` → `0.7 × score_fechado + 0.3 × score_aberto`
- `misto_fallback` → usa apenas score aberto

**`score_poi(dist, ideal, max)`** retorna 1.0 se `dist ≤ ideal`, decai linearmente até 0.0 em `dist = max`, e 0.0 acima disso. Raios ideais e máximos são calibrados por categoria.

**Eliminação**: apenas critérios `aberto + obrigatorio=True` eliminam o imóvel quando nenhum POI é encontrado.

**Score final** = `score_pois × 0.70 + score_locais_referencia × 0.30` (quando há locais de referência como trabalho/estudo). O `score_locais_referencia` usa uma curva `t^1.5` que diferencia bem distâncias intermediárias de commute (0–15 km).

### Busca de POIs: Overpass e Nominatim

**Overpass** é usado para critérios `aberto` e como componente do `misto`. Uma única query OverpassQL busca todas as categorias (escola, mercado, metrô, academia, farmácia, parque, ciclovia) de uma vez por imóvel, com raios por categoria. O resultado é cacheado por 7 dias em `data/.poi_cache.json` para evitar re-consultas entre sessões.

**Nominatim** é usado para critérios `fechado` e `misto`, quando o usuário cita um nome próprio. O fluxo é:
1. Geocodifica o nome via Nominatim com busca progressivamente mais ampla ("X, São Paulo, Brasil" → "X, Brasil" → "X")
2. Escolhe o melhor candidato por similaridade semântica de tokens (sem embeddings — funciona offline)
3. Como fallback, executa uma busca fuzzy por nome na Overpass dentro do raio do imóvel
4. Combina os candidatos num ranking `sim_score × (1 - 0.4 × dist_normalizada)` para privilegiar tanto relevância semântica quanto proximidade

Se o Nominatim não encontrar nada com similaridade ≥ 0.2, o critério é marcado como `fallback_ativado=True` e usa os POIs da categoria como substituto.

O resultado do Nominatim é cacheado permanentemente em `data/.places_cache.json` (nomes de lugares raramente mudam).

### Relação entre filtros do onboarding e critérios da query

Os **filtros do onboarding** (preço, quartos, modalidade, bairros) são filtros objetivos aplicados no nó `filter_properties` antes de qualquer chamada externa. São binários — o imóvel passa ou não passa. Imóveis que não passam não chegam ao LLM nem à Overpass.

Os **critérios extraídos da query** são subjetivos e graduais — influenciam o score mas, salvo `obrigatorio=True`, não eliminam imóveis. Isso permite que imóveis com score baixo em certos critérios ainda apareçam no ranking, ao invés de serem silenciosamente descartados.

---

## APIs externas

### Overpass API
API de consulta ao banco de dados do OpenStreetMap. Permite buscar elementos geoespaciais (nós, vias, relações) dentro de um raio de coordenadas. **Não requer autenticação.** Deve-se respeitar fair use: o sistema usa timeout de 40 s e o `User-Agent` identifica a aplicação.

### Nominatim
Serviço de geocodificação do OpenStreetMap. Converte strings de texto ("Parque Ibirapuera", "Avenida Paulista") em coordenadas geográficas. **Não requer autenticação**, mas impõe limite de 1 requisição/segundo por IP. O sistema respeita esse limite com `time.sleep(1.1)` entre chamadas.

### Anthropic (Claude)
API de LLM da Anthropic. Usada em dois nós: `extract_criteria` (extrai critérios estruturados do texto com `with_structured_output`) e `generate_breakdown` (gera resumos textuais por imóvel). **Requer autenticação via `ANTHROPIC_API_KEY`**. O modelo usado é `claude-haiku-4-5` com `temperature=0` para respostas determinísticas.

---

## Como rodar o projeto

### Pré-requisitos

- Python 3.11+
- Acesso à internet (para Overpass, Nominatim e Anthropic)
- Chave de API da Anthropic

### 1. Crie o ambiente virtual

```bash
python -m venv .venv
```

Ative o ambiente:
```bash
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Configure as variáveis de ambiente

Crie um arquivo `.env` na raiz do projeto:

```env
ANTHROPIC_API_KEY=sk-ant-...
```

A única variável obrigatória é `ANTHROPIC_API_KEY`. As APIs do OpenStreetMap (Overpass e Nominatim) não requerem chave.

### 4. Inicie o backend

```bash
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

O servidor estará disponível em `http://127.0.0.1:8000`.

### 5. Acesse o frontend

Abra o navegador em:

```
http://127.0.0.1:8000/app
```

A interface de onboarding aparecerá automaticamente.

### 6. Documentação interativa da API

A documentação OpenAPI (Swagger) está disponível em:

```
http://127.0.0.1:8000/docs
```

---

## Endpoints da API

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/imoveis` | Lista imóveis brutos sem processamento |
| `GET` | `/bairros` | Lista bairros disponíveis na base |
| `POST` | `/analyze` | Executa o pipeline completo e retorna imóveis ranqueados |
| `POST` | `/analyze/refine` | Reexecuta com nova query, reutilizando os filtros da última sessão |
| `GET` | `/cache/stats` | Estatísticas do cache de POIs |
| `POST` | `/cache/purge` | Remove entradas expiradas do cache |
| `DELETE` | `/cache/invalidate` | Invalida o cache de um imóvel específico por coordenadas |

---

## Estrutura de arquivos

```
.
├── main.py                     # Entrypoint FastAPI: rotas, modelos de request/response, inicialização
├── requirements.txt            # Dependências Python com versões fixadas
├── logger_config.py            # Configuração centralizada de logging com saída UTF-8
│
├── agent/
│   ├── graph.py                # Definição e compilação do grafo LangGraph
│   ├── nodes.py                # Implementação de todos os nós do grafo (lógica principal)
│   └── state.py                # TypedDict do estado compartilhado entre os nós
│
├── services/
│   ├── overpass.py             # Cliente Overpass API + Nominatim: busca POIs e geocodifica lugares
│   ├── poi_cache.py            # Cache persistente de POIs com TTL de 7 dias (memória + arquivo JSON)
│   ├── geocoder.py             # Geocodificação de endereços via Nominatim com cache duplo
    └── normalizer.py           # Normaliza schemas externos de bases de imóveis para o schema interno
│
├── data/
│   ├── imoveis.json            # Base de imóveis de São Paulo (schema interno)
│   ├── .poi_cache.json         # Cache persistente de POIs gerado em runtime (TTL 7 dias)
│   └── .places_cache.json      # Cache permanente de geocodificação de nomes próprios
│
└── frontend/
    └── index.html              # SPA completo (onboarding + mapa Leaflet + cards de resultado)
```
