# Data Pilot

Painel de vendas em Python com **Streamlit** e **Plotly** integrado a um agente de IA via **OpenRouter** com **chamada de ferramentas (Tool Calling)** — sem framework de agentes.

> **Regra de ouro:** o Python calcula, a IA só explica.  
> O modelo de linguagem nunca inventa números: ele escolhe qual função Python chamar, recebe o valor exato calculado pelo `pandas` e explica o resultado em português.

---

## O que o projeto faz

A aplicação possui dois menus na barra lateral:

1. **Painel de Vendas**
   - Filtros por **categoria** e **período de datas**.
   - KPIs de pedidos concluídos: **Receita Total**, **Pedidos Concluídos**, **Ticket Médio**, **Clientes Únicos**, **Receita Média / Cliente (ARPU)**.
   - KPI de qualidade: **Taxa de Cancelamento** (pedidos cancelados sobre o total de pedidos do recorte).
   - Gráfico interativo de **Receita por Mês** (Plotly).
   - Gráfico interativo de **Top 5 Cidades que Mais Vendem** (Plotly).
   - Visualização em tabela da amostra filtrada dos dados limpos.

2. **Conversa com os Dados**
   - Chat em linguagem natural em português.
   - Botões com perguntas sugeridas para demonstração rápida.
   - O modelo gratuito do OpenRouter (`openrouter/free`) decide sozinho qual ferramenta Python chamar.
   - Expander transparente (**Ver cálculo executado pelo Python**) exibindo a função chamada, os parâmetros usados e o resultado exato — garantindo que os números do chat batem com os do painel.

---

## Origem dos dados

Os dados brutos ficam em `data/raw/sales.csv` e são **sintéticos (fictícios)**, gerados de forma reprodutível por `scripts/generate_raw_data.py` para simular o histórico anual (2025) de vendas de uma loja online de varejo brasileira.

O arquivo bruto inclui inconsistências propositais para exercitar a etapa de limpeza:
- Linhas duplicadas (`order_id` repetido);
- Datas em formatos mistos (`YYYY-MM-DD` e `DD/MM/YYYY`);
- Status fora de padrão (`CONCLUIDO`, ` completed `, `CANCELADO`, `pending`, etc.);
- Espaços extras em categorias e cidades.

Após rodar `src/prepare_data.py`, o arquivo limpo é salvo em `data/processed/sales_clean.csv` com `;` como separador e `,` como decimal, e lido pela aplicação exatamente nesse mesmo formato.

---

## Estrutura do projeto

```text
data-pilot/
├── app.py                        # Interface Streamlit (Painel + Chat)
├── requirements.txt              # Dependências Python
├── .env.example                  # Modelo das variáveis de ambiente
├── .gitignore                    # Protege .env e arquivos temporários
├── data/
│   ├── raw/
│   │   └── sales.csv             # Base bruta (gerada por script)
│   └── processed/
│       └── sales_clean.csv       # Base limpa (sep=';' e decimal=',')
├── docs/
│   ├── chat.png                  # Print da conversa respondida com tool calling
│   └── README.md                 # Guia para adicionar mais prints do app
├── scripts/
│   └── generate_raw_data.py      # Gerador reprodutível de data/raw/sales.csv
├── src/
│   ├── __init__.py
│   ├── prepare_data.py           # Camada 1: limpeza e padronização com pandas
│   ├── metrics.py                # Camada 2: funções determinísticas de métricas
│   ├── tools.py                  # Camada 4: schemas e registro das ferramentas
│   └── agent.py                  # Camada 5: cliente OpenRouter (tool calling)
└── tests/
    └── test_metrics.py           # Testes automatizados da base, métricas e chat
```

---

## Como instalar, configurar e rodar

### 1. Clone o repositório e entre na pasta

```bash
git clone https://github.com/SEU_USUARIO/data-pilot.git
cd data-pilot
```

### 2. Crie e ative um ambiente virtual (recomendado)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

### 4. Configure o arquivo `.env`

Crie uma conta gratuita no [OpenRouter](https://openrouter.ai/), gere sua API key e copie o arquivo de exemplo:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**
```bash
cp .env.example .env
```

Edite o `.env` com a sua chave:

```env
OPENROUTER_API_KEY=sk-or-v1-sua-chave-aqui
OPENROUTER_MODEL=openrouter/free
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1/chat/completions
```

> **Importante:** o `.env` está no `.gitignore` e nunca deve ser enviado para o GitHub. Apenas o `.env.example` é versionado.

### 5. Gere/limpe os dados (opcional — os arquivos já acompanham o projeto)

```bash
python scripts/generate_raw_data.py
python -m src.prepare_data
```

### 6. Execute o aplicativo

Rode sempre com `streamlit run` (e não com `python app.py`):

```bash
streamlit run app.py
```

### 7. Execute os testes automatizados (opcional)

```bash
python -m unittest discover -s tests -v
```

---

## Ferramentas disponíveis para o modelo (Tool Calling)

Todas as ferramentas estão definidas em `src/tools.py` e apontam diretamente para funções de `src/metrics.py`.

| Ferramenta | Descrição | Parâmetros opcionais |
|---|---|---|
| `get_total_revenue` | Receita total de pedidos concluídos (R$) | `category`, `start_date`, `end_date` |
| `get_total_orders` | Quantidade de pedidos concluídos | `category`, `start_date`, `end_date` |
| `get_average_ticket` | Ticket médio (receita / pedidos concluídos) | `category`, `start_date`, `end_date` |
| `get_unique_customers` | Clientes únicos com pedidos concluídos | `category`, `start_date`, `end_date` |
| `get_cancellation_rate` | Taxa de cancelamento (%) sobre o total de pedidos | `category`, `start_date`, `end_date` |
| `get_average_revenue_per_customer` | **Melhoria:** receita média por cliente único (ARPU) | `category`, `start_date`, `end_date` |
| `get_monthly_revenue` | Série histórica de receita e pedidos por mês | `category`, `start_date`, `end_date` |
| `get_top_cities` | **Melhoria:** ranking das cidades que mais vendem | `top_n` (padrão 5), `category`, `start_date`, `end_date` |
| `get_revenue_by_category` | Comparativo de receita e pedidos por categoria | `start_date`, `end_date` |

> Modelos gratuitos no OpenRouter podem variar de velocidade ou atingir limite temporário de uso (HTTP 429). Caso troque o `OPENROUTER_MODEL`, confira se o modelo selecionado oferece suporte a **tool calling**.

---

## Melhorias implementadas sobre o fluxo base

Este projeto inclui evoluções nas quatro frentes sugeridas no desafio:

1. **Métrica nova:** `get_average_revenue_per_customer` (Receita Média por Cliente / ARPU), exibida no painel e disponível como ferramenta no chat.
2. **Gráfico novo:** ranking horizontal interativo das **Top 5 cidades que mais vendem** no Plotly (`get_top_cities_df`).
3. **Intenções novas com parâmetros:** todas as ferramentas aceitam filtros opcionais de **categoria** e **período de datas** (`start_date` e `end_date`), permitindo perguntas como *"Qual foi a receita de Eletrônicos entre 2025-07-01 e 2025-12-31?"*.
4. **Portfólio e confiabilidade:** README completo, expander de auditoria dos cálculos no chat e suíte de testes automatizados em `tests/test_metrics.py`.

---

## Evidências (Prints)

### Conversa com os Dados (Tool Calling via OpenRouter)

![Conversa com os Dados](docs/chat.png)

> Os números retornados pelo chat (`R$ 98.614,45` de receita total e `R$ 396,04` de ticket médio em `249` pedidos concluídos) batem exatamente com as funções de cálculo em `src/metrics.py`.

Para adicionar o print do painel, salve a captura como `docs/painel.png` seguindo [`docs/README.md`](docs/README.md).

---

## Checklist antes de publicar

- [x] `.env` está no `.gitignore` e apenas `.env.example` é versionado
- [x] Cálculos do painel e do chat compartilham exatamente as mesmas funções em `src/metrics.py`
- [x] Testes automatizados passando (`python -m unittest discover -s tests -v`)
- [x] Todos os arquivos e pastas citados neste README existem e possuem conteúdo
- [x] Print do chat salvo em `docs/chat.png`
- [ ] Adicionar print do painel em `docs/painel.png` (opcional, recomendado)
- [ ] Publicar em repositório público no GitHub com nome legível, em minúsculas e sem acento (ex.: `data-pilot`)
