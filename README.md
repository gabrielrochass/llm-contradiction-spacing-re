# A Distância Importa? Avaliando a Sensibilidade de LLMs ao Espaçamento de Contradições em Especificações de Requisitos

Trabalho final da disciplina **CIN0162 — Análise e Especificação Avançada de Requisitos de Sistemas**, CIn/UFPE, 2026.2.  
Profª Drª Edna Dias Canedo.

**Artigo:** [Overleaf](#) | **Apresentação:** 01/dez/2026

## Resumo

Modelos de linguagem (LLMs) são cada vez mais usados para detectar defeitos em especificações de requisitos. Este trabalho investiga se a **distância entre dois requisitos contraditórios** no prompt afeta a capacidade de detecção — e descobre que a pergunta sobre distância é secundária frente a um problema mais fundamental: **a detecção em lote simplesmente não funciona**.

## Pergunta de pesquisa

> Como a distância entre dois requisitos contraditórios, e o número de requisitos enviados por chamada, afetam a capacidade de um LLM de localizá-los em uma especificação?

## O que fizemos

### Corpus

Construímos uma especificação sintética para o sistema **MediSched** (agendamento ambulatorial):
- **120 requisitos** base, em inglês, organizados em 10 categorias
- **36 variantes defeituosas** (12 ambiguidade, 12 incompletude, 12 inverificabilidade)
- **8 pares contraditórios** (contradição relacional — nenhum dos dois é defeituoso isoladamente)

### Experimentos

Executamos **1.629 chamadas reais** a 3 LLMs via OpenRouter:

| Experimento | O que testa | Runs/modelo |
|-------------|-------------|-------------|
| **T2** (principal) | Detecção de contradição com separação de 1 a 119 itens em lotes de 120 | 160 |
| **T1** (apoio) | Detecção de defeitos intrínsecos variando tamanho do lote e posição | 108 |
| **6 Controles** | Falso alarme, teto (N=1), token marcador, viés de rótulo, abstenção | 227 |
| **T2_PAIR** (validação) | Mesmos pares contraditórios, mas enviados sozinhos (N=2) | 48 |

### Modelos

| Modelo | Família | Parâmetros |
|--------|---------|------------|
| Mistral Nemo | Mistral AI | 12B denso |
| Llama 3.1 8B Instruct | Meta | 8B denso |
| DeepSeek V4 Flash | DeepSeek | 284B MoE (13B ativos) |

## Resultados principais

### 1. Falso alarme domina

Os modelos **fabricam contradições em lotes limpos** (sem nenhum defeito presente):

| Modelo | Taxa de falso alarme (N=120) |
|--------|------------------------------|
| Llama 3.1 8B | 100% |
| Mistral Nemo | 100% |
| DeepSeek V4 Flash | 82,5% |

### 2. Sem efeito de distância

Não há tendência monotônica entre separação e taxa de acerto. Hit rates ficam entre 0–34% sem padrão claro. A pergunta sobre distância é irrelevante quando a tarefa base falha.

![T2 por separação](figs/fig_t2_separation.png)

### 3. Modelos sabem — mas só isolados

O controle T1_ISO (N=1, requisito isolado) mostra que DeepSeek e Mistral **acertam 83–100%** quando avaliam um único requisito. O desempenho colapsa para 0–25% em lotes.

### 4. Análise por pares recupera a performance

O experimento T2_PAIR (N=2) é o achado mais forte:

| Modelo | Hit rate lote (N=120) | Hit rate pares (N=2) | Melhoria |
|--------|----------------------|---------------------|----------|
| Mistral Nemo | 6–31% | **100%** | +69–94 pp |
| DeepSeek V4 Flash | 9–34% | **94%** | +60–85 pp |
| Llama 3.1 8B | 0–6% | **100%** | +94–100 pp |

### 5. Recomendação prática

**Não envie especificações inteiras em um único prompt para detecção de contradições.** Analise pares de requisitos individualmente. A abordagem pair-wise recupera quase toda a capacidade de detecção perdida pelo batching.

## Estrutura do repositório

```
corpus/                          Corpus MediSched
  base_requirements.json           120 requisitos base
  defect_variants.json             36 variantes defeituosas
  contradiction_pairs.json         8 pares contraditórios
runs/                            Dados do experimento
  runs.jsonl                       Manifesto principal (495 runs)
  runs_pairwise.jsonl              Manifesto pair-wise T2 (48 runs)
  runs_pairwise_t1.jsonl           Manifesto pair-wise T1 (64 runs)
  results_*.jsonl                  Respostas brutas (uma por modelo)
  *.csv                            Tabelas de métricas
scripts/                         Pipeline
  build_runs.py                    Gera manifesto principal
  build_pairwise.py                Gera manifesto pair-wise T2
  build_pairwise_t1.py             Gera manifesto pair-wise T1
  collect.py                       Coletor (OpenRouter, retomável)
  analyze.py                       Scoring, CSVs, figuras
  make_tables.py                   CSV → tabelas LaTeX
  simulate.py                      Dados sintéticos para validação
  extended_analysis.py             Spearman, Cohen's kappa, parse fail
paper/                           Artigo
  main.tex                         Artigo completo (formato SBC)
  references.bib                   21 referências
  tables/                          12 tabelas LaTeX geradas
figs/                            Figuras geradas
PROTOCOLO.md                     Protocolo experimental detalhado
```

## Reprodução

### Pré-requisitos

- Python 3.10+
- matplotlib (apenas para figuras)
- Chave de API do OpenRouter

### Pipeline completo

```bash
# 1. Gerar manifesto
python scripts/build_runs.py

# 2. Coletar dados (requer LLM_API_KEY)
export LLM_API_KEY=sk-or-...
python scripts/collect.py --provider openrouter --model mistralai/mistral-nemo --rpm 30
python scripts/collect.py --provider openrouter --model meta-llama/llama-3.1-8b-instruct --rpm 30
python scripts/collect.py --provider openrouter --model deepseek/deepseek-v4-flash-0731 --rpm 30

# 3. Analisar
python scripts/analyze.py
python scripts/make_tables.py

# 4. Pair-wise (opcional)
python scripts/build_pairwise.py
python scripts/collect.py --provider openrouter --model mistralai/mistral-nemo --runs-file runs/runs_pairwise.jsonl --rpm 30
```

## Autores

- **Eduardo Alves Pinto Vilar de Oliveira** (eapvo@cin.ufpe.br)
- **Gabriel Rocha Souza Silva** (grss@cin.ufpe.br)

## Licença

MIT
