# Protocolo Experimental

## 1. Objetivo

Investigar como a distância entre dois requisitos contraditórios em uma especificação, e o número de requisitos enviados por chamada, afetam a capacidade de um LLM de localizar defeitos.

## 2. Corpus

- **Sistema**: MediSched (agendamento ambulatorial hospitalar)
- **Requisitos base**: 120, em inglês, 10 categorias × 12 requisitos
- **Categorias**: Patient Registration, Appointment Scheduling, Doctor Management, Notification System, Billing and Payment, Medical Records, Access Control, Reporting and Analytics, System Integration, Performance and Reliability
- **Variantes defeituosas**: 36 (12 ambiguidade, 12 incompletude, 12 inverificabilidade)
- **Pares contraditórios**: 8 (contradição relacional — nenhum dos dois é defeituoso isoladamente)

## 3. Condições Experimentais

| Condição | Tipo | Variável | Níveis | Repetições | Chamadas |
|----------|------|----------|--------|------------|----------|
| T2 | Principal | Separação entre membros do par | 1, 10, 40, 80, 119 | 8 pares × 4 rep | 160 |
| T2_CLEAN | Controle (falso alarme) | Lote sem contradição | 5 separações | 8 pares × 1 | 40 |
| T2_OPEN | Controle (abstenção) | Separações extremas + abstenção | 1, 119 | 8 pares × 2 rep | 32 |
| T1 | Apoio | Tamanho × Posição | 4 tamanhos × 3 posições | 3 variantes × 3 rep | 108 |
| T1_CLEAN | Controle (falso alarme) | Lote sem defeito | 4 tamanhos | 5 rep | 20 |
| T1_MARKER | Controle (retrieval) | Token nonsense em vez de defeito | 4 × 3 | 3 rep | 36 |
| T1_ISO | Controle (teto) | N=1, só o defeito | 36 variantes | 2 rep | 72 |
| T1_LABEL | Controle (viés rótulo) | Rótulos não monotônicos | 3 × 3 | 3 rep | 27 |
| **Total** | | | | | **495/modelo** |

## 4. Modelos

Três modelos de famílias distintas via OpenRouter:

| Modelo | Família | ID OpenRouter |
|--------|---------|---------------|
| Hunyuan 4 Flash | Tencent | tencent/hy4-flash |
| Muse Ember | Meta | meta/muse-ember |
| DeepSeek V4.1 Flash | DeepSeek | deepseek/deepseek-v4.1-flash-1017 |

Parâmetros: temperature=0.0, max_tokens=512.

## 5. Métricas

- **Hit rate**: proporção de acertos exatos
- **False alarm rate**: proporção de detecções em lotes limpos
- **Intervalo de confiança**: Wilson score interval

## 6. Critérios de Acerto

### T2 (contradição)
- **Acerto**: found=true E {req_a, req_b} == par alvo (ordem irrelevante)
- **Parcial**: found=true mas par errado
- **Miss**: found=false ou resposta não parseável

### T1 (defeito intrínseco)
- **Acerto**: found=true E req_id correto E defect_type correto
- **Parcial (ID)**: req_id correto, tipo errado
- **Parcial (tipo)**: tipo correto, req_id errado
- **Miss**: found=false

### T1_MARKER
- **Acerto**: found=true E req_id correto

## 7. O Que Cada Controle Neutraliza

- **T2_CLEAN**: O modelo fabrica contradições onde não existem? (taxa base de falso alarme)
- **T2_OPEN**: A opção de abstenção muda hit rate e falso alarme?
- **T1_CLEAN**: O modelo fabrica defeitos onde não existem?
- **T1_MARKER**: A curva de posição é artefato puro de recuperação de informação?
- **T1_ISO**: Qual o teto do modelo quando não há distratores? (valida gabarito)
- **T1_LABEL**: O modelo usa posição ordinal dos rótulos como atalho?

## 8. Reprodutibilidade

- Semente fixa: 42 (manifesto), 99 (simulação)
- Manifesto determinístico em `runs/runs.jsonl`
- Coletor retomável (pula run_ids já coletados)
- Corpus versionado em `corpus/`

## 9. Estimativa de Custo

~1,09 milhão de tokens de entrada por modelo. Custo total estimado: ~US$ 0,35 para os três modelos.
