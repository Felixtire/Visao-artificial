# Validação de campo da profundidade (Etapa 4) — protocolo e modelo de registro

**Projeto:** Óculos Assistivos com Percepção Espacial 3D — MVP  
**Data:** 20/12/2026  
**Status:** **PENDENTE de coleta presencial** (a validação física com fita métrica não pode ser feita pelo agente).  
**Ferramentas prontas:** `scripts/semana5/validar_profundidade_campo.py` e `src/oculos_assistivos/depth/validation.py`.  
**Custo:** R$ 0 — modelos locais, script e CSV/JSON locais.

> Aviso: a profundidade monocular é uma **estimativa aproximada**. Este protocolo mede o erro do modelo para decidir o padrão do MVP; em nenhuma hipótese ele autoriza tratar o caminho como livre ou seguro. A recomendação de bengala/cão-guia continua válida.

---

## 1. Objetivo e critérios de aceite

| Critério | Meta | Como é medido |
|---|---|---|
| Erro métrico em 0,7–3,0 m | mediana ≤ 30% | `erro_rel_pct` por alvo vs fita métrica (`--modo distancia`) |
| Concordância de ordenação entre terços (esquerda/frente/direita) | ≥ 80% exata | comparação `ordem_manual` × `ordem_modelo` (`--modo ordenacao`) |
| Amostra mínima para decisão | ≥ 6 medições de distância **e** ≥ 6 de ordenação por modelo | campo `coleta_suficiente_para_decisao` do resumo |

O resumo (`--modo analisar`) marca `pronto_para_meta` por modelo quando os três critérios são atendidos. Para o modo relativo (`dav2_small`, `midas_small`) a distância em metros não existe; mede-se apenas a ordenação e a monotonicidade da profundidade bruta vs fita.

---

## 2. Materiais e cuidados

- Notebook com o projeto e webcam (mesma câmera/resolução do uso real).
- Fita métrica de 5 m (ou trena), fita crepe/giz para marcar distâncias no chão, 3 alvos simples (ex.: caixa, cadeira, cone) para a ordenação.
- Local interno bem iluminado (sala/corredor) e, se possível, um externo (calçada/quintal) para avaliar `dav2_metric_outdoor_small`.
- **Segurança:** faça as medições parado, com os alvos estáticos; não ande olhando para o notebook; não use os resultados como autorização de deslocamento; não filme pessoas sem consentimento. O experimento não substitui bengala/cão-guia.
- Registrar condições (iluminação, piso, presença de vidro/espelho) nas observações, pois modelos monoculares degradam nesses casos.

---

## 3. Desenho da coleta (~20 trajetos/medições)

Sugestão mínima para decidir o modelo padrão:

1. **Distâncias (interno):** alvo centralizado na câmera a **0,7 / 1,0 / 1,5 / 2,0 / 2,5 / 3,0 m** medidos com fita (6 pontos), mais 1–2 pontos fora da faixa (ex.: 4,0 m) para observar saturação. Repetir para cada modelo avaliado (`dav2_metric_indoor_small`, e opcionalmente `dav2_small` e `midas_small` para a profundidade bruta).
2. **Ordenação (interno):** 6–8 cenas com três objetos/regiões em profundidades diferentes; anotar manualmente a ordem da mais próxima para a mais distante (`esquerda>frente>direita` etc.) e deixar o script calcular a ordem prevista pelo modelo.
3. **Externo (opcional):** repetir 4–6 medições de distância e 4–6 de ordenação para comparar `dav2_metric_indoor_small` × `dav2_metric_outdoor_small`.
4. **Observações de campo:** anotar falsos positivos/negativos de obstáculos, avisos de "possível degrau" e qualquer alerta estranho (os textos de alerta devem manter "aproximação" e nunca afirmar caminho livre/seguro).

---

## 4. Comandos (rodar do root do projeto, PowerShell)

```powershell
$env:PYTHONPATH = "src"
$csv = "data/logs/validacao_campo_20261220.csv"

# 1) Criar o CSV com o cabeçalho padrão
.venv\Scripts\python.exe scripts\semana5\validar_profundidade_campo.py --modo modelo-csv --saida $csv

# 2) Medir distância do alvo centralizado com fita (prompts perguntam a distância da fita)
.venv\Scripts\python.exe scripts\semana5\validar_profundidade_campo.py --modo distancia `
  --modelo dav2_metric_indoor_small --csv $csv --trajeto interno_sala --frames 30

# 3) Ordenação manual das zonas (esquerda/frente/direita), da mais próxima à mais distante
.venv\Scripts\python.exe scripts\semana5\validar_profundidade_campo.py --modo ordenacao `
  --modelo dav2_metric_indoor_small --csv $csv --trajeto interno_sala --frames 30

# 4) Repetir 2 e 3 para os demais modelos (dav2_small, midas_small, dav2_metric_outdoor_small)

# 5) Analisar tudo e gravar o resumo JSON
.venv\Scripts\python.exe scripts\semana5\validar_profundidade_campo.py --modo analisar `
  --csv $csv --json data/logs/resumo_validacao_campo_20261220.json
```

Opções úteis: `--camera 0`, `--largura 640 --altura 480`, `--device auto|cuda|cpu`, `--preparar 2` (segundos de espera após os prompts). O CSV fica com as colunas `COLUNAS_VALIDACAO` (`data_hora`, `trajeto`, `modelo`, `is_metric`, `tipo`, `distancia_fita_m`, `distancia_estimada_m`, `profundidade_bruta`, `erro_abs_m`, `erro_rel_pct`, `ordem_manual`, `ordem_modelo`, `observacao`).

O script não usa o prefixo `benchmark_*` nos arquivos; os resultados vão para `data/logs/validacao_campo_*.csv` e `data/logs/resumo_validacao_campo_*.json`.

---

## 5. Modelo de registro em campo (preencher à mão ou anexar ao CSV)

**Sessão:** ______  **Local:** interno / externo  **Iluminação:** claro / médio / escuro  **Piso:** ______  **Câmera/resolução:** ______  

| # | Trajeto/cena | Modelo | Fita (m) | Estimado (m) | Erro (%) | Ordem manual | Ordem modelo | Acertos? | Observações |
|---|---|---|---|---:|---:|---|---|---|---|
| 1 | | `dav2_metric_indoor_small` | | | | | | | |
| 2 | | | | | | | | | |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |
| 5 | | | | | | | | | |
| 6 | | | | | | | | | |

**Riscos/limitações observados na sessão (vidro, espelho, degrau falso, baixa luz, etc.):**

- 

**Decisão sugerida após o resumo JSON:**

- [ ] `dav2_metric_indoor_small` atende erro mediano ≤ 30% e ordenação ≥ 80% → candidato a padrão métrico.
- [ ] Só ordenação atende → manter `dav2_small` (relativo) como padrão e modo métrico como opcional.
- [ ] Nenhum atende → manter `dav2_small` e revisar limiares/calibração antes de promover metros.

---

## 6. Critério de encerramento da pendência

A Etapa 4 só é considerada concluída quando:

1. o CSV `data/logs/validacao_campo_*.csv` tiver **≥ 6 medições de distância e ≥ 6 de ordenação por modelo** avaliado (interno; externo opcional);
2. o JSON `data/logs/resumo_validacao_campo_*.json` gerado por `--modo analisar` estiver anexado ao relatório;
3. a decisão sobre o modelo padrão (métrico × relativo) estiver registrada em `monitoramento/relatorio_etapas2_3_profundidade.md` ou em adendo próprio.

Enquanto isso não ocorrer, o padrão do back-end permanece **`dav2_small` (relativo)** com fallback MiDaS, e o modo métrico fica disponível para seleção manual no Centro de Comando.
