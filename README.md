# PO-201 — Recurso Algorítmico em Random Forests (Executável 2.4)

Otimização de **Recurso Algorítmico** (*Algorithmic Recourse*) para modelos de risco de
crédito baseados em **Random Forests**. Dado um cliente classificado como negado
("Standard"), busca-se a **perturbação mínima** nas suas características que reverta a
decisão do modelo para "Good" (aprovado), respeitando regras de negócio (imutabilidade,
direcionalidade, domínio inteiro e relação renda anual = 12 × renda mensal).

Comparam-se dois métodos:
- **Exato (MILP)** — formulação Inteira-Mista resolvida com PuLP/CBC (Big-M justo por
  restrição; decisão por voto suave, idêntica ao `RandomForestClassifier.predict`).
- **Heurística** — construtiva gulosa guiada por topologia (com múltiplos reinícios)
  + construtiva guiada por custo + busca local (poda e redução de magnitude).

## Estrutura

```
recourse/
  data.py         # carga dos dados, treino da Random Forest, regras de negócio
  milp.py         # método exato (MILP)
  heuristica.py   # heurística (GRASP + busca local)
run_experiments.py  # varredura de instâncias (viabilidade, custo, tempo, gap)
run_escala.py       # estudo de escalabilidade (tempo vs. tamanho da floresta)
make_report.py      # gera gráficos + relatório PDF (LaTeX/pdflatex)
resultados/         # CSVs dos experimentos + meta.json
relatorio/          # Executavel_2_4_PO201.tex e .pdf
```

## Dados

Dataset: **Credit Score Classification Dataset** (Kaggle:
`enejanh/credit-score`). O código usa o arquivo pré-processado `train_eda.csv`
(90.160 linhas × 45 colunas). Coloque-o em um caminho local e ajuste `DATA_PATH`
em `recourse/data.py` (não versionado por tamanho/licença).

## Como reproduzir

```bash
python -m venv .venv && . .venv/bin/activate
pip install pulp scikit-learn pandas numpy matplotlib
python run_experiments.py     # varredura -> resultados/scan_*.csv, comparacao_*.csv
python run_escala.py          # escalabilidade -> resultados/escalabilidade.csv, meta.json
python make_report.py         # -> relatorio/Executavel_2_4_PO201.pdf  (requer pdflatex)
```

## Principais resultados

- 50 instâncias analisadas: 17 admitem recurso viável; MILP e heurística concordam
  quanto à (in)viabilidade em **49/50 (98%)** dos casos.
- Heurística igualou o custo ótimo na maioria dos casos (gap médio ≈ **+4,7%**).
- Escalabilidade: o tempo do MILP é **volátil** (picos em instâncias NP-difíceis),
  enquanto o da heurística cresce de forma mais previsível.

Autores: Luís Augusto, João Matheus, Davi Lessa — Instituto Tecnológico de Aeronáutica (ITA).
