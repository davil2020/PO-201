"""E3 - Harness: roda MILP exato vs Heuristica, coleta tempo/custo/gap/viabilidade.

Gera:
  resultados/scan_instancias.csv     (varredura: feasibilidade + custo + tempo)
  resultados/comparacao_instancias.csv (subconjunto viavel, p/ tabela do relatorio)
  resultados/escalabilidade.csv       (varia tamanho da floresta)
  resultados/meta.json
"""
import os
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from recourse.data import (
    carregar_dados, split_temporal, treinar_rf,
    COLUNAS_IMUTAVEIS, TRAVAS_DIRECIONALIDADE, COLUNAS_INTEIRAS,
)
from recourse.milp import otimizar_recurso_milp
from recourse.heuristica import otimizar_recurso_heuristica

OUT = "resultados"
os.makedirs(OUT, exist_ok=True)
TARGET = 2
N_SCAN = 50          # instancias varridas na floresta base
COLS_KW = dict(
    colunas_imutaveis=COLUNAS_IMUTAVEIS,
    travas_direcionalidade=TRAVAS_DIRECIONALIDADE,
    colunas_inteiras=COLUNAS_INTEIRAS,
)


def _viavel_real(rf, inst, cols, acao):
    """Confirma a inversao pela DECISAO REAL da floresta (rf.predict == alvo)."""
    if acao is None:
        return False
    vec = np.array([[inst[c] + acao[c] for c in cols]])
    return int(rf.predict(vec)[0]) == TARGET


def scan(rf, X_train, X_foco):
    cols = list(X_train.columns)
    linhas = []
    for k in range(len(X_foco)):
        inst = X_foco.iloc[k]; idx = int(X_foco.index[k])
        ex = otimizar_recurso_milp(rf, inst, X_train, TARGET, **COLS_KW)
        he = otimizar_recurso_heuristica(rf, inst, X_train, TARGET, **COLS_KW)
        milp_ok = ex["status"] == "Optimal" and _viavel_real(rf, inst, cols, ex["acao"])
        heur_ok = he["status"] == "Optimal" and _viavel_real(rf, inst, cols, he["acao"])
        gap = None
        if milp_ok and heur_ok and ex["custo"] and ex["custo"] > 0:
            gap = (he["custo"] - ex["custo"]) / ex["custo"]
        linhas.append({
            "instancia": idx,
            "milp_status": ex["status"], "milp_viavel": milp_ok,
            "milp_custo": ex["custo"] if milp_ok else None, "milp_tempo": ex["tempo"],
            "heur_status": he["status"], "heur_viavel": heur_ok,
            "heur_custo": he["custo"] if heur_ok else None, "heur_tempo": he["tempo"],
            "gap": gap,
        })
        print(f"[{k+1}/{len(X_foco)}][{idx}] MILP {'viavel ' if milp_ok else 'inviavel'} "
              f"t={ex['tempo']:.2f}s | HEUR {'viavel ' if heur_ok else 'inviavel'} "
              f"t={he['tempo']:.3f}s | gap={None if gap is None else round(gap*100,1)}", flush=True)
    return pd.DataFrame(linhas)


def escalabilidade(X_train, y_train, X_val, configs):
    cols = list(X_train.columns)
    linhas = []
    for n_est, depth in configs:
        rf = treinar_rf(X_train, y_train, n_estimators=n_est, max_depth=depth)
        pred = rf.predict(X_val)
        X_foco = X_val[pred == 1].iloc[:4]
        t_milp, t_heur, gaps, milp_ok_n, heur_ok_n = [], [], [], 0, 0
        for k in range(len(X_foco)):
            inst = X_foco.iloc[k]
            ex = otimizar_recurso_milp(rf, inst, X_train, TARGET, time_limit=60, **COLS_KW)
            he = otimizar_recurso_heuristica(rf, inst, X_train, TARGET, **COLS_KW)
            t_milp.append(ex["tempo"]); t_heur.append(he["tempo"])
            mok = ex["status"] == "Optimal" and _viavel_real(rf, inst, cols, ex["acao"])
            hok = he["status"] == "Optimal" and _viavel_real(rf, inst, cols, he["acao"])
            milp_ok_n += mok; heur_ok_n += hok
            if mok and hok and ex["custo"] and ex["custo"] > 0:
                gaps.append((he["custo"] - ex["custo"]) / ex["custo"])
        n_folhas = int(sum(e.tree_.n_leaves for e in rf.estimators_))
        linhas.append({
            "n_estimators": n_est, "max_depth": depth, "total_folhas": n_folhas,
            "milp_tempo_medio": float(np.mean(t_milp)), "milp_tempo_std": float(np.std(t_milp)),
            "heur_tempo_medio": float(np.mean(t_heur)), "heur_tempo_std": float(np.std(t_heur)),
            "milp_viaveis": milp_ok_n, "heur_viaveis": heur_ok_n, "n_inst": len(X_foco),
            "milp_convergencia": milp_ok_n / max(len(X_foco), 1),
            "gap_medio": float(np.mean(gaps)) if gaps else None,
        })
        print(f"cfg(n={n_est},d={depth}) folhas={n_folhas} "
              f"MILP {np.mean(t_milp):.2f}s HEUR {np.mean(t_heur):.3f}s "
              f"viaveis M={milp_ok_n}/{len(X_foco)} H={heur_ok_n}/{len(X_foco)}")
    return pd.DataFrame(linhas)


def main():
    print(">> Carregando dados e treinando RF base (n=50, depth=4)...")
    df = carregar_dados()
    X_train, y_train, X_test, y_test, X_val, y_val = split_temporal(df)
    rf = treinar_rf(X_train, y_train)
    from sklearn.metrics import accuracy_score
    acc = accuracy_score(y_test, rf.predict(X_test))
    print(f"   Acuracia teste: {acc:.4f}")

    pred = rf.predict(X_val)
    X_foco = X_val[pred == 1].iloc[:N_SCAN]

    print(f"\n>> Varredura de {len(X_foco)} instancias (floresta base)...", flush=True)
    df_scan = scan(rf, X_train, X_foco)
    df_scan.to_csv(f"{OUT}/scan_instancias.csv", index=False)

    # subconjunto viavel (MILP) p/ a tabela detalhada do relatorio
    df_cmp = df_scan[df_scan["milp_viavel"]].copy()
    df_cmp.to_csv(f"{OUT}/comparacao_instancias.csv", index=False)
    # NB: escalabilidade + meta.json sao gerados por run_escala.py (configs que terminam).
    print(f"\n>> Varredura OK. Viaveis: MILP={int(df_scan['milp_viavel'].sum())} "
          f"HEUR={int(df_scan['heur_viavel'].sum())} de {len(X_foco)} | "
          f"concordancia={int((df_scan['milp_viavel']==df_scan['heur_viavel']).sum())}/{len(X_foco)}",
          flush=True)


if __name__ == "__main__":
    main()
