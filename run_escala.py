"""E3 (parte 2) - Escalabilidade enxuta + meta.json, reaproveitando o scan ja salvo.

Mantem profundidade moderada (folhas controladas) para a heuristica nao explodir, e
limite de tempo no solver. Mostra o crescimento do tempo do MILP vs heuristica.
"""
import os, json, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from recourse.data import (carregar_dados, split_temporal, treinar_rf,
                           COLUNAS_IMUTAVEIS, TRAVAS_DIRECIONALIDADE, COLUNAS_INTEIRAS)
from recourse.milp import otimizar_recurso_milp
from recourse.heuristica import otimizar_recurso_heuristica
from sklearn.metrics import accuracy_score

OUT = "resultados"; TARGET = 2
KW = dict(colunas_imutaveis=COLUNAS_IMUTAVEIS, travas_direcionalidade=TRAVAS_DIRECIONALIDADE,
          colunas_inteiras=COLUNAS_INTEIRAS)


def flip(rf, inst, cols, acao):
    if acao is None:
        return False
    return int(rf.predict(np.array([[inst[c] + acao[c] for c in cols]]))[0]) == TARGET


def main():
    df = carregar_dados()
    X_train, y_train, X_test, y_test, X_val, y_val = split_temporal(df)
    cols = list(X_train.columns)

    configs = [(50, 4), (100, 4), (150, 4), (200, 4)]
    NINST, TLIM = 4, 60
    linhas = []
    for n_est, depth in configs:
        rf = treinar_rf(X_train, y_train, n_estimators=n_est, max_depth=depth)
        X_foco = X_val[rf.predict(X_val) == 1].iloc[:NINST]
        tm, th, gaps, mok_n, hok_n = [], [], [], 0, 0
        for k in range(len(X_foco)):
            inst = X_foco.iloc[k]
            ex = otimizar_recurso_milp(rf, inst, X_train, TARGET, time_limit=TLIM, **KW)
            he = otimizar_recurso_heuristica(rf, inst, X_train, TARGET, n_restarts=6, **KW)
            tm.append(ex["tempo"]); th.append(he["tempo"])
            mok = ex["status"] == "Optimal" and flip(rf, inst, cols, ex["acao"])
            hok = he["status"] == "Optimal" and flip(rf, inst, cols, he["acao"])
            mok_n += mok; hok_n += hok
            if mok and hok and ex["custo"] and ex["custo"] > 0:
                gaps.append((he["custo"] - ex["custo"]) / ex["custo"])
        nf = int(sum(e.tree_.n_leaves for e in rf.estimators_))
        linhas.append({"n_estimators": n_est, "max_depth": depth, "total_folhas": nf,
                       "milp_tempo_medio": float(np.mean(tm)), "milp_tempo_std": float(np.std(tm)),
                       "heur_tempo_medio": float(np.mean(th)), "heur_tempo_std": float(np.std(th)),
                       "milp_viaveis": mok_n, "heur_viaveis": hok_n, "n_inst": len(X_foco),
                       "milp_convergencia": mok_n / max(len(X_foco), 1),
                       "gap_medio": float(np.mean(gaps)) if gaps else None})
        print(f"cfg(n={n_est},d={depth}) folhas={nf} MILP {np.mean(tm):.2f}s "
              f"HEUR {np.mean(th):.2f}s viaveis M={mok_n} H={hok_n}", flush=True)
    pd.DataFrame(linhas).to_csv(f"{OUT}/escalabilidade.csv", index=False)

    # meta a partir do scan ja salvo
    s = pd.read_csv(f"{OUT}/scan_instancias.csv")
    rf0 = treinar_rf(X_train, y_train)
    acc = accuracy_score(y_test, rf0.predict(X_test))
    meta = {"acuracia_teste": float(acc), "n_treino": int(len(X_train)), "n_teste": int(len(X_test)),
            "n_val": int(len(X_val)), "n_features": int(X_train.shape[1]),
            "rf_base": {"n_estimators": 50, "max_depth": 4, "random_state": 42},
            "n_scan": int(len(s)), "milp_viaveis": int(s.milp_viavel.sum()),
            "heur_viaveis": int(s.heur_viavel.sum()),
            "concordancia": int((s.milp_viavel == s.heur_viavel).sum())}
    with open(f"{OUT}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("OK escalabilidade + meta", flush=True)


if __name__ == "__main__":
    main()
