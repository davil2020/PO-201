"""E1 - Metodo exato (MILP) empacotado do notebook, instrumentado com tempo e custo.

Formulacao MILP de Recurso Algoritmico (Kanamori et al. 2024 / paper B1):
- objetivo: min sum_d w_d |a_d|
- restricoes: unicidade de folha, consistencia de caminho (Big-M), votacao
  majoritaria, imutabilidade, direcionalidade, dominio inteiro, relacional renda.
"""
import time
import numpy as np
import pandas as pd
import pulp

from .data import (
    COLUNAS_IMUTAVEIS, TRAVAS_DIRECIONALIDADE, COLUNAS_INTEIRAS, FATOR_RENDA,
    pesos_custo,
)


def extrair_caminhos(tree, node=0, path=None):
    if path is None:
        path = []
    left = tree.children_left[node]
    right = tree.children_right[node]
    if left == -1:
        return {node: path}
    caminhos = {}
    f = tree.feature[node]
    thr = tree.threshold[node]
    caminhos.update(extrair_caminhos(tree, left, path + [(f, thr, "<=")]))
    caminhos.update(extrair_caminhos(tree, right, path + [(f, thr, ">")]))
    return caminhos


def custo_solucao(a_dict, w, columns):
    return float(sum(w[c] * abs(a_dict.get(c, 0.0)) for c in columns))


def otimizar_recurso_milp(rf_model, x_instance, X_train, target_class,
                          colunas_imutaveis=None, travas_direcionalidade=None,
                          colunas_inteiras=None, fator_renda=12, time_limit=300):
    colunas_imutaveis = colunas_imutaveis or []
    travas_direcionalidade = travas_direcionalidade or {}
    colunas_inteiras = colunas_inteiras or []

    epsilon = 1e-4
    w = pesos_custo(X_train)
    cols = list(X_train.columns)

    # Limites por feature (range observado, com folga) para Big-M JUSTO por restricao.
    # Big-M global grande (1e6) amplifica a tolerancia do solver e faz a solucao
    # nao rotear de fato para a folha ativada; M justo elimina esse problema.
    lo_d, hi_d = {}, {}
    for c in cols:
        cmin = float(min(X_train[c].min(), x_instance[c]))
        cmax = float(max(X_train[c].max(), x_instance[c]))
        margem = max(1.0, 0.5 * (cmax - cmin))
        lo_d[c] = cmin - margem
        hi_d[c] = cmax + margem

    prob = pulp.LpProblem("Recurso_MILP", pulp.LpMinimize)
    a, a_abs = {}, {}
    for col in cols:
        is_int = col in colunas_inteiras
        is_immut = col in colunas_imutaveis
        trava = travas_direcionalidade.get(col, {})
        cat = "Integer" if is_int else "Continuous"
        lb_a, ub_a = trava.get("lb"), trava.get("ub")
        if is_immut:
            lb_a, ub_a = 0, 0
        a[col] = pulp.LpVariable(f"a_{col}", lowBound=lb_a, upBound=ub_a, cat=cat)
        a_abs[col] = pulp.LpVariable(f"aabs_{col}", lowBound=0, cat="Continuous")

    x_prime = {col: x_instance[col] + a[col] for col in cols}
    prob += pulp.lpSum(w[col] * a_abs[col] for col in cols)
    for col in cols:
        prob += a_abs[col] >= a[col]
        prob += a_abs[col] >= -a[col]

    col_ai, col_mis = "Annual_Income", "Monthly_Inhand_Salary"
    if col_ai in cols and col_mis in cols:
        if col_ai not in colunas_imutaveis and col_mis not in colunas_imutaveis:
            offset = fator_renda * x_instance[col_mis] - x_instance[col_ai]
            prob += a[col_ai] == fator_renda * a[col_mis] + offset

    # Decisao por VOTO SUAVE (identica ao RandomForest.predict do sklearn):
    # a floresta preve argmax_c [ (1/T) sum_t proba_{t,folha}[c] ], que e LINEAR em z.
    # Acumulamos S_c = sum_{t,i} proba_{t,i}[c] * z_{t,i} e exigimos que a classe alvo
    # vence em pluralidade (estritamente, pois o argmax do sklearn desempata pelo
    # menor indice e a classe alvo = 2 e a de maior indice).
    n_classes = rf_model.n_classes_
    S = {c: [] for c in range(n_classes)}
    for t_idx, est in enumerate(rf_model.estimators_):
        tree = est.tree_
        caminhos = extrair_caminhos(tree)
        folhas_t = []
        for leaf_id, path in caminhos.items():
            z = pulp.LpVariable(f"z_{t_idx}_{leaf_id}", cat="Binary")
            folhas_t.append(z)
            val = tree.value[leaf_id][0]
            proba = val / max(val.sum(), 1e-12)
            for c in range(n_classes):
                if proba[c] > 0:
                    S[c].append(proba[c] * z)
            for feat_idx, thr, direction in path:
                cn = cols[feat_idx]
                if direction == "<=":
                    # quando z=0, RHS deve cobrir o maior x' possivel: M = hi_d - thr
                    M = max(hi_d[cn] - thr, 1.0)
                    prob += x_prime[cn] <= thr + M * (1 - z)
                else:
                    # quando z=0, RHS deve cobrir o menor x' possivel: M = thr - lo_d
                    M = max(thr - lo_d[cn] + epsilon, 1.0)
                    prob += x_prime[cn] >= thr + epsilon - M * (1 - z)
        prob += pulp.lpSum(folhas_t) == 1
    margem = 1e-3  # garante vitoria estrita da classe alvo (desempate do argmax)
    for k in range(n_classes):
        if k != target_class:
            prob += pulp.lpSum(S[target_class]) >= pulp.lpSum(S[k]) + margem

    t0 = time.perf_counter()
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    elapsed = time.perf_counter() - t0
    status = pulp.LpStatus[prob.status]

    if status == "Optimal":
        acao = {col: (pulp.value(a[col]) or 0.0) for col in cols}
        custo = custo_solucao(acao, w, cols)
        return {"status": status, "tempo": elapsed, "custo": custo, "acao": acao}
    return {"status": status, "tempo": elapsed, "custo": None, "acao": None}
