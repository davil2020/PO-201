"""E2 - Heuristica hibrida de Recurso Algoritmico (implementada do zero).

Segue fielmente o Executavel 2.1:
  Fase 1 - Heuristica Construtiva Gulosa Guiada por Topologia (solucao inicial)
  Fase 2 - Busca Local (refinamento pos-otimizacao)

Mesmas regras de negocio e mesmo peso w_d = 1/std do MILP, para comparacao justa.
"""
import time
import math
import random
import numpy as np

from .data import (
    COLUNAS_IMUTAVEIS, TRAVAS_DIRECIONALIDADE, COLUNAS_INTEIRAS, FATOR_RENDA,
    pesos_custo,
)
from .milp import extrair_caminhos, custo_solucao

EPS = 1e-4
MARGEM = 1e-3  # mesma margem de vitoria da classe alvo usada no MILP (milp.py)
COL_AI, COL_MIS = "Annual_Income", "Monthly_Inhand_Salary"


def _requisitos_folha(path, cols):
    """Intervalo [lo, hi] que cada feature precisa respeitar para alcancar a folha."""
    req = {}
    for feat_idx, thr, direction in path:
        cn = cols[feat_idx]
        lo, hi = req.get(cn, (-math.inf, math.inf))
        if direction == "<=":
            hi = min(hi, thr)
        else:  # ">"
            lo = max(lo, thr + EPS)
        req[cn] = (lo, hi)
    return req


def _projetar_feature(col, x_orig_d, lo, hi, imutaveis, travas, inteiras):
    """Ponto em [lo,hi] mais proximo de x_orig_d, respeitando regras.

    Retorna o novo valor x'_d, ou None se inviavel.
    """
    if lo - 1e-9 > hi:  # intervalo vazio
        return None
    # ponto mais proximo (projecao) de x_orig_d em [lo, hi]
    if x_orig_d < lo:
        alvo = lo
    elif x_orig_d > hi:
        alvo = hi
    else:
        alvo = x_orig_d
    # dominio inteiro
    if col in inteiras:
        if alvo > x_orig_d:           # precisou subir -> menor inteiro >= lo
            alvo = math.ceil(lo - 1e-9)
        elif alvo < x_orig_d:         # precisou descer -> maior inteiro <= hi
            alvo = math.floor(hi + 1e-9)
        else:
            alvo = round(x_orig_d)
        if alvo < lo - 1e-9 or alvo > hi + 1e-9:
            return None
    a_d = alvo - x_orig_d
    # imutabilidade
    if col in imutaveis and abs(a_d) > 1e-9:
        return None
    # direcionalidade (relativa a perturbacao a_d)
    trava = travas.get(col, {})
    lb, ub = trava.get("lb"), trava.get("ub")
    if lb is not None and a_d < lb - 1e-9:
        return None
    if ub is not None and a_d > ub + 1e-9:
        return None
    return alvo


def _custo_folha(req, x_orig, w, cols, imutaveis, travas, inteiras):
    """Custo minimo (sum w|a|) para alcancar a folha; inf se viola regra."""
    custo = 0.0
    novos = {}
    for col, (lo, hi) in req.items():
        novo = _projetar_feature(col, x_orig[col], lo, hi, imutaveis, travas, inteiras)
        if novo is None:
            return math.inf, None
        novos[col] = novo
        custo += w[col] * abs(novo - x_orig[col])
    return custo, novos


def _preparar_voto(rf):
    """Probabilidade (normalizada) de cada folha, por arvore, para voto SUAVE rapido."""
    tabela = []
    for est in rf.estimators_:
        val = est.tree_.value[:, 0, :].astype(float)       # (n_nodes, n_classes)
        soma = val.sum(axis=1, keepdims=True)
        tabela.append(val / np.maximum(soma, 1e-12))
    return tabela


def _vec(x_orig, xp, cols):
    return np.array([[xp.get(c, x_orig[c]) for c in cols]])


def _probas(rf, leaf_proba, x_orig, xp, cols):
    """Soma das probabilidades das folhas pela floresta (S_c, mesma escala do MILP).
    O argmax de S e identico ao de rf.predict (a normalizacao por T nao muda a ordem)."""
    leaves = rf.apply(_vec(x_orig, xp, cols))[0]
    n_classes = leaf_proba[0].shape[1]
    s = np.zeros(n_classes)
    for t in range(len(leaf_proba)):
        s += leaf_proba[t][leaves[t]]
    return s


def _margem(rf, leaf_proba, x_orig, xp, cols, target_class):
    """Margem (em S, soma): S[alvo] - max(S[outras]). Mesma quantidade do MILP."""
    p = _probas(rf, leaf_proba, x_orig, xp, cols)
    outras = max(p[k] for k in range(len(p)) if k != target_class)
    return p[target_class] - outras


def _vence(rf, leaf_proba, x_orig, xp, cols, target_class):
    """Sucesso com o MESMO criterio do MILP: S[alvo] >= S[k] + MARGEM (margem >= 1e-3).
    Implica argmax(S)==alvo, logo rf.predict==alvo."""
    return _margem(rf, leaf_proba, x_orig, xp, cols, target_class) >= MARGEM


def _avaliar_lote(rf, leaf_proba, x_orig, xp_list, cols, target_class):
    """Avalia VARIOS candidatos numa unica chamada rf.apply (vetorizado).
    Retorna (margens, venceu): margem[i] = proba_alvo - max(proba_outras); venceu[i]
    = (argmax proba == alvo) == rf.predict."""
    if not xp_list:
        return np.array([]), np.array([], dtype=bool)
    M = np.array([[xp.get(c, x_orig[c]) for c in cols] for xp in xp_list])
    leaves = rf.apply(M)                       # (N, T)
    T = len(leaf_proba)
    S = np.zeros((len(xp_list), leaf_proba[0].shape[1]))
    for t in range(T):
        S += leaf_proba[t][leaves[:, t]]
    alvo = S[:, target_class]
    outras = np.delete(S, target_class, axis=1).max(axis=1)
    margem = alvo - outras
    return margem, margem >= MARGEM


def _aplicar_relacional(x_orig, xp):
    """Mantem Annual_Income = 12 * Monthly_Inhand_Salary."""
    if COL_MIS in xp or COL_AI in xp:
        mis = xp.get(COL_MIS, x_orig[COL_MIS])
        xp[COL_AI] = FATOR_RENDA * mis


def _intersecta_e_projeta(glob, req, x_orig, imutaveis, travas, inteiras, cols):
    """Tenta acumular req em glob. Retorna (novo_glob, novo_xp) ou (None, None)."""
    tentativa = dict(glob)
    for col, (lo, hi) in req.items():
        glo, ghi = tentativa.get(col, (-math.inf, math.inf))
        nlo, nhi = max(glo, lo), min(ghi, hi)
        if nlo - 1e-9 > nhi:
            return None, None
        tentativa[col] = (nlo, nhi)
    novo_xp = {}
    for col, (lo, hi) in tentativa.items():
        proj = _projetar_feature(col, x_orig[col], lo, hi, imutaveis, travas, inteiras)
        if proj is None:
            return None, None
        if abs(proj - x_orig[col]) > 1e-9:
            novo_xp[col] = proj
    return tentativa, novo_xp


def _custo_total(xp, x_orig, w):
    return float(sum(w[c] * abs(xp[c] - x_orig[c]) for c in xp))


def _folhas_alvo_por_arvore(rf, x_orig, target_class, imutaveis, travas, inteiras, w, cols):
    """Para cada arvore, lista de folhas-alvo viaveis (custo, req), ordenada por custo."""
    arvores = []
    for est in rf.estimators_:
        tree = est.tree_
        caminhos = extrair_caminhos(tree)
        folhas = []
        for leaf_id, path in caminhos.items():
            if int(np.argmax(tree.value[leaf_id][0])) != target_class:
                continue
            req = _requisitos_folha(path, cols)
            custo, _ = _custo_folha(req, x_orig, w, cols, imutaveis, travas, inteiras)
            if custo < math.inf:
                folhas.append((custo, req))
        folhas.sort(key=lambda f: f[0])
        arvores.append(folhas)
    return arvores


def _um_restart(ordem, arvores, rf, leaf_proba, x_orig, target_class,
                imutaveis, travas, inteiras, cols):
    """Incorpora folhas-alvo (uma por arvore, na 'ordem' dada) via intersecao de
    regioes, ate a floresta aprovar (argmax da proba media == alvo). A cada incorpora-
    cao, aceita o passo apenas se a margem da classe alvo nao piorar (evita que mover
    para uma folha derrube a aprovacao ja conquistada). Retorna (xp, vence, margem)."""
    glob, xp = {}, {}
    margem = _margem(rf, leaf_proba, x_orig, xp, cols, target_class)
    if _vence(rf, leaf_proba, x_orig, xp, cols, target_class):
        return xp, True, margem
    for t_idx in ordem:
        for _custo, req in arvores[t_idx]:
            ng, nx = _intersecta_e_projeta(
                glob, req, x_orig, imutaveis, travas, inteiras, cols)
            if ng is None:
                continue
            _aplicar_relacional(x_orig, nx)
            nm = _margem(rf, leaf_proba, x_orig, nx, cols, target_class)
            if nm >= margem - 1e-12:        # so aceita se nao piora a margem
                glob, xp, margem = ng, nx, nm
                break
        if _vence(rf, leaf_proba, x_orig, xp, cols, target_class):
            return xp, True, margem
    return xp, _vence(rf, leaf_proba, x_orig, xp, cols, target_class), margem


def construtiva_gulosa(rf, leaf_proba, x_orig, target_class,
                       imutaveis, travas, inteiras, w, cols, n_restarts=8, seed=42):
    """Fase 1: construtiva gulosa guiada por topologia, com multiplos reinicios (GRASP).

    Incorpora sequencialmente caminhos (folhas) que predizem a classe alvo, de menor
    custo, ate a floresta aprovar (argmax da proba media == alvo). Como o guloso puro
    pode ficar preso em intersecoes inviaveis, repetimos com ordens de incorporacao
    diferentes e retornamos a melhor solucao (que inverte e tem menor custo)."""
    arvores_idx = list(range(len(rf.estimators_)))
    arvores = _folhas_alvo_por_arvore(
        rf, x_orig, target_class, imutaveis, travas, inteiras, w, cols)
    rng = random.Random(seed)

    melhor_xp, melhor_inv, melhor_margem, melhor_custo = {}, False, -math.inf, math.inf
    ordem_base = sorted(arvores_idx, key=lambda i: arvores[i][0][0] if arvores[i] else math.inf)
    for r in range(n_restarts):
        ordem = ordem_base if r == 0 else rng.sample(arvores_idx, len(arvores_idx))
        xp, inv, margem = _um_restart(ordem, arvores, rf, leaf_proba, x_orig,
                                      target_class, imutaveis, travas, inteiras, cols)
        custo = _custo_total(xp, x_orig, w)
        # prioriza inverter; entre invertidos, menor custo; senao, maior margem
        if inv and (not melhor_inv or custo < melhor_custo):
            melhor_xp, melhor_inv, melhor_margem, melhor_custo = xp, True, margem, custo
        elif not inv and not melhor_inv and margem > melhor_margem:
            melhor_xp, melhor_inv, melhor_margem, melhor_custo = xp, False, margem, custo
        if melhor_inv and r >= 2:
            break  # ja inverteu cedo; evita gastar reinicios
    return melhor_xp


def _moves_por_feature(rf, x_orig, imutaveis, travas, inteiras, cols, w):
    """Movimentos candidatos (col, valor, custo) por feature: cruzar cada threshold
    de split na direcao permitida, respeitando imutabilidade/dominio inteiro."""
    thr = {c: set() for c in cols}
    for est in rf.estimators_:
        tr = est.tree_
        for node in range(tr.node_count):
            if tr.children_left[node] != -1:
                thr[cols[tr.feature[node]]].add(float(tr.threshold[node]))
    cands = []
    for col in cols:
        if col in imutaveis or col == COL_AI or not thr[col]:
            continue
        trava = travas.get(col, {})
        lb, ub = trava.get("lb"), trava.get("ub")
        is_int = col in inteiras
        for b in sorted(thr[col]):
            for side in (+1, -1):
                if is_int:
                    val = math.ceil(b + EPS - 1e-9) if side > 0 else math.floor(b - EPS + 1e-9)
                else:
                    val = b + EPS if side > 0 else b - EPS
                a_d = val - x_orig[col]
                if abs(a_d) <= 1e-12:
                    continue
                if lb is not None and a_d < lb - 1e-9:
                    continue
                if ub is not None and a_d > ub + 1e-9:
                    continue
                cands.append((w[col] * abs(a_d), col, val))
    cands.sort(key=lambda c: c[0])
    return cands


def construtiva_custo(rf, leaf_proba, x_orig, target_class,
                      imutaveis, travas, inteiras, w, cols):
    """Construtiva alternativa guiada por CUSTO: testa primeiro a mudanca de uma unica
    feature (a mais barata que ja inverte) e, se nenhuma resolver, combina movimentos
    do mais barato ao mais caro enquanto melhorarem a margem da classe alvo.
    Captura bem os casos em que poucas features bastam (onde a GRASP por folhas erra)."""
    cands = _moves_por_feature(rf, x_orig, imutaveis, travas, inteiras, cols, w)

    # 1) menor mudanca de uma unica feature que inverte a floresta (avaliacao em lote)
    singles = []
    for _custo, col, val in cands:
        tmp = {col: val}
        if col == COL_MIS:
            _aplicar_relacional(x_orig, tmp)
        singles.append(tmp)
    _marg, venceu = _avaliar_lote(rf, leaf_proba, x_orig, singles, cols, target_class)
    for i in range(len(cands)):
        if venceu[i]:
            return singles[i]  # cands ordenado por custo => primeiro viavel e o mais barato

    # 2) combinacao gulosa por custo: adiciona o movimento mais barato que melhora a margem
    xp = {}
    margem = _margem(rf, leaf_proba, x_orig, xp, cols, target_class)
    usados = set()
    for _ in range(len(cols)):
        if _vence(rf, leaf_proba, x_orig, xp, cols, target_class):
            return xp
        livres = [(c, v) for _cu, c, v in cands if c not in usados]
        tmps = []
        for col, val in livres:
            tmp = dict(xp); tmp[col] = val
            if col == COL_MIS:
                _aplicar_relacional(x_orig, tmp)
            tmps.append(tmp)
        margens, _venc = _avaliar_lote(rf, leaf_proba, x_orig, tmps, cols, target_class)
        pick = None
        for i, (col, val) in enumerate(livres):
            if margens[i] > margem + 1e-12:    # primeiro (mais barato) que melhora
                pick = (col, val, tmps[i], float(margens[i])); break
        if pick is None:
            break
        col, val, xp, margem = pick
        usados.add(col)
    return xp


def _podar_features(rf, leaf_proba, x_orig, xp, target_class, w, cols):
    """Remove features perturbadas desnecessarias (volta ao original) enquanto a
    floresta continuar aprovando. Comeca pelas de maior custo (w*|a|)."""
    xp = dict(xp)
    ordem = sorted([c for c in xp if abs(xp[c] - x_orig[c]) > 1e-9 and c != COL_AI],
                   key=lambda c: -w[c] * abs(xp[c] - x_orig[c]))
    for col in ordem:
        tmp = dict(xp); tmp[col] = x_orig[col]
        if col == COL_MIS:
            _aplicar_relacional(x_orig, tmp)
            if abs(tmp.get(COL_AI, x_orig[COL_AI]) - x_orig[COL_AI]) < 1e-9:
                tmp.pop(COL_AI, None)
        if _vence(rf, leaf_proba, x_orig, tmp, cols, target_class):
            xp = tmp
    return xp


def busca_local(rf, leaf_proba, x_orig, xp, target_class, inteiras, w, cols, n_passos=40):
    """Fase 2: refinamento pos-otimizacao. (a) poda features desnecessarias; (b) reduz
    |a_d| por feature via bissecao/passo inteiro; (c) poda de novo. Mantem a aprovacao."""
    xp = _podar_features(rf, leaf_proba, x_orig, xp, target_class, w, cols)
    feats = [c for c in xp if abs(xp[c] - x_orig[c]) > 1e-9]
    for col in feats:
        if col == COL_AI:
            continue  # acoplado a MIS via relacional
        orig = x_orig[col]
        atual = xp[col]
        if col in inteiras:
            passo = 1 if atual > orig else -1
            cand = atual
            while abs(cand - orig) >= 1:
                teste = cand - passo
                tmp = dict(xp); tmp[col] = teste
                if col == COL_MIS:
                    _aplicar_relacional(x_orig, tmp)
                if _vence(rf, leaf_proba, x_orig, tmp, cols, target_class):
                    cand = teste
                    xp = tmp
                else:
                    break
        else:
            lo, hi = (orig, atual) if atual > orig else (atual, orig)
            melhor = atual
            for _ in range(n_passos):
                mid = (lo + hi) / 2.0
                tmp = dict(xp); tmp[col] = mid
                if col == COL_MIS:
                    _aplicar_relacional(x_orig, tmp)
                if _vence(rf, leaf_proba, x_orig, tmp, cols, target_class):
                    melhor = mid
                    if atual > orig:
                        hi = mid
                    else:
                        lo = mid
                else:
                    if atual > orig:
                        lo = mid
                    else:
                        hi = mid
            xp[col] = melhor
            if col == COL_MIS:
                _aplicar_relacional(x_orig, xp)
    xp = _podar_features(rf, leaf_proba, x_orig, xp, target_class, w, cols)
    xp = {c: v for c, v in xp.items() if abs(v - x_orig[c]) > 1e-9}
    return xp


def otimizar_recurso_heuristica(rf, x_instance, X_train, target_class,
                                colunas_imutaveis=None, travas_direcionalidade=None,
                                colunas_inteiras=None, **kw):
    imutaveis = colunas_imutaveis if colunas_imutaveis is not None else COLUNAS_IMUTAVEIS
    travas = travas_direcionalidade if travas_direcionalidade is not None else TRAVAS_DIRECIONALIDADE
    inteiras = colunas_inteiras if colunas_inteiras is not None else COLUNAS_INTEIRAS
    w = pesos_custo(X_train)
    cols = list(X_train.columns)
    x_orig = {c: x_instance[c] for c in cols}
    leaf_proba = _preparar_voto(rf)

    t0 = time.perf_counter()
    # Fase 1: duas construcoes complementares; fica-se com a viavel de menor custo.
    #   (a) GRASP guiada por topologia (folhas) — boa em casos combinatorios.
    #   (b) guiada por custo (thresholds) — boa quando poucas features bastam.
    cand_a = construtiva_gulosa(rf, leaf_proba, x_orig, target_class,
                                imutaveis, travas, inteiras, w, cols,
                                n_restarts=kw.get("n_restarts", 8))
    cand_b = construtiva_custo(rf, leaf_proba, x_orig, target_class,
                               imutaveis, travas, inteiras, w, cols)
    candidatos = []
    for xp0 in (cand_a, cand_b):
        if _vence(rf, leaf_proba, x_orig, xp0, cols, target_class):
            # Fase 2: busca local de refinamento (poda + reduz magnitude)
            ref = busca_local(rf, leaf_proba, x_orig, xp0, target_class, inteiras, w, cols)
            candidatos.append((_custo_total(ref, x_orig, w), ref))
    elapsed = time.perf_counter() - t0

    if not candidatos:
        return {"status": "Infeasible", "tempo": elapsed, "custo": None, "acao": None}
    _, xp = min(candidatos, key=lambda c: c[0])
    acao = {c: (xp.get(c, x_orig[c]) - x_orig[c]) for c in cols}
    custo = custo_solucao(acao, w, cols)
    return {"status": "Optimal", "tempo": elapsed, "custo": custo, "acao": acao}
