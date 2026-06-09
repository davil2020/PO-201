"""E4 + E5 - Gera graficos e o relatorio PDF (via LaTeX/pdflatex), data-driven.

Le ./resultados/{scan_instancias.csv, comparacao_instancias.csv, escalabilidade.csv, meta.json}
Produz ./relatorio/Executavel_2_4_PO201.pdf
"""
import os
import json
import platform
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "resultados"
OUT = "relatorio"
FIG = os.path.join(OUT, "figs")
os.makedirs(FIG, exist_ok=True)


def _fmt(x, nd=4):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def carregar():
    scan = pd.read_csv(f"{RES}/scan_instancias.csv")
    cmp = pd.read_csv(f"{RES}/comparacao_instancias.csv")
    esc = pd.read_csv(f"{RES}/escalabilidade.csv")
    with open(f"{RES}/meta.json") as f:
        meta = json.load(f)
    return scan, cmp, esc, meta


# ---------------- Graficos ----------------
def grafico_tempo_instancia(cmp):
    d = cmp.copy(); x = np.arange(len(d))
    plt.figure(figsize=(7, 3.2))
    plt.bar(x - 0.2, d["milp_tempo"], width=0.4, label="MILP (exato)", color="#c0392b")
    plt.bar(x + 0.2, d["heur_tempo"], width=0.4, label="Heuristica", color="#2980b9")
    plt.xticks(x, d["instancia"], rotation=45, fontsize=7)
    plt.ylabel("Tempo de CPU (s)"); plt.xlabel("ID da instancia")
    plt.legend(fontsize=8); plt.tight_layout()
    p = f"{FIG}/tempo_instancia.pdf"; plt.savefig(p); plt.close()
    return p


def grafico_escalabilidade(esc):
    d = esc.sort_values("total_folhas")
    plt.figure(figsize=(7, 3.4))
    plt.plot(d["total_folhas"], d["milp_tempo_medio"], "o-", color="#c0392b", label="MILP (exato)")
    plt.fill_between(d["total_folhas"], d["milp_tempo_medio"]-d["milp_tempo_std"],
                     d["milp_tempo_medio"]+d["milp_tempo_std"], color="#c0392b", alpha=0.15)
    plt.plot(d["total_folhas"], d["heur_tempo_medio"], "s-", color="#2980b9", label="Heuristica")
    plt.fill_between(d["total_folhas"], d["heur_tempo_medio"]-d["heur_tempo_std"],
                     d["heur_tempo_medio"]+d["heur_tempo_std"], color="#2980b9", alpha=0.15)
    plt.yscale("log")
    plt.ylabel("Tempo de CPU medio (s, escala log)")
    plt.xlabel("Tamanho da floresta (total de folhas)")
    plt.legend(fontsize=8); plt.grid(True, which="both", ls=":", alpha=0.4); plt.tight_layout()
    p = f"{FIG}/escalabilidade.pdf"; plt.savefig(p); plt.close()
    return p


def grafico_custo(cmp):
    d = cmp[cmp["heur_viavel"] == True].copy()
    if len(d) == 0:
        return None
    x = np.arange(len(d))
    plt.figure(figsize=(7, 3.0))
    plt.bar(x - 0.2, d["milp_custo"], width=0.4, label="MILP (otimo)", color="#c0392b")
    plt.bar(x + 0.2, d["heur_custo"], width=0.4, label="Heuristica", color="#2980b9")
    plt.xticks(x, d["instancia"], rotation=45, fontsize=7)
    plt.ylabel("Custo ponderado"); plt.xlabel("ID da instancia")
    plt.legend(fontsize=8); plt.tight_layout()
    p = f"{FIG}/custo.pdf"; plt.savefig(p); plt.close()
    return p


# ---------------- Tabelas ----------------
def tabela_comparacao_tex(cmp):
    linhas = []
    for _, r in cmp.iterrows():
        if bool(r["heur_viavel"]):
            heur_c = _fmt(r["heur_custo"])
            gap = "--" if pd.isna(r["gap"]) else f"{r['gap']*100:+.1f}\\%"
        else:
            heur_c = "n/ conv."; gap = "--"
        linhas.append(
            f"{int(r['instancia'])} & {_fmt(r['milp_custo'])} & {_fmt(r['milp_tempo'],3)} & "
            f"{heur_c} & {_fmt(r['heur_tempo'],3)} & {gap} \\\\")
    return "\n".join(linhas)


def tabela_escala_tex(esc):
    linhas = []
    for _, r in esc.sort_values("total_folhas").iterrows():
        gap = "--" if pd.isna(r["gap_medio"]) else f"{r['gap_medio']*100:+.1f}\\%"
        linhas.append(
            f"{int(r['n_estimators'])} & {int(r['max_depth'])} & {int(r['total_folhas'])} & "
            f"{_fmt(r['milp_tempo_medio'],3)} & {_fmt(r['heur_tempo_medio'],3)} & "
            f"{r['milp_convergencia']*100:.0f}\\% & {gap} \\\\")
    return "\n".join(linhas)


TEMPLATE = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[brazil]{babel}
\usepackage[margin=2.3cm]{geometry}
\usepackage{graphicx,booktabs,amsmath,float,xcolor}
\usepackage{hyperref}
\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}
\title{\textbf{Execut\'avel 2.4 --- Testes Computacionais e An\'alise de Robustez}\\
\large Otimiza\c{c}\~ao de Recurso Algor\'itmico em Random Forests para Modelagem de Cr\'edito}
\author{PO-201 --- Introdu\c{c}\~ao \`a Pesquisa Operacional \\ Instituto Tecnol\'ogico de Aeron\'autica (ITA)}
\date{09 de junho de 2026}
\begin{document}
\maketitle

\section{Configura\c{c}\~ao dos testes}

\subsection*{Caracter\'isticas computacionais}
M\'etodos implementados em \textbf{Python @@PYVER@@}. O modelo exato usa \texttt{PuLP} com o solver
\textbf{CBC} (COIN-OR Branch-and-Cut); a heur\'istica usa \texttt{NumPy}/\texttt{scikit-learn}; a Random
Forest foi treinada com \texttt{scikit-learn}. Plataforma de execu\c{c}\~ao: \texttt{@@HW@@}.

\subsection*{Conjunto de inst\^ancias}
Estudo de caso real --- \textit{Credit Score Classification Dataset} (Kaggle), com \textbf{@@NFEAT@@
atributos} ap\'os pr\'e-processamento (\textit{one-hot encoding} e corre\c{c}\~oes de consist\^encia).
Valida\c{c}\~ao temporal (\textit{out-of-time}): treino nos meses 1--5 (@@NTRAIN@@ inst\^ancias), teste
nos meses 6--7 (@@NTEST@@) e a rotina de recurso aplicada ao m\^es 8 (@@NVAL@@). Random Forest base:
@@NEST@@ \'arvores, profundidade m\'axima @@DEPTH@@, com acur\'acia de \textbf{@@ACC@@} no teste. Foram
varridas \textbf{@@NSCAN@@ inst\^ancias} negadas pelo modelo (classe ``Standard''), buscando a
transi\c{c}\~ao para ``Good''.

\paragraph{Problema e m\'etodos.} Busca-se a perturba\c{c}\~ao m\'inima $\mathbf{a}$ tal que
$\mathbf{x}'=\mathbf{x}+\mathbf{a}$ inverta a decis\~ao da floresta, minimizando $\sum_d w_d|a_d|$
($w_d=1/\mathrm{std}(x_d)$), sob imutabilidade, direcionalidade, dom\'inio inteiro e a rela\c{c}\~ao
$\textit{Annual\_Income}=12\cdot\textit{Monthly\_Inhand\_Salary}$. \textbf{Crit\'erio de sucesso (ambos
os m\'etodos):} a decis\~ao real da floresta, $\textsc{predict}(\mathbf{x}')=\text{Good}$ --- o
\emph{argmax} da probabilidade m\'edia das \'arvores. Como esse voto suave \'e linear nas vari\'aveis
de ativa\c{c}\~ao de folha, o MILP o representa exatamente via $\sum_{t,i} p_{t,i}[c]\,z_{t,i}$.
\textbf{(i) Exato (MILP):} unicidade de folha, consist\^encia de caminho (\textit{Big-M} ajustado por
restri\c{c}\~ao, em vez de um $M$ global, para evitar erros num\'ericos de roteamento) e domin\^ancia da
classe alvo. \textbf{(ii) Heur\'istica:} construtiva gulosa guiada pela topologia (com m\'ultiplos
rein\'icios) combinada a uma construtiva guiada por custo, seguidas de busca local (poda + redu\c{c}\~ao
de magnitude). Ambos usam os \emph{mesmos} pesos e regras, garantindo compara\c{c}\~ao justa.

\section{Resultados computacionais e robustez}

\subsection*{Viabilidade do recurso}
Das @@NSCAN@@ inst\^ancias negadas, o solver exato encontrou recurso vi\'avel em \textbf{@@MILPVIAB@@
(@@TAXAVIAB@@)}; a heur\'istica, em \textbf{@@HEURVIAB@@}. Os dois m\'etodos \textbf{concordaram quanto
\`a (in)viabilidade em @@CONCORD@@ (@@CONCORDPCT@@)} dos casos. A baixa taxa de viabilidade \'e um
resultado relevante de \emph{actionability}: sob as travas de neg\'ocio, grande parte dos perfis n\~ao
admite recurso sem alterar atributos imut\'aveis.

\subsection*{Compara\c{c}\~ao direta (inst\^ancias vi\'aveis, floresta base)}
\begin{table}[H]\centering\small
\caption{MILP exato vs.\ heur\'istica nas inst\^ancias com recurso vi\'avel.}\label{tab:cmp}
\begin{tabular}{r cc cc c}
\toprule
 & \multicolumn{2}{c}{MILP (exato)} & \multicolumn{2}{c}{Heur\'istica} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Inst. & Custo & Tempo(s) & Custo & Tempo(s) & Gap \\
\midrule
@@TABCMP@@
\bottomrule
\end{tabular}
\end{table}

\noindent Nas inst\^ancias resolvidas por ambos (@@NGAP@@), a heur\'istica \textbf{igualou o custo
\'otimo em @@NZERO@@} delas (\textit{gap} $0$), com m\'edia @@GAPMED@@ e desvios pontuais de at\'e
@@GAPMAX@@ em perfis dif\'iceis. Os \textit{gaps} ligeiramente \emph{negativos} (heur\'istica mais
barata) n\~ao indicam falha do solver: o MILP \'e \'otimo para a \emph{lineariza\c{c}\~ao} \textit{Big-M}
da floresta, ao passo que a heur\'istica \'e validada diretamente pelo classificador real
($\textsc{predict}$), revelando a pequena folga dessa modelagem. Em tempo de CPU na floresta base, o
m\'etodo mais r\'apido foi \textbf{@@BASEFAST@@} (m\'edias: MILP @@TMMILP@@s, heur\'istica @@TMHEUR@@s)
--- o solver \'e muito eficiente em florestas pequenas e ainda \emph{prova} a inviabilidade quase
instantaneamente.

\begin{figure}[H]\centering
\includegraphics[width=.78\linewidth]{@@FIGTEMPO@@}
\caption{Tempo de CPU por inst\^ancia vi\'avel (floresta base).}
\end{figure}
@@FIGCUSTO@@

\subsection*{An\'alise de escalabilidade / robustez}
Variou-se o tamanho da floresta (n\'umero de \'arvores e profundidade), repetindo o experimento sobre
m\'ultiplas inst\^ancias. A coluna \emph{Conv.\ MILP} \'e a fra\c{c}\~ao de inst\^ancias em que o solver
retornou solu\c{c}\~ao \'otima dentro do limite de tempo.

\begin{table}[H]\centering\small
\caption{Escalabilidade: tempos m\'edios e robustez ao crescer a floresta.}\label{tab:esc}
\begin{tabular}{rr r rr rr}
\toprule
\#\'Arv. & Prof. & Folhas & $\bar t$ MILP(s) & $\bar t$ Heur(s) & Conv.\ MILP & Gap m\'edio \\
\midrule
@@TABESC@@
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[H]\centering
\includegraphics[width=.74\linewidth]{@@FIGESC@@}
\caption{Tempo de CPU m\'edio vs.\ tamanho da floresta (escala log; faixa $=\pm1$ desvio-padr\~ao).}
\label{fig:esc}
\end{figure}

\noindent Do menor ao maior tamanho testado, o tempo m\'edio do MILP cresceu por um fator de
\textbf{@@FATMILP@@}, contra \textbf{@@FATHEUR@@} da heur\'istica --- @@FRASEESCALA@@.

\section{Discuss\~ao e conclus\~oes}

\paragraph{An\'alise cr\'itica.} Em \emph{qualidade}, a heur\'istica foi competitiva: igualou o custo
\'otimo na maioria das inst\^ancias vi\'aveis (\textit{gap} m\'edio @@GAPMED@@; $0\%$ nas configura\c{c}\~oes
de escalabilidade) e concordou com o solver quanto \`a (in)viabilidade em @@CONCORDPCT@@ dos casos,
ainda que com desvios pontuais maiores em perfis dif\'iceis. Em \emph{tempo}, o MILP foi muito eficiente nas florestas rasas e pequenas
(d\'ecimos de segundo) e tem a vantagem de \emph{certificar} a inviabilidade quase instantaneamente ---
algo que a heur\'istica n\~ao faz (apenas n\~ao encontra solu\c{c}\~ao). Contudo, ao crescer a floresta,
o tempo do solver tornou-se \textbf{vol\'atil}: o \emph{branch-and-cut} sobre milhares de vari\'aveis
bin\'arias $z_{t,i}$ enfrenta inst\^ancias NP-dif\'iceis isoladas que disparam o tempo (pico de
@@MILPPICO@@\,s, desvio-padr\~ao de at\'e @@MILPSTD@@\,s), enquanto o tempo da heur\'istica cresce de
forma \textbf{previs\'ivel} (fator @@FATHEUR@@ do menor ao maior porte, contra @@FATMILP@@ do solver).
\'E justamente esse o gargalo de tempo do m\'etodo exato apontado na literatura.

\paragraph{Conclus\~oes.} (1) Os m\'etodos s\~ao \textbf{consistentes}: concordam em @@CONCORDPCT@@ dos
casos e a heur\'istica reproduz o custo \'otimo quando ambos resolvem --- valida\c{c}\~ao forte da
heur\'istica proposta. (2) Quando se exige \emph{otimalidade certificada} ou \emph{prova de
inviabilidade}, e a floresta \'e pequena, o \textbf{MILP exato} \'e prefer\'ivel. (3) Para a
\textbf{rotina operacional} (florestas maiores, grandes lotes com lat\^encia limitada), a robustez e
\textbf{previsibilidade} de tempo da heur\'istica --- sem o risco de picos NP-dif\'iceis do solver --- a
tornam a op\c{c}\~ao mais segura, mantendo qualidade de solu\c{c}\~ao pr\'oxima \`a \'otima. (4) Como
limita\c{c}\~ao, sob as travas de neg\'ocio a \emph{actionability} \'e baixa (apenas @@TAXAVIAB@@ das
inst\^ancias admitem recurso vi\'avel), o que refor\c{c}a a import\^ancia de calibrar as regras.

\end{document}
"""


def _tex_escape(s):
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def montar_tex(scan, cmp, esc, meta, figs):
    hw = _tex_escape(
        f"{platform.processor() or platform.machine()} | {platform.system()} {platform.release()}")
    n_scan = meta["n_scan"]
    milp_viab = meta["milp_viaveis"]; heur_viab = meta["heur_viaveis"]; concord = meta["concordancia"]
    taxa_viab = 100.0 * milp_viab / max(n_scan, 1)
    concord_pct = 100.0 * concord / max(n_scan, 1)

    gaps = cmp["gap"].dropna()
    gap_med = f"{gaps.mean()*100:.2f}\\%" if len(gaps) else "--"
    gap_max = f"{gaps.max()*100:.2f}\\%" if len(gaps) else "--"
    n_zero = int((gaps.abs() < 5e-3).sum())

    tm_milp = cmp["milp_tempo"].mean() if len(cmp) else float("nan")
    tm_heur = cmp["heur_tempo"].mean() if len(cmp) else float("nan")

    e = esc.sort_values("total_folhas"); e0, e1 = e.iloc[0], e.iloc[-1]
    fator_milp = e1["milp_tempo_medio"] / max(e0["milp_tempo_medio"], 1e-9)
    fator_heur = e1["heur_tempo_medio"] / max(e0["heur_tempo_medio"], 1e-9)
    base_fast = "MILP" if tm_milp < tm_heur else "a heur\\'istica"
    milp_pico = e["milp_tempo_medio"].max()
    milp_std_max = e["milp_tempo_std"].max()
    frase = (f"evidenciando que o tempo do solver, embora baixo em m\\'edia, \\'e \\emph{{vol\\'atil}} "
             f"--- atingindo \\textbf{{{milp_pico:.1f}\\,s}} em uma das configura\\c{{c}}\\~oes "
             f"(desvio-padr\\~ao de at\\'e {milp_std_max:.1f}\\,s) ---, comportamento t\\'ipico de "
             f"problemas NP-dif\\'iceis, enquanto a heur\\'istica cresce de forma mais previs\\'ivel")

    fig_custo = ""
    if figs.get("custo"):
        fig_custo = (r"\begin{figure}[H]\centering\includegraphics[width=.70\linewidth]{"
                     + os.path.relpath(figs["custo"], OUT)
                     + r"}\caption{Custo da solu\c{c}\~ao (MILP \'otimo vs.\ heur\'istica) "
                       r"nas inst\^ancias vi\'aveis.}\end{figure}")

    rep = {
        "@@PYVER@@": platform.python_version(),
        "@@HW@@": hw,
        "@@NFEAT@@": str(meta["n_features"]),
        "@@NTRAIN@@": f"{meta['n_treino']:,}".replace(",", "."),
        "@@NTEST@@": f"{meta['n_teste']:,}".replace(",", "."),
        "@@NVAL@@": f"{meta['n_val']:,}".replace(",", "."),
        "@@NEST@@": str(meta["rf_base"]["n_estimators"]),
        "@@DEPTH@@": str(meta["rf_base"]["max_depth"]),
        "@@ACC@@": f"{meta['acuracia_teste']*100:.1f}\\%",
        "@@NSCAN@@": str(n_scan),
        "@@MILPVIAB@@": str(milp_viab),
        "@@HEURVIAB@@": str(heur_viab),
        "@@TAXAVIAB@@": f"{taxa_viab:.0f}\\%",
        "@@CONCORD@@": f"{concord}/{n_scan}",
        "@@CONCORDPCT@@": f"{concord_pct:.0f}\\%",
        "@@TABCMP@@": tabela_comparacao_tex(cmp),
        "@@NGAP@@": str(len(gaps)),
        "@@NZERO@@": str(n_zero),
        "@@GAPMED@@": gap_med,
        "@@GAPMAX@@": gap_max,
        "@@BASEFAST@@": base_fast,
        "@@TMMILP@@": _fmt(tm_milp, 3),
        "@@TMHEUR@@": _fmt(tm_heur, 3),
        "@@FIGTEMPO@@": os.path.relpath(figs["tempo"], OUT),
        "@@FIGCUSTO@@": fig_custo,
        "@@TABESC@@": tabela_escala_tex(esc),
        "@@FIGESC@@": os.path.relpath(figs["esc"], OUT),
        "@@FATMILP@@": f"{fator_milp:.1f}$\\times$",
        "@@FATHEUR@@": f"{fator_heur:.1f}$\\times$",
        "@@FRASEESCALA@@": frase,
        "@@MILPPICO@@": f"{milp_pico:.1f}",
        "@@MILPSTD@@": f"{milp_std_max:.1f}",
    }
    tex = TEMPLATE
    for k, v in rep.items():
        tex = tex.replace(k, v)
    return tex


def main():
    scan, cmp, esc, meta = carregar()
    figs = {
        "tempo": grafico_tempo_instancia(cmp),
        "esc": grafico_escalabilidade(esc),
        "custo": grafico_custo(cmp),
    }
    tex = montar_tex(scan, cmp, esc, meta, figs)
    tex_path = os.path.join(OUT, "Executavel_2_4_PO201.tex")
    with open(tex_path, "w") as f:
        f.write(tex)
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        "Executavel_2_4_PO201.tex"], cwd=OUT,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pdf = os.path.join(OUT, "Executavel_2_4_PO201.pdf")
    print("PDF gerado:", pdf, "OK" if os.path.exists(pdf) else "FALHOU")


if __name__ == "__main__":
    main()
