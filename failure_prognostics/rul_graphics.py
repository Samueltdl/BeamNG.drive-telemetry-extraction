from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

PASTA_SCRIPT = Path(__file__).resolve().parent
RAIZ_PROJETO = PASTA_SCRIPT.parent


def localizar_csv(nome_arquivo):
    candidatos = [
        PASTA_SCRIPT / "resultados_experimento" / nome_arquivo,
        PASTA_SCRIPT / nome_arquivo,
        Path.cwd() / nome_arquivo,
        RAIZ_PROJETO / "failure_prognostics" / "resultados_experimento" / nome_arquivo,
    ]
    for c in candidatos:
        if c.exists():
            return c
    encontrados = list(RAIZ_PROJETO.rglob(nome_arquivo))
    if encontrados:
        return encontrados[0]
    raise FileNotFoundError(f"Arquivo '{nome_arquivo}' não encontrado em '{RAIZ_PROJETO}'.")


arq_pas = localizar_csv("resultados_por_passada_sigmoid.csv")
PASTA_SAIDA = arq_pas.parent / "figuras_secao_4_3"
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

df_pas = pd.read_csv(arq_pas)
df_res = pd.read_csv(localizar_csv("resumo_8_cenarios_sigmoid.csv"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

# ==============================================================================
# FIGURA 4.6: Evolução dos 6 Estados Operacionais e Momento de Alerta (IA vs. ECU)
# ==============================================================================
ordem_cen = [
    "covet_termico", "etki_termico", "bolide_termico", "sunburst_termico",
    "covet_torque", "etki_torque", "bolide_torque", "sunburst_torque",
]
labels_cen = [
    "Ibishu Covet (FWD)", "ETK I-Series (RWD)", "Civetta Bolide (RWD)", "Hirochi Sunburst (AWD)",
    "Ibishu Covet (FWD)", "ETK I-Series (RWD)", "Civetta Bolide (RWD)", "Hirochi Sunburst (AWD)",
]

cores_estado = {
    "CALIBRANDO_TENDENCIA": "#a5d6a7",
    "SAUDAVEL":             "#43a047",
    "ANOMALIA_DETECTADA":   "#fbc02d",
    "DANO_PERMANENTE_130C": "#ef6c00",
    "RISCO_QUEBRA_IMINENTE":"#d32f2f",
    "COLAPSO_CATASTROFICO": "#212121",
}

y_pos = np.array([8.5, 7.5, 6.5, 5.5, 3.5, 2.5, 1.5, 0.5])

fig, ax = plt.subplots(figsize=(12.2, 6.6), dpi=200)

for idx, cid in enumerate(ordem_cen):
    yp = y_pos[idx]
    g = df_pas[df_pas["cenario_id"] == cid].sort_values("numero_passada").reset_index(drop=True)
    r = df_res[df_res["cenario_id"] == cid].iloc[0]
    n_tot = len(g)
    w_unit = 100.0 / n_tot

    blocos = []
    est_atual = g.loc[0, "status"]
    ini = 0
    for i in range(1, n_tot):
        if g.loc[i, "status"] != est_atual:
            blocos.append((est_atual, ini, i - 1))
            est_atual = g.loc[i, "status"]
            ini = i
    blocos.append((est_atual, ini, n_tot - 1))

    for est, i0, i1 in blocos:
        x0 = i0 * w_unit
        larg = (i1 - i0 + 1) * w_unit
        ax.barh(yp, larg, left=x0, height=0.58, color=cores_estado[est],
                edgecolor="white", linewidth=0.9, zorder=2)

        n_bloco = i1 - i0 + 1
        if larg >= 9.0:
            txt_cor = "white" if est in ["SAUDAVEL", "DANO_PERMANENTE_130C", "RISCO_QUEBRA_IMINENTE", "COLAPSO_CATASTROFICO"] else "#111111"
            txt_p = f"p. {i0+1}–{i1+1}" if n_bloco > 1 else f"p. {i0+1}"
            ax.text(x0 + larg / 2.0, yp, txt_p, ha="center", va="center",
                    fontsize=8.3, fontweight="bold", color=txt_cor, zorder=3)

    k_al = int(r["k_alerta"])
    x_al = (k_al - 1) * w_unit
    ax.plot([x_al, x_al], [yp - 0.31, yp + 0.34], color="#0d47a1", linewidth=2.3, zorder=5)
    ax.scatter([x_al], [yp + 0.36], marker="v", color="#0d47a1", s=48, zorder=6)

    k_ecu = r["k_ecu"]
    if pd.notna(k_ecu):
        x_ecu = (int(k_ecu) - 0.5) * w_unit
        ax.scatter([x_ecu], [yp - 0.36], marker="^", color="#6a1b9a", edgecolor="white",
                   s=64, linewidth=0.6, zorder=7)

ax.axhline(4.5, color="#cfd8dc", linestyle="--", linewidth=1.4)
ax.text(0.6, 9.14, "PROTOCOLO 1 — DEGRADAÇÃO TÉRMICA (antecipação média: 43,8 passadas | 88,6% da vida útil)",
        fontsize=9.6, fontweight="bold", color="#b71c1c", va="bottom")
ax.text(0.6, 4.04, "PROTOCOLO 2 — EXCESSO DE TORQUE (antecipação média: 4,3 passadas | 60,8% da vida útil)",
        fontsize=9.6, fontweight="bold", color="#0d47a1", va="bottom")

ax.set_yticks(y_pos)
ax.set_yticklabels(labels_cen, fontsize=9.6, fontweight="bold")
ax.set_xlim(0, 100.5)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}%"))
ax.set_ylim(-0.3, 9.75)
ax.set_xlabel("Progresso Normalizado da Vida Útil do Motor (0% = Início do Ensaio | 100% = Colapso Físico)",
              fontsize=9.8, fontweight="bold")
ax.grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

legend_el = [
    Patch(facecolor=cores_estado["CALIBRANDO_TENDENCIA"], edgecolor="white", label="Calibrando Tendência"),
    Patch(facecolor=cores_estado["SAUDAVEL"], edgecolor="white", label="Saudável"),
    Patch(facecolor=cores_estado["ANOMALIA_DETECTADA"], edgecolor="white", label="Anomalia Detectada (Ponto P)"),
    Patch(facecolor=cores_estado["DANO_PERMANENTE_130C"], edgecolor="white", label="Dano Permanente (130 °C)"),
    Patch(facecolor=cores_estado["RISCO_QUEBRA_IMINENTE"], edgecolor="white", label="Risco de Quebra Iminente"),
    Patch(facecolor=cores_estado["COLAPSO_CATASTROFICO"], edgecolor="white", label="Colapso Catastrófico"),
    Line2D([0], [0], marker="v", color="#0d47a1", markersize=7.5, lw=1.8, label="1º Alerta Preditivo da IA"),
    Line2D([0], [0], marker="^", color="w", markerfacecolor="#6a1b9a", markeredgecolor="#6a1b9a", markersize=7.5, label="1º Alerta da ECU (check_engine)"),
]
ax.legend(handles=legend_el, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.13), frameon=True, framealpha=0.96)
ax.set_title("Evolução dos Seis Estados Operacionais e Comparação do Momento de Alerta (IA vs. ECU)",
             fontsize=12.5, fontweight="bold", pad=14)
plt.tight_layout()
plt.savefig(PASTA_SAIDA / "fig_4_6_horizonte_go_nogo.png", dpi=300, bbox_inches="tight")
plt.close()

leg_rul = [
    Line2D([0], [0], color="#37474f", lw=2.0, ls="--", marker="s", markersize=5.5, label="RUL Real (passadas até a quebra)"),
    Line2D([0], [0], color="#c62828", lw=2.4, marker="o", markersize=6.5, label="RUL de Colapso Estimada pela IA (LOVO)"),
    Patch(facecolor="#90caf9", alpha=0.35, label="Faixa de tolerância (±1 passada)"),
    Patch(facecolor="#fce8e6", alpha=0.65, label="Estado Risco Iminente / Colapso"),
]

# ==============================================================================
# FIGURA 4.7: Convergência da RUL de Colapso — DEGRADAÇÃO TERMODINÂMICA (4 veículos)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4), dpi=200)
axes = axes.flatten()

# (a) Ibishu Covet — Térmico (P35..P40)
ax = axes[0]
g = df_pas[df_pas["cenario_id"] == "covet_termico"].sort_values("numero_passada")
sub = g[(g["numero_passada"] >= 35) & (g["numero_passada"] <= 40)].copy()
xp, y_real, y_pred = sub["numero_passada"].values, sub["rul_real_colapso"].values, sub["RUL_Colapso"].values

ax.axvspan(34.7, 40.3, color="#fce8e6", alpha=0.55)
ax.fill_between(xp, np.maximum(0, y_real - 1.0), y_real + 1.0, color="#90caf9", alpha=0.28)
ax.plot(xp, y_real, color="#37474f", linestyle="--", linewidth=2.0, marker="s", markersize=5.5)
ax.plot(xp, y_pred, color="#c62828", linewidth=2.4, marker="o", markersize=7.0)
for x_i, yp_i in zip(xp, y_pred):
    if x_i == 39:
        ax.text(x_i, yp_i - 0.72, f"{yp_i:.1f}".replace(".", ","), ha="center", va="top",
                fontsize=8.3, fontweight="bold", color="#b71c1c")
    else:
        ax.text(x_i, yp_i + 0.65, f"{yp_i:.1f}".replace(".", ","), ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color="#b71c1c")
ax.set_title("(a) Ibishu Covet (I4 Transv. / FWD)", fontweight="bold", pad=8)
ax.set_xlabel("Passada de Arrancada ($k$)")
ax.set_ylabel("Passadas Restantes até a Quebra")
ax.set_ylim(-1.6, 14.5)
ax.set_xlim(34.7, 40.3)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.text(0.97, 0.93, "MAE Risco Iminente (p. 35–39): 4,32 pass.\nConvergência na p. 39: 0,3 vs. 1 real",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.2, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ef9a9a"))
ax.grid(True, linestyle="--", alpha=0.35)

# (b) ETK I-Series — Térmico (P61..P72)
ax = axes[1]
g = df_pas[df_pas["cenario_id"] == "etki_termico"].sort_values("numero_passada")
sub = g[(g["numero_passada"] >= 61) & (g["numero_passada"] <= 72)].copy()
xp, y_real, y_pred = sub["numero_passada"].values, sub["rul_real_colapso"].values, sub["RUL_Colapso"].values

ax.axvspan(61.6, 72.4, color="#fce8e6", alpha=0.55)
ax.fill_between(xp, np.maximum(0, y_real - 1.0), y_real + 1.0, color="#90caf9", alpha=0.28)
ax.plot(xp, y_real, color="#37474f", linestyle="--", linewidth=2.0, marker="s", markersize=5.5)
ax.plot(xp, y_pred, color="#c62828", linewidth=2.4, marker="o", markersize=6.5)
for x_i, yp_i in zip(xp, y_pred):
    if x_i in [61, 62]:
        ax.text(x_i + 0.15, yp_i + 0.85, f"{yp_i:.1f}".replace(".", ","), ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#b71c1c")
    elif x_i == 63:
        ax.text(x_i - 0.15, yp_i - 1.0, f"{yp_i:.1f}".replace(".", ","), ha="right", va="top",
                fontsize=8.2, fontweight="bold", color="#b71c1c")
    elif x_i in [64, 72]:
        ax.text(x_i, yp_i + 0.75, f"{yp_i:.1f}".replace(".", ","), ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#b71c1c")
ax.annotate("Piso conservador (RUL = 0,0)\na partir da p. 64 (8 pass. antes)",
            xy=(67, 0.2), xytext=(66.5, 9.2), ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#0d47a1",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#90caf9", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.1))
ax.set_title("(b) ETK I-Series (I6 Long. / RWD)", fontweight="bold", pad=8)
ax.set_xlabel("Passada de Arrancada ($k$)")
ax.set_ylabel("Passadas Restantes até a Quebra")
ax.set_ylim(-1.6, 20.5)
ax.set_xlim(60.6, 72.4)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.text(0.97, 0.93, "MAE Risco Iminente (p. 62–71): 4,28 pass.\nComportamento conservador (seguro)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.2, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ef9a9a"))
ax.grid(True, linestyle="--", alpha=0.35)

# (c) Civetta Bolide — Térmico (P35..P40, escala symlog)
ax = axes[2]
g = df_pas[df_pas["cenario_id"] == "bolide_termico"].sort_values("numero_passada")
sub = g[(g["numero_passada"] >= 35) & (g["numero_passada"] <= 40)].copy()
xp, y_real, y_pred = sub["numero_passada"].values, sub["rul_real_colapso"].values, sub["RUL_Colapso"].values

ax.axvspan(38.6, 40.3, color="#fce8e6", alpha=0.55)
ax.fill_between(xp, np.maximum(0, y_real - 1.0), y_real + 1.0, color="#90caf9", alpha=0.28)
ax.plot(xp, y_real, color="#37474f", linestyle="--", linewidth=2.0, marker="s", markersize=5.5)
ax.plot(xp, y_pred, color="#c62828", linewidth=2.4, marker="o", markersize=7.0)
for x_i, yp_i in zip(xp, y_pred):
    if x_i == 40:
        ax.text(x_i, 1.4, "0,0", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#b71c1c")
    elif x_i == 39:
        ax.text(x_i - 0.12, yp_i * 0.55, f"{yp_i:.0f}", ha="right", va="top", fontsize=8.2, fontweight="bold", color="#b71c1c")
    else:
        ax.text(x_i, yp_i * 1.25, f"{yp_i:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#b71c1c")
ax.set_yscale("symlog", linthresh=10.0)
ax.set_ylim(-0.6, 6000)
ax.set_yticks([0, 2, 5, 10, 100, 1000])
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v)}"))
ax.set_xlim(34.7, 40.3)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.set_title("(c) Civetta Bolide (V8 Central / RWD — Efeito de Platô)", fontweight="bold", pad=8)
ax.set_xlabel("Passada de Arrancada ($k$)")
ax.set_ylabel("Passadas Restantes (escala mista)")
ax.text(0.03, 0.36, "Platô horizontal de MSE (0,27 → 0,28)\ndistorce extrapolação linear (MAE: 547,4)\n(Estado Dano 130 °C ativo desde p. 10)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0, fontweight="bold", color="#e65100",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ffb74d", alpha=0.95))
ax.grid(True, linestyle="--", alpha=0.35)

# (d) Hirochi Sunburst — Térmico (P39..P44)
ax = axes[3]
g = df_pas[df_pas["cenario_id"] == "sunburst_termico"].sort_values("numero_passada")
sub = g[(g["numero_passada"] >= 39) & (g["numero_passada"] <= 44)].copy()
xp, y_real, y_pred = sub["numero_passada"].values, sub["rul_real_colapso"].values, sub["RUL_Colapso"].values

ax.axvspan(40.6, 44.3, color="#fce8e6", alpha=0.55)
ax.fill_between(xp, np.maximum(0, y_real - 1.0), y_real + 1.0, color="#90caf9", alpha=0.28)
ax.plot(xp, y_real, color="#37474f", linestyle="--", linewidth=2.0, marker="s", markersize=5.5)
ax.plot(xp, y_pred, color="#c62828", linewidth=2.4, marker="o", markersize=7.0)
for x_i, yp_i in zip(xp, y_pred):
    ax.text(x_i, yp_i + 0.85, f"{yp_i:.1f}".replace(".", ","), ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color="#b71c1c")
ax.set_title("(d) Hirochi Sunburst (Boxer-4 / AWD)", fontweight="bold", pad=8)
ax.set_xlabel("Passada de Arrancada ($k$)")
ax.set_ylabel("Passadas Restantes até a Quebra")
ax.set_ylim(-1.0, 16.5)
ax.set_xlim(38.7, 44.3)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.text(0.97, 0.93, "MAE Risco Iminente (p. 41–43): 0,17 pass.\nConvergência dentro de ±1 passada",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.3, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ef9a9a"))
ax.grid(True, linestyle="--", alpha=0.35)

fig.legend(handles=leg_rul, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.945), frameon=True, framealpha=0.96)
fig.suptitle("Convergência da Vida Útil Restante até o Colapso — Protocolo de Degradação Termodinâmica",
             fontsize=12.8, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0, 0, 1, 0.875])
plt.savefig(PASTA_SAIDA / "fig_4_7_rul_termico.png", dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURA 4.8: Convergência da RUL de Colapso — EXCESSO DE TORQUE (4 veículos)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=200)
axes = axes.flatten()

# (a) Ibishu Covet — Torque (P2..P4)
ax = axes[0]
g = df_pas[df_pas["cenario_id"] == "covet_torque"].sort_values("numero_passada")
sub = g[g["numero_passada"] >= 2].copy()
xp, y_real, y_pred = sub["numero_passada"].values, sub["rul_real_colapso"].values, sub["RUL_Colapso"].values

ax.axvspan(3.6, 4.25, color="#fce8e6", alpha=0.55)
ax.fill_between(xp, np.maximum(0, y_real - 1.0), y_real + 1.0, color="#90caf9", alpha=0.28)
ax.plot(xp, y_real, color="#37474f", linestyle="--", linewidth=2.0, marker="s", markersize=5.5)
ax.plot(xp, y_pred, color="#c62828", linewidth=2.4, marker="o", markersize=7.0)
for x_i, yp_i in zip(xp, y_pred):
    ax.text(x_i, yp_i + 0.75, f"{yp_i:.1f}".replace(".", ","), ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color="#b71c1c")
ax.set_title("(a) Ibishu Covet (I4 Transv. / FWD)", fontweight="bold", pad=8)
ax.set_xlabel("Passada de Arrancada ($k$)")
ax.set_ylabel("Passadas Restantes até a Quebra")
ax.set_ylim(-1.2, 22.0)
ax.set_xlim(1.75, 4.25)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.text(0.03, 0.94, "MAE pré-colapso (p. 2–3): 9,95 pass.\nTeto LOVO otimista frente à ruptura precoce\n(Anomalia já detectada na p. 2)",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.0, fontweight="bold", color="#e65100",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ffb74d", alpha=0.95))
ax.grid(True, linestyle="--", alpha=0.35)

# (b) ETK I-Series — Torque (P2..P4)
ax = axes[1]
g = df_pas[df_pas["cenario_id"] == "etki_torque"].sort_values("numero_passada")
sub = g[g["numero_passada"] >= 2].copy()
xp, y_real, y_pred = sub["numero_passada"].values, sub["rul_real_colapso"].values, sub["RUL_Colapso"].values

ax.axvspan(2.6, 4.25, color="#fce8e6", alpha=0.55)
ax.fill_between(xp, np.maximum(0, y_real - 1.0), y_real + 1.0, color="#90caf9", alpha=0.28)
ax.plot(xp, y_real, color="#37474f", linestyle="--", linewidth=2.0, marker="s", markersize=5.5)
ax.plot(xp, y_pred, color="#c62828", linewidth=2.4, marker="o", markersize=7.0)
for x_i, yp_i in zip(xp, y_pred):
    if x_i == 3:
        ax.text(x_i, yp_i - 0.34, f"{yp_i:.1f}".replace(".", ","), ha="center", va="top",
                fontsize=8.3, fontweight="bold", color="#b71c1c")
    else:
        ax.text(x_i, yp_i + 0.28, f"{yp_i:.1f}".replace(".", ","), ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color="#b71c1c")
ax.set_title("(b) ETK I-Series (I6 Long. / RWD)", fontweight="bold", pad=8)
ax.set_xlabel("Passada de Arrancada ($k$)")
ax.set_ylabel("Passadas Restantes até a Quebra")
ax.set_ylim(-0.6, 4.2)
ax.set_xlim(1.75, 4.25)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.text(0.97, 0.93, "MAE Risco Iminente (p. 3): 0,50 pass.\nConvergência dentro de ±1 passada",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.3, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ef9a9a"))
ax.grid(True, linestyle="--", alpha=0.35)

# (c) Civetta Bolide — Torque (P2..P5)
ax = axes[2]
g = df_pas[df_pas["cenario_id"] == "bolide_torque"].sort_values("numero_passada")
sub = g[g["numero_passada"] >= 2].copy()
xp, y_real, y_pred = sub["numero_passada"].values, sub["rul_real_colapso"].values, sub["RUL_Colapso"].values

ax.axvspan(3.6, 5.25, color="#fce8e6", alpha=0.55)
ax.fill_between(xp, np.maximum(0, y_real - 1.0), y_real + 1.0, color="#90caf9", alpha=0.28)
ax.plot(xp, y_real, color="#37474f", linestyle="--", linewidth=2.0, marker="s", markersize=5.5)
ax.plot(xp, y_pred, color="#c62828", linewidth=2.4, marker="o", markersize=7.0)
for x_i, yp_i in zip(xp, y_pred):
    ax.text(x_i, yp_i + 0.36, f"{yp_i:.1f}".replace(".", ","), ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color="#b71c1c")
ax.set_title("(c) Civetta Bolide (V8 Central / RWD)", fontweight="bold", pad=8)
ax.set_xlabel("Passada de Arrancada ($k$)")
ax.set_ylabel("Passadas Restantes até a Quebra")
ax.set_ylim(-0.6, 7.2)
ax.set_xlim(1.75, 5.25)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.text(0.97, 0.93, "MAE Risco Iminente (p. 4): 0,40 pass.\nConvergência na p. 4: 1,4 vs. 1 real",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.3, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ef9a9a"))
ax.grid(True, linestyle="--", alpha=0.35)

# (d) Hirochi Sunburst — Torque (P2..P12)
ax = axes[3]
g = df_pas[df_pas["cenario_id"] == "sunburst_torque"].sort_values("numero_passada")
sub = g[g["numero_passada"] >= 2].copy()
xp, y_real, y_pred = sub["numero_passada"].values, sub["rul_real_colapso"].values, sub["RUL_Colapso"].values

ax.axvspan(2.6, 12.4, color="#fce8e6", alpha=0.55)
ax.fill_between(xp, np.maximum(0, y_real - 1.0), y_real + 1.0, color="#90caf9", alpha=0.28)
ax.plot(xp, y_real, color="#37474f", linestyle="--", linewidth=2.0, marker="s", markersize=5.5)
ax.plot(xp, y_pred, color="#c62828", linewidth=2.4, marker="o", markersize=6.5)
for x_i, yp_i in zip(xp, y_pred):
    if x_i in [2, 3]:
        ax.text(x_i + 0.15, yp_i + 0.50, f"{yp_i:.1f}".replace(".", ","), ha="left", va="bottom",
                fontsize=8.2, fontweight="bold", color="#b71c1c")
    elif x_i in [5, 12]:
        ax.text(x_i, yp_i + 0.50, f"{yp_i:.1f}".replace(".", ","), ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#b71c1c")
ax.annotate("Piso conservador (RUL = 0,0)\na partir da p. 5 (7 pass. antes)",
            xy=(8.0, 0.2), xytext=(9.3, 6.2), ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color="#0d47a1",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#90caf9", alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.1))
ax.set_title("(d) Hirochi Sunburst (Boxer-4 / AWD)", fontweight="bold", pad=8)
ax.set_xlabel("Passada de Arrancada ($k$)")
ax.set_ylabel("Passadas Restantes até a Quebra")
ax.set_ylim(-1.0, 13.0)
ax.set_xlim(1.6, 12.4)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
ax.text(0.97, 0.93, "MAE Risco Iminente (p. 3–11): 4,84 pass.\nComportamento conservador (seguro)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.2, fontweight="bold", color="#b71c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ef9a9a"))
ax.grid(True, linestyle="--", alpha=0.35)

fig.legend(handles=leg_rul, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.945), frameon=True, framealpha=0.96)
fig.suptitle("Convergência da Vida Útil Restante até o Colapso — Protocolo de Sobrecarga por Excesso de Torque",
             fontsize=12.8, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0, 0, 1, 0.875])
plt.savefig(PASTA_SAIDA / "fig_4_8_rul_torque.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"✅ As 3 figuras da Seção 4.3 foram exportadas em 300 DPI em:\n   {PASTA_SAIDA}")
