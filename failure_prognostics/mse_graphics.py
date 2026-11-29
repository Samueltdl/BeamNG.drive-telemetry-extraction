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


def fmt_pt_decimal(val, _pos):
    if val >= 1:
        return f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:.1f}".replace(".", ",")
    if val >= 0.1:
        return f"{val:.1f}".replace(".", ",")
    if val >= 0.01:
        return f"{val:.2f}".replace(".", ",")
    return f"{val:.3f}".replace(".", ",")


arq_pas = localizar_csv("resultados_por_passada_sigmoid.csv")
PASTA_SAIDA = arq_pas.parent / "figuras_secao_4_2"
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

df_pas = pd.read_csv(arq_pas)
df_res = pd.read_csv(localizar_csv("resumo_8_cenarios_sigmoid.csv"))
df_cr = pd.read_csv(localizar_csv("causa_raiz_resumo_sigmoid.csv"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

veiculos_ordem = [
    ("covet", "Ibishu Covet (I4 Transv. / FWD)"),
    ("etki", "ETK I-Series (I6 Long. / RWD)"),
    ("bolide", "Civetta Bolide (V8 Central / RWD)"),
    ("sunburst", "Hirochi Sunburst (Boxer-4 / AWD)"),
]

# ==============================================================================
# FIGURA 4.3: Degradação Termodinâmica — Zonas de Semáforo + Antecipação
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 8.4), dpi=200)
axes = axes.flatten()
y_min_t, y_max_t = 0.0005, 18.0

for idx, (pref, titulo) in enumerate(veiculos_ordem):
    ax = axes[idx]
    cid = f"{pref}_termico"
    g = df_pas[df_pas["cenario_id"] == cid].sort_values("numero_passada")
    r = df_res[df_res["cenario_id"] == cid].iloc[0]

    x = g["numero_passada"].values
    y = g["erro_mse"].values
    limiar = float(r["limiar_alerta"])
    k_alerta = int(r["k_alerta"])
    k_quebra = int(r["k_quebra"])
    delta_k = int(r["delta_k_ia"])
    antecip_str = f"{float(r['antecipacao_pct']):.1f}%".replace(".", ",")
    k_130 = int(g[g["temp_agua_max"] >= 130.0]["numero_passada"].iloc[0])

    ax.axhspan(y_min_t, limiar, color="#e6f4ea", alpha=0.85, zorder=0)
    ax.axhspan(limiar, y_max_t, color="#fce8e6", alpha=0.55, zorder=0)
    ax.axhline(limiar, color="#c62828", linestyle="--", linewidth=1.6, zorder=2)

    ax.axvline(k_alerta, color="#c62828", linestyle=":", linewidth=1.3, alpha=0.8, zorder=2)
    ax.axvline(k_130, color="#ef6c00", linestyle=":", linewidth=1.3, alpha=0.85, zorder=2)
    ax.axvline(k_quebra, color="#212121", linestyle="-", linewidth=1.5, alpha=0.85, zorder=2)

    ax.plot(x, y, color="#37474f", linewidth=2.0, zorder=3)
    mask_ok = y < limiar
    mask_al = (y >= limiar) & (x < k_quebra)
    ax.scatter(x[mask_ok], y[mask_ok], color="#2e7d32", s=24, zorder=4, edgecolor="white", linewidth=0.5)
    ax.scatter(x[mask_al], y[mask_al], color="#d32f2f", s=20, zorder=4)

    y_ka = float(g[g["numero_passada"] == k_alerta]["erro_mse"].iloc[0])
    ax.scatter([k_alerta], [y_ka], color="#d32f2f", s=95, zorder=6, edgecolor="white", linewidth=1.2)
    ax.scatter([k_quebra], [y[-1]], color="#111111", marker="X", s=105, zorder=6, edgecolor="white", linewidth=0.8)

    y_arrow = 6.2 if pref != "bolide" else 3.2
    ax.annotate("", xy=(k_quebra, y_arrow), xytext=(k_alerta, y_arrow),
                arrowprops=dict(arrowstyle="<->", color="#1565c0", lw=1.8))
    x_mid = (k_alerta + k_quebra) / 2.0
    ax.text(x_mid, y_arrow * 1.25, f"Antecipação da IA: {delta_k} passadas ({antecip_str})",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0d47a1",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#90caf9", alpha=0.95))

    lim_str = f"{limiar:.4f}".replace(".", ",")
    ax.text(k_quebra * 0.97, limiar * 0.42, f"Zona Normal (< {lim_str})",
            ha="right", va="center", fontsize=8.0, color="#1b5e20", fontweight="bold", alpha=0.9)
    ax.text(k_alerta + max(0.8, k_quebra * 0.018), y_min_t * 1.55, f"Alerta IA\n(p. {k_alerta})",
            ha="left", va="bottom", fontsize=8.0, color="#b71c1c", fontweight="bold")

    if pref == "bolide":
        ax.text(k_130 + 0.9, 0.028, f"Água 130 °C\n(p. {k_130})", ha="left", va="bottom", fontsize=7.9, color="#e65100", fontweight="bold")
    elif pref == "sunburst":
        ax.text(k_130 - 0.9, 0.032, f"Água 130 °C\n(p. {k_130})", ha="right", va="bottom", fontsize=7.9, color="#e65100", fontweight="bold")
    else:
        ax.text(k_130 + max(0.8, k_quebra * 0.015), 0.032, f"Água 130 °C\n(p. {k_130})", ha="left", va="bottom", fontsize=7.9, color="#e65100", fontweight="bold")

    ax.text(k_quebra - max(0.8, k_quebra * 0.018), y_min_t * 1.55, f"Quebra\n(p. {k_quebra})",
            ha="right", va="bottom", fontsize=8.0, color="#111111", fontweight="bold")

    ax.set_yscale("log")
    ax.set_ylim(y_min_t, y_max_t)
    ax.set_yticks([0.001, 0.01, 0.1, 1.0, 10.0])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_pt_decimal))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(0, k_quebra + max(2.0, k_quebra * 0.05))
    ax.set_title(titulo, fontweight="bold", pad=8)
    ax.set_xlabel("Passada de Arrancada ($k$)")
    ax.set_ylabel("Erro de Reconstrução (MSE)")
    ax.grid(True, which="major", axis="both", linestyle="--", alpha=0.35, color="#90a4ae")

legend_elements = [
    Patch(facecolor="#e6f4ea", edgecolor="#81c784", label="Zona Normal (motor saudável)"),
    Patch(facecolor="#fce8e6", edgecolor="#e57373", label="Zona de Alerta (anomalia detectada)"),
    Line2D([0], [0], color="#c62828", lw=1.6, ls="--", label=r"Limiar automático ($\mu + 3\sigma$)"),
    Line2D([0], [0], marker="o", color="#37474f", markerfacecolor="#2e7d32", markersize=6, label="Passada normal"),
    Line2D([0], [0], marker="o", color="#37474f", markerfacecolor="#d32f2f", markersize=6, label="Passada em alerta"),
    Line2D([0], [0], marker="X", color="w", markerfacecolor="#111111", markersize=8, label="Quebra do motor"),
]
fig.legend(handles=legend_elements, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.945), frameon=True, framealpha=0.96)
fig.suptitle("Detecção Precoce na Degradação Térmica: Curva de Erro da IA vs. Zona de Normalidade",
             fontsize=13, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0, 0, 1, 0.875])
plt.savefig(PASTA_SAIDA / "fig_4_3_mse_termico.png", dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURA 4.4: Excesso de Torque — Alerta Imediato da IA vs. Aviso Tardio da ECU
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=200)
axes = axes.flatten()
y_min_q, y_max_q = 0.0008, 9.0

for idx, (pref, titulo) in enumerate(veiculos_ordem):
    ax = axes[idx]
    cid = f"{pref}_torque"
    g = df_pas[df_pas["cenario_id"] == cid].sort_values("numero_passada")
    r = df_res[df_res["cenario_id"] == cid].iloc[0]

    x = g["numero_passada"].values
    y = g["erro_mse"].values
    limiar = float(r["limiar_alerta"])
    k_alerta = int(r["k_alerta"])
    k_quebra = int(r["k_quebra"])
    delta_k = int(r["delta_k_ia"])
    antecip_str = f"{float(r['antecipacao_pct']):.0f}%"

    ax.axhspan(y_min_q, limiar, color="#e6f4ea", alpha=0.85, zorder=0)
    ax.axhspan(limiar, y_max_q, color="#fce8e6", alpha=0.55, zorder=0)
    ax.axhline(limiar, color="#c62828", linestyle="--", linewidth=1.6, zorder=2)
    ax.axvline(k_alerta, color="#c62828", linestyle=":", linewidth=1.3, alpha=0.8, zorder=2)
    ax.axvline(k_quebra, color="#212121", linestyle="-", linewidth=1.5, alpha=0.85, zorder=2)

    ax.plot(x, y, color="#37474f", linewidth=2.3, zorder=3)
    ax.scatter([x[0]], [y[0]], color="#2e7d32", s=75, zorder=5, edgecolor="white", linewidth=1.0)
    ax.scatter(x[1:-1], y[1:-1], color="#d32f2f", s=65, zorder=5, edgecolor="white", linewidth=0.9)
    ax.scatter([k_alerta], [y[1]], color="#d32f2f", s=110, zorder=6, edgecolor="white", linewidth=1.3)
    ax.scatter([k_quebra], [y[-1]], color="#111111", marker="X", s=120, zorder=6, edgecolor="white", linewidth=0.9)

    y_arrow = 3.0 if pref != "sunburst" else 3.8
    ax.annotate("", xy=(k_quebra, y_arrow), xytext=(k_alerta, y_arrow),
                arrowprops=dict(arrowstyle="<->", color="#1565c0", lw=1.8))
    x_mid = (k_alerta + k_quebra) / 2.0
    ax.text(x_mid, y_arrow * 1.22, f"Antecipação: {delta_k} passadas ({antecip_str})",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0d47a1",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#90caf9", alpha=0.95))

    razao_str = f"{y[1] / limiar:.1f}".replace(".", ",")
    txt_alerta = f"Alerta IA (p. {k_alerta})\n{razao_str}× acima do limiar"
    y_box = np.sqrt(y[1] * limiar)

    if pref == "covet":
        ax.annotate(
            txt_alerta,
            xy=(k_alerta, y[1]),
            xytext=(k_alerta + 0.18, 0.55),
            ha="left", va="center", fontsize=8.0, color="#b71c1c", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#ef9a9a", alpha=0.94),
            arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.0),
        )
    else:
        ax.text(k_alerta + (0.35 if k_quebra > 6 else 0.12), y_box,
                txt_alerta, ha="left", va="center", fontsize=8.0, color="#b71c1c", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#ef9a9a", alpha=0.94))

    lim_str = f"{limiar:.4f}".replace(".", ",")
    ax.text(k_quebra - (0.30 if k_quebra > 6 else 0.10), limiar * 0.56,
            f"Zona Normal (< {lim_str})", ha="right", va="center", fontsize=8.0, color="#1b5e20", fontweight="bold")
    ax.text(k_quebra - (0.30 if k_quebra > 6 else 0.10), y_min_q * 1.40,
            f"Quebra + Alerta ECU\n(p. {k_quebra} — tarde demais)",
            ha="right", va="bottom", fontsize=7.9, color="#111111", fontweight="bold")

    ax.set_yscale("log")
    ax.set_ylim(y_min_q, y_max_q)
    ax.set_yticks([0.001, 0.01, 0.1, 1.0])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_pt_decimal))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(0.55, k_quebra + (0.65 if k_quebra > 6 else 0.35))
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.set_title(titulo, fontweight="bold", pad=8)
    ax.set_xlabel("Passada de Arrancada ($k$)")
    ax.set_ylabel("Erro de Reconstrução (MSE)")
    ax.grid(True, which="major", axis="both", linestyle="--", alpha=0.35, color="#90a4ae")

legend_elements_q = [
    Patch(facecolor="#e6f4ea", edgecolor="#81c784", label="Zona Normal (baseline saudável)"),
    Patch(facecolor="#fce8e6", edgecolor="#e57373", label="Zona de Alerta (anomalia detectada)"),
    Line2D([0], [0], color="#c62828", lw=1.6, ls="--", label=r"Limiar automático ($\mu + 3\sigma$)"),
    Line2D([0], [0], marker="o", color="#37474f", markerfacecolor="#2e7d32", markersize=6, label="Baseline (p. 1)"),
    Line2D([0], [0], marker="o", color="#37474f", markerfacecolor="#d32f2f", markersize=6, label="Alerta precoce da IA"),
    Line2D([0], [0], marker="X", color="w", markerfacecolor="#111111", markersize=8, label="Quebra (e 1º aviso da ECU)"),
]
fig.legend(handles=legend_elements_q, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.945), frameon=True, framealpha=0.96)
fig.suptitle("Detecção Precoce na Sobrecarga por Torque: Alerta Imediato da IA vs. Aviso Tardio da ECU",
             fontsize=13, fontweight="bold", y=0.985)
plt.tight_layout(rect=[0, 0, 1, 0.875])
plt.savefig(PASTA_SAIDA / "fig_4_4_mse_torque.png", dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURA 4.5: Mapa de Calor da Decomposição do Erro MSE por Sensor (Causa Raiz)
# ==============================================================================
ordem_cen = [
    "covet_termico", "etki_termico", "bolide_termico", "sunburst_termico",
    "covet_torque", "etki_torque", "bolide_torque", "sunburst_torque",
]
labels_cen = [
    "Covet — Térmico (FWD)", "ETK I-Series — Térmico (RWD)",
    "Bolide — Térmico (RWD)", "Sunburst — Térmico (AWD)",
    "Covet — Torque (FWD)", "ETK I-Series — Torque (RWD)",
    "Bolide — Torque (RWD)", "Sunburst — Torque (AWD)",
]
ordem_sens = [
    "engineBlockTemperature", "oil_temperature", "water_temperature", "exhaustTemperature",
    "wheelspeed", "turboBoost", "rpm", "engine_load", "turboRPM", "exhaust_flow",
]
labels_sens = [
    "Temp.\nBloco", "Temp.\nÓleo", "Temp.\nÁgua", "Temp.\nEscape",
    "Vel.\nRodas", "Pressão\nTurbo", "RPM", "Carga\nMotor", "Rotação\nTurbo", "Fluxo\nEscape",
]

piv = df_cr.pivot(index="cenario_id", columns="sensor", values="contribuicao_pct").loc[ordem_cen, ordem_sens]
mat = piv.values

fig, ax = plt.subplots(figsize=(12.2, 5.9), dpi=200)
im = ax.imshow(mat, cmap="YlOrRd", aspect="auto", vmin=0, vmax=90)

for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        val = mat[i, j]
        cor_txt = "white" if val >= 48 else "#111111"
        peso = "bold" if val >= 10 else "normal"
        val_str = f"{val:.1f}%".replace(".", ",")
        ax.text(j, i, val_str, ha="center", va="center", color=cor_txt, fontsize=8.6, fontweight=peso)

ax.axhline(3.5, color="#111111", linewidth=2.2)
ax.axvline(3.5, color="#111111", linewidth=2.0, linestyle="--")
ax.set_xticks(np.arange(len(labels_sens)))
ax.set_xticklabels(labels_sens, fontsize=9.2)
ax.set_yticks(np.arange(len(labels_cen)))
ax.set_yticklabels(labels_cen, fontsize=9.3)

ax.text(1.5, -0.72, "Subsistema Térmico (4 sensores)", ha="center", va="bottom",
        fontsize=9.8, fontweight="bold", color="#8b0000")
ax.text(6.5, -0.72, "Dinâmica de Tração e Sobrealimentação (6 sensores)", ha="center", va="bottom",
        fontsize=9.8, fontweight="bold", color="#1f4e79")

cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
cbar.set_label("Contribuição Média no MSE Anômalo (%)", fontsize=9.5)
ax.set_title("Decomposição do Erro de Reconstrução (MSE) por Sensor nas Passadas Anômalas — Análise de Causa Raiz",
             fontsize=12.0, fontweight="bold", pad=32)
plt.tight_layout()
plt.savefig(PASTA_SAIDA / "fig_4_5_causa_raiz_sensores.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"✅ Figuras finais da Seção 4.2 exportadas em 300 DPI em:\n   {PASTA_SAIDA}")
