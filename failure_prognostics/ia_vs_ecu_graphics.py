from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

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


arq_res = localizar_csv("resumo_8_cenarios_sigmoid.csv")
PASTA_SAIDA = arq_res.parent / "figuras_secao_4_4"
PASTA_SAIDA.mkdir(parents=True, exist_ok=True)

df_res = pd.read_csv(arq_res)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.6,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

ordem_cen = [
    "covet_termico", "etki_termico", "bolide_termico", "sunburst_termico",
    "covet_torque", "etki_torque", "bolide_torque", "sunburst_torque",
]
labels_cen = [
    "Ibishu Covet — Térmico",
    "ETK I-Series — Térmico",
    "Civetta Bolide — Térmico",
    "Hirochi Sunburst — Térmico",
    "Ibishu Covet — Torque",
    "ETK I-Series — Torque",
    "Civetta Bolide — Torque",
    "Hirochi Sunburst — Torque",
]

df_ord = df_res.set_index("cenario_id").loc[ordem_cen].reset_index()

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13.8, 6.2), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]}
)

# ==============================================================================
# PAINEL (a): Comparação de F1-Score nos 8 cenários (Autoencoder vs. ECU)
# ==============================================================================
y_pos = np.array([8.5, 7.5, 6.5, 5.5, 3.5, 2.5, 1.5, 0.5])
h = 0.34

f1_ia = df_ord["f1_score"].values
f1_ecu = df_ord["ecu_f1_score"].values

ax1.barh(y_pos + h / 2, f1_ia, height=h, color="#1565c0", edgecolor="white", label="Autoencoder (IA)")
ax1.barh(y_pos - h / 2, f1_ecu, height=h, color="#b0bec5", edgecolor="white", label="ECU Original (check_engine)")

for yp, v_ia, v_ecu in zip(y_pos, f1_ia, f1_ecu):
    ax1.text(v_ia + 0.015, yp + h / 2, f"{v_ia:.3f}".replace(".", ","), va="center", ha="left",
             fontsize=8.5, fontweight="bold", color="#0d47a1")
    lbl_ecu = f"{v_ecu:.3f}".replace(".", ",") if v_ecu > 0 else "0,000 (não acionou)"
    ax1.text(v_ecu + 0.015, yp - h / 2, lbl_ecu, va="center", ha="left",
             fontsize=8.1, color="#546e7a", fontweight="bold" if v_ecu > 0 else "normal")

ax1.axhline(4.5, color="#cfd8dc", linestyle="--", linewidth=1.3)
ax1.text(0.01, 9.10, "Degradação Térmica (F1 médio: IA 0,990 vs. ECU 0,013)",
         fontsize=8.8, fontweight="bold", color="#b71c1c", va="bottom")
ax1.text(0.01, 4.00, "Excesso de Torque (F1 médio: IA 1,000 vs. ECU 0,392)",
         fontsize=8.8, fontweight="bold", color="#0d47a1", va="bottom")

ax1.set_yticks(y_pos)
ax1.set_yticklabels(labels_cen, fontsize=9.1, fontweight="bold")
ax1.set_xlim(0, 1.22)
ax1.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
ax1.set_ylim(-0.2, 9.65)
ax1.set_xlabel("F1-Score (quanto mais próximo de 1,0, melhor)", fontweight="bold")
ax1.set_title("(a) Desempenho Diagnóstico por Cenário (F1-Score)", fontweight="bold", pad=28)
ax1.grid(axis="x", linestyle=":", alpha=0.45)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, framealpha=0.95)

# ==============================================================================
# PAINEL (b): Superação do Recall Gap nas 203 Passadas de Degradação Real
# ==============================================================================
categorias = ["Autoencoder\n(Modelo Proposto)", "ECU Original\n(check_engine)"]
x = np.arange(len(categorias))
w = 0.56

tp_ia = int(df_ord["TP"].sum())
fn_ia = int(df_ord["FN"].sum())
tp_ecu = int(df_ord["ecu_TP"].sum())
fn_ecu = int(df_ord["ecu_FN"].sum())
total_pos = tp_ia + fn_ia

tp_vals = np.array([tp_ia, tp_ecu])
fn_vals = np.array([fn_ia, fn_ecu])

ax2.bar(x, tp_vals, width=w, color="#2e7d32", edgecolor="white", linewidth=1.2, label="Falhas Detectadas (TP)")
ax2.bar(x, fn_vals, bottom=tp_vals, width=w, color="#c62828", edgecolor="white", linewidth=1.2, label="Falhas Omissas (FN)")

ax2.text(0, tp_ia / 2, f"{tp_ia} acertos\n({tp_ia / total_pos * 100:.1f}%)".replace(".", ","),
         ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
ax2.text(1, tp_ecu + fn_ecu / 2, f"{fn_ecu} omissas\n({fn_ecu / total_pos * 100:.1f}%)".replace(".", ","),
         ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")

ax2.annotate(f"Apenas {fn_ia} FN ({fn_ia / total_pos * 100:.1f}%)\n(atraso de 1 passada)".replace(".", ","),
             xy=(0, total_pos - 0.5), xytext=(0.15, 224),
             ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#b71c1c",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#ef9a9a", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.2))

ax2.annotate(f"Apenas {tp_ecu} TP ({tp_ecu / total_pos * 100:.1f}%)\n(todos na quebra)".replace(".", ","),
             xy=(1, tp_ecu / 2 + 0.5), xytext=(0.48, 34),
             ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1b5e20",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#a5d6a7", alpha=0.95),
             arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.2))

ax2.set_xticks(x)
ax2.set_xticklabels(categorias, fontsize=9.5, fontweight="bold")
ax2.set_xlim(-0.55, 1.55)
ax2.set_ylim(0, 258)
ax2.set_yticks([0, 50, 100, 150, total_pos])
ax2.set_ylabel(f"Passadas em Degradação Real (Total = {total_pos})", fontweight="bold")
ax2.set_title(f"(b) Superação do Recall Gap nas {total_pos} Passadas de Degradação", fontweight="bold", pad=28)
ax2.grid(axis="y", linestyle=":", alpha=0.45)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=True, framealpha=0.95)

fig.text(
    0.5, 0.015,
    "Observação: Nas 18 passadas saudáveis, tanto o Autoencoder quanto a ECU registraram 18 Verdadeiros Negativos (TN) e 0 Falsos Positivos (FP).",
    ha="center", va="bottom", fontsize=8.8, style="italic", color="#37474f",
)

fig.suptitle("Avaliação Quantitativa Global: Autoencoder vs. Alerta Original da ECU (8 Cenários | 221 Passadas)",
             fontsize=12.8, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0.05, 1, 0.93])
plt.savefig(PASTA_SAIDA / "fig_4_9_desempenho_ia_vs_ecu.png", dpi=300, bbox_inches="tight")
plt.close()

print(f"✅ Figura da Seção 4.4 exportada em 300 DPI em:\n   {PASTA_SAIDA}")
