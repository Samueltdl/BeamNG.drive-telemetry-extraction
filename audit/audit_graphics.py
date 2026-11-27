from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

PASTA_SCRIPT = Path(__file__).resolve().parent
RAIZ_PROJETO = PASTA_SCRIPT.parent

def localizar_csv(nome_arquivo):
    for caminho in [PASTA_SCRIPT / nome_arquivo, Path.cwd() / nome_arquivo, RAIZ_PROJETO / nome_arquivo]:
        if caminho.exists():
            return caminho
    encontrados = list(RAIZ_PROJETO.rglob(nome_arquivo))
    if encontrados:
        return encontrados[0]
    raise FileNotFoundError(f"Arquivo '{nome_arquivo}' não encontrado dentro de '{RAIZ_PROJETO}'.")

df_g = pd.read_csv(localizar_csv('resumo_geral_secao_4_1.csv'))
df_p = pd.read_csv(localizar_csv('resumo_por_passada_secao_4_1.csv'))

veiculos_ordem = [
    ('covet', 'Ibishu Covet — I4 Transv. / FWD'),
    ('etki', 'ETK I-Series — I6 Long. / RWD'),
    ('bolide', 'Civetta Bolide — V8 Central / RWD'),
    ('sunburst', 'Hirochi Sunburst — Boxer-4 / AWD')
]

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 8.5,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9
})

# ==============================================================================
# FIGURA 4.1: Curvas P-F Brutas — Degradação Termodinâmica (Grade 2x2)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), dpi=200)
axes = axes.flatten()

for idx, (pref, titulo) in enumerate(veiculos_ordem):
    ax = axes[idx]
    g = df_p[df_p['cenario_id'] == f'{pref}_termico'].sort_values('numero_passada')
    x = g['numero_passada']

    ax.plot(x, g['water_temp_max'], color='#1f77b4', linewidth=2.0, label='Água (máx.)')
    ax.plot(x, g['oil_temp_max'], color='#d62728', linewidth=2.0, label='Óleo (máx.)')
    ax.plot(x, g['block_temp_max'], color='#ff7f0e', linewidth=1.6, linestyle='-.', label='Bloco (máx.)')
    ax.axhline(130.0, color='#555555', linestyle=':', linewidth=1.2, label='Teto sensor água (130 °C)')

    k_q = int(g['numero_passada'].iloc[-1])
    y_q = float(g['oil_temp_max'].iloc[-1])
    ax.axvline(k_q, color='#222222', linestyle='--', linewidth=1.1, alpha=0.8)

    if pref == 'bolide':
        xy_arrow, xy_text = (k_q, y_q), (k_q - 11, 215)
    elif pref == 'sunburst':
        xy_arrow, xy_text = (k_q, y_q), (k_q - 13, 235)
    elif pref == 'covet':
        xy_arrow, xy_text = (k_q, 240), (k_q - 12, 245)
    else:
        xy_arrow, xy_text = (k_q, 255), (k_q - 21, 250)

    ax.annotate(
        f'Quebra (p. {k_q})', xy=xy_arrow, xytext=xy_text,
        fontsize=8.8, fontweight='bold', color='#222222',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#cccccc', alpha=0.9),
        arrowprops=dict(arrowstyle='->', color='#222222', lw=1.0)
    )

    ax.set_title(titulo, fontweight='bold', pad=8)
    ax.set_xlabel('Número da Passada ($k$)')
    ax.set_ylabel('Temperatura Máxima (°C)')
    ax.set_ylim(75, 310)
    ax.grid(True, linestyle='--', alpha=0.35)
    if idx == 0:
        ax.legend(loc='upper left', frameon=True, framealpha=0.95)

fig.suptitle('Evolução Térmica Bruta (Curva P-F) nos Cenários de Degradação Termodinâmica',
             fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('fig_4_1_curva_pf_termica.png', dpi=300, bbox_inches='tight')
plt.close()

# ==============================================================================
# FIGURA 4.2: Contraste Físico entre Protocolos (Térmico vs. Excesso de Torque)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200)
nomes_curtos = ['Ibishu\nCovet\n(FWD)', 'ETK\nI-Series\n(RWD)', 'Civetta\nBolide\n(RWD)', 'Hirochi\nSunburst\n(AWD)']
x_pos = np.arange(len(veiculos_ordem))
largura = 0.36

oil_term = [df_p[df_p['cenario_id'] == f'{p}_termico']['oil_temp_max'].max() for p, _ in veiculos_ordem]
oil_torq = [df_p[df_p['cenario_id'] == f'{p}_torque']['oil_temp_max'].max() for p, _ in veiculos_ordem]
pass_term = [int(df_g[df_g['cenario_id'] == f'{p}_termico']['total_passadas'].iloc[0]) for p, _ in veiculos_ordem]
pass_torq = [int(df_g[df_g['cenario_id'] == f'{p}_torque']['total_passadas'].iloc[0]) for p, _ in veiculos_ordem]

boost_term = [df_p[df_p['cenario_id'] == f'{p}_termico']['turbo_boost_max'].max() for p, _ in veiculos_ordem]
boost_torq = [df_p[df_p['cenario_id'] == f'{p}_torque']['turbo_boost_max'].max() for p, _ in veiculos_ordem]

b1 = ax1.bar(x_pos - largura/2, oil_term, largura, color='#d62728', alpha=0.88, label='Degradação Térmica')
b2 = ax1.bar(x_pos + largura/2, oil_torq, largura, color='#1f77b4', alpha=0.88, label='Excesso de Torque')

for bar, p_n in zip(b1, pass_term):
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 5, f'{h:.1f}°C\n({p_n}p)', ha='center', va='bottom', fontsize=8)
for bar, p_n in zip(b2, pass_torq):
    h = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, h + 5, f'{h:.1f}°C\n({p_n}p)', ha='center', va='bottom', fontsize=8)

ax1.set_title('(a) Pico Global de Temperatura do Óleo', fontweight='bold')
ax1.set_ylabel('Temperatura Máxima do Óleo (°C)')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(nomes_curtos)
ax1.set_ylim(0, 335)
ax1.grid(axis='y', linestyle='--', alpha=0.35)
ax1.legend(loc='upper right', frameon=True)

b3 = ax2.bar(x_pos - largura/2, boost_term, largura, color='#d62728', alpha=0.88, label='Degradação Térmica')
b4 = ax2.bar(x_pos + largura/2, boost_torq, largura, color='#1f77b4', alpha=0.88, label='Excesso de Torque')

for bar in b3:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 0.4, f'{h:.2f}', ha='center', va='bottom', fontsize=8.5)
for bar in b4:
    h = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, h + 0.4, f'{h:.2f}', ha='center', va='bottom', fontsize=8.5)

ax2.set_title('(b) Pico de Pressão de Sobrealimentação (turboBoost)', fontweight='bold')
ax2.set_ylabel('Pressão de Admissão Máxima (PSI)')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(nomes_curtos)
ax2.set_ylim(0, 23.0)
ax2.grid(axis='y', linestyle='--', alpha=0.35)
ax2.legend(loc='upper right', frameon=True)

fig.suptitle('Contraste Físico entre os Protocolos de Falha Lenta (Térmica) e Rápida (Torque)',
             fontsize=12.5, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('fig_4_2_contraste_protocolos.png', dpi=300, bbox_inches='tight')
plt.close()

print("✅ Gráficos exportados com sucesso em 300 DPI!")
