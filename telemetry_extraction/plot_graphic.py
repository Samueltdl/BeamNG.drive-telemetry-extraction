from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# 1. Carregar os dados
caminho_csv = (
    Path(__file__).resolve().parents[1]
    / 'data'
    / 'dataset_covet_quebra_por_temperatura'
    / 'telemetria_puxada_41.csv'
)
df = pd.read_csv(caminho_csv)

# 2. Configuração geral do visual do gráfico
plt.style.use('seaborn-v0_8-darkgrid')
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
fig.suptitle('Telemetria do Motor - 41ª Passada', fontsize=16, fontweight='bold')

# --- GRÁFICO 1: RPM e Velocidade ---
ax1.plot(df['tempo'], df['rpm'], color='red', label='RPM', linewidth=2)
ax1.set_ylabel('Rotação (RPM)', color='red', fontweight='bold')
ax1.tick_params(axis='y', labelcolor='red')

# Criar um eixo Y secundário do lado direito para a velocidade não achatar o RPM
ax1_vel = ax1.twinx()
ax1_vel.plot(df['tempo'], df['wheelspeed'], color='blue', label='Velocidade', linewidth=2)
ax1_vel.set_ylabel('Velocidade', color='blue', fontweight='bold')
ax1.set_title('Dinâmica do Veículo')

# --- GRÁFICO 2: Temperaturas (Água, Óleo, Bloco e Escape) ---
# 1. Eixo principal (Esquerdo) para as temperaturas normais do motor
ax2.plot(df['tempo'], df['water_temperature'], label='Água', color='cyan', linewidth=2)
ax2.plot(df['tempo'], df['oil_temperature'], label='Óleo', color='orange', linewidth=2)
ax2.plot(df['tempo'], df['engineBlockTemperature'], label='Bloco do Motor', color='brown', linewidth=2)
ax2.set_ylabel('Temp. Interna (ºC)', fontweight='bold')
ax2.set_title('Termodinâmica')
ax2.legend(loc='upper left')

# 2. Eixo secundário (Direito) isolado para o Escapamento
ax2_esc = ax2.twinx()
ax2_esc.plot(df['tempo'], df['exhaustTemperature'], label='Escapamento', color='purple', linewidth=2, linestyle='--')
ax2_esc.set_ylabel('Temp. Escape (ºC)', color='purple', fontweight='bold')
ax2_esc.legend(loc='upper right')

# --- GRÁFICO 3: Acelerador, Carga e Pressão de Turbo ---
ax3.plot(df['tempo'], df['throttle'], label='Acelerador', color='green', linewidth=2)
ax3.plot(df['tempo'], df['engine_load'], label='Carga do Motor', color='gray', linewidth=2)
ax3.set_ylabel('Inputs (0 a 1)', fontweight='bold')
ax3.legend(loc='upper left')

# Eixo Y secundário para o Turbo (pois a escala do Turbo em PSI é maior que 1)
ax3_turbo = ax3.twinx()
ax3_turbo.plot(df['tempo'], df['turboBoost'], label='Turbo (PSI)', color='magenta', linewidth=2)
ax3_turbo.set_ylabel('Pressão Turbo (PSI)', color='magenta', fontweight='bold')
ax3.set_title('Admissão e Carga')

# 3. Ajustes finais do Eixo X e renderização
ax3.set_xlabel('Tempo (segundos)', fontsize=12, fontweight='bold')
plt.tight_layout() # Evita que os gráficos fiquem sobrepostos
plt.show()
