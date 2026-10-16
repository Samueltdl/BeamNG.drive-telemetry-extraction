# Escolha o diretório alvo para o teste
CAMINHO_DATASET = './data/dataset_covet_quebra_por_torque'

# As variáveis eleitas para a análise multivariada de integridade do motor
COLUNAS_SENSORES = [
    'rpm', 'engine_load', 'exhaust_flow', 'wheelspeed',
    'water_temperature', 'oil_temperature', 'exhaustTemperature', 
    'engineBlockTemperature', 'turboBoost', 'turboRPM'
]

TAMANHO_JANELA = 20

# Em quebras mecânicas rápidas (ex: 4 passadas), apenas a 1ª é o baseline de saúde.
# Em quebras térmicas longas, pode-se usar [1, 2, 3].
PASSADAS_SAUDAVEIS = [1]
