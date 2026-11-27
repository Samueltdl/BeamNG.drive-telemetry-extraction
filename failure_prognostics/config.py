# ===========================================
# CONFIGURAÇÕES GLOBAIS 
# ===========================================

PREFIXO_CSV = "telemetria_puxada_"
TAMANHO_JANELA = 20
LIMIAR_WOT = 0.90
SEED_PADRAO = 42

# Os 10 sensores selecionados para análise multivariada de integridade do motor
COLUNAS_SENSORES = [
    "rpm",
    "engine_load",
    "exhaust_flow",
    "wheelspeed",
    "water_temperature",
    "oil_temperature",
    "exhaustTemperature",
    "engineBlockTemperature",
    "turboBoost",
    "turboRPM",
]

# Política padronizada de Self-Baseline por tipologia de falha
BASELINE_POR_PROTOCOLO = {
    "termico": [1, 2, 3],
    "torque": [1],
}

# Mapeamento das 8 baterias experimentais
CENARIOS = [
    {
        "id": "covet_termico",
        "veiculo": "Ibishu Covet",
        "arquitetura": "I4 Transv.",
        "tracao": "FWD",
        "protocolo": "Degradação Térmica",
        "tipo_falha": "termico",
        "pasta": "./data/dataset_covet_temperatura",
        "passadas_saudaveis": BASELINE_POR_PROTOCOLO["termico"],
    },
    {
        "id": "covet_torque",
        "veiculo": "Ibishu Covet",
        "arquitetura": "I4 Transv.",
        "tracao": "FWD",
        "protocolo": "Excesso de Torque",
        "tipo_falha": "torque",
        "pasta": "./data/dataset_covet_torque",
        "passadas_saudaveis": BASELINE_POR_PROTOCOLO["torque"],
    },
    {
        "id": "etki_termico",
        "veiculo": "ETK I-Series",
        "arquitetura": "I6 Long.",
        "tracao": "RWD",
        "protocolo": "Degradação Térmica",
        "tipo_falha": "termico",
        "pasta": "./data/dataset_etki_temperatura",
        "passadas_saudaveis": BASELINE_POR_PROTOCOLO["termico"],
    },
    {
        "id": "etki_torque",
        "veiculo": "ETK I-Series",
        "arquitetura": "I6 Long.",
        "tracao": "RWD",
        "protocolo": "Excesso de Torque",
        "tipo_falha": "torque",
        "pasta": "./data/dataset_etki_torque",
        "passadas_saudaveis": BASELINE_POR_PROTOCOLO["torque"],
    },
    {
        "id": "bolide_termico",
        "veiculo": "Civetta Bolide",
        "arquitetura": "V8 Central",
        "tracao": "RWD",
        "protocolo": "Degradação Térmica",
        "tipo_falha": "termico",
        "pasta": "./data/dataset_bolide_temperatura",
        "passadas_saudaveis": BASELINE_POR_PROTOCOLO["termico"],
    },
    {
        "id": "bolide_torque",
        "veiculo": "Civetta Bolide",
        "arquitetura": "V8 Central",
        "tracao": "RWD",
        "protocolo": "Excesso de Torque",
        "tipo_falha": "torque",
        "pasta": "./data/dataset_bolide_torque",
        "passadas_saudaveis": BASELINE_POR_PROTOCOLO["torque"],
    },
    {
        "id": "sunburst_termico",
        "veiculo": "Hirochi Sunburst",
        "arquitetura": "Boxer-4",
        "tracao": "AWD",
        "protocolo": "Degradação Térmica",
        "tipo_falha": "termico",
        "pasta": "./data/dataset_sunburst_temperatura",
        "passadas_saudaveis": BASELINE_POR_PROTOCOLO["termico"],
    },
    {
        "id": "sunburst_torque",
        "veiculo": "Hirochi Sunburst",
        "arquitetura": "Boxer-4",
        "tracao": "AWD",
        "protocolo": "Excesso de Torque",
        "tipo_falha": "torque",
        "pasta": "./data/dataset_sunburst_torque",
        "passadas_saudaveis": BASELINE_POR_PROTOCOLO["torque"],
    },
]
