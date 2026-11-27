import os
import re
import glob
import pandas as pd
import numpy as np

# ==============================================================================
# 1. MAPEAMENTO DAS 8 PASTAS DE TESTE
# ==============================================================================
CENARIOS = [
    {
        "id": "covet_termico",
        "veiculo": "Ibishu Covet",
        "arquitetura": "4 cil. Linha Transv.",
        "tracao": "FWD",
        "protocolo": "Degradação Térmica",
        "pasta": "./data/dataset_covet_temperatura",
    },
    {
        "id": "covet_torque",
        "veiculo": "Ibishu Covet",
        "arquitetura": "4 cil. Linha Transv.",
        "tracao": "FWD",
        "protocolo": "Excesso de Torque",
        "pasta": "./data/dataset_covet_torque",
    },
    {
        "id": "etki_termico",
        "veiculo": "ETK I-Series",
        "arquitetura": "6 cil. Linha Long.",
        "tracao": "RWD",
        "protocolo": "Degradação Térmica",
        "pasta": "./data/dataset_etki_temperatura",
    },
    {
        "id": "etki_torque",
        "veiculo": "ETK I-Series",
        "arquitetura": "6 cil. Linha Long.",
        "tracao": "RWD",
        "protocolo": "Excesso de Torque",
        "pasta": "./data/dataset_etki_torque",
    },
    {
        "id": "bolide_termico",
        "veiculo": "Civetta Bolide",
        "arquitetura": "V8 Central",
        "tracao": "RWD",
        "protocolo": "Degradação Térmica",
        "pasta": "./data/dataset_bolide_temperatura",
    },
    {
        "id": "bolide_torque",
        "veiculo": "Civetta Bolide",
        "arquitetura": "V8 Central",
        "tracao": "RWD",
        "protocolo": "Excesso de Torque",
        "pasta": "./data/dataset_bolide_torque",
    },
    {
        "id": "sunburst_termico",
        "veiculo": "Hirochi Sunburst",
        "arquitetura": "Boxer 4 cil.",
        "tracao": "AWD",
        "protocolo": "Degradação Térmica",
        "pasta": "./data/dataset_sunburst_temperatura",
    },
    {
        "id": "sunburst_torque",
        "veiculo": "Hirochi Sunburst",
        "arquitetura": "Boxer 4 cil.",
        "tracao": "AWD",
        "protocolo": "Excesso de Torque",
        "pasta": "./data/dataset_sunburst_torque",
    },
]

PREFIXO_CSV = "telemetria_puxada_"
TAMANHO_JANELA = 20
LIMIAR_WOT = 0.90

SENSORES_VERIFICACAO = [
    "rpm",
    "engine_load",
    "turboBoost",
    "water_temperature",
    "oil_temperature",
    "exhaustTemperature",
    "engineBlockTemperature",
    "exhaust_flow",
    "wheelspeed",
    "turboRPM",
]


def extrair_numero_passada(caminho_arquivo):
    nome = os.path.basename(caminho_arquivo)
    match = re.search(r"(\d+)\.csv$", nome)
    return int(match.group(1)) if match else 0


def serie_para_bool(serie):
    """Converte colunas mistas (True/False, 1/0, strings) de forma segura."""
    if serie.dtype == bool:
        return serie
    return serie.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def analisar_cenario(info):
    pasta = info["pasta"]
    if not os.path.isdir(pasta):
        print(f"⚠️ Pasta não encontrada: {pasta} (pulando {info['id']})")
        return None, []

    arquivos = glob.glob(os.path.join(pasta, f"{PREFIXO_CSV}*.csv"))
    arquivos.sort(key=extrair_numero_passada)

    if not arquivos:
        print(f"⚠️ Nenhum CSV '{PREFIXO_CSV}*.csv' encontrado em: {pasta}")
        return None, []

    total_bruto = 0
    total_wot = 0
    total_wot_motor_vivo = 0
    total_janelas = 0

    passadas_quebra = []
    passadas_check_engine = []
    combustivel_inicial_lista = []
    resumo_passadas = []
    dfs_brutos = []

    for arq in arquivos:
        num_passada = extrair_numero_passada(arq)
        df = pd.read_csv(arq)
        dfs_brutos.append(df)

        n_bruto = len(df)
        total_bruto += n_bruto

        # Verificação de combustível inicial (validação do reabastecimento Lua de 15 L)
        fuel_ini = np.nan
        if "fuel_volume" in df.columns and df["fuel_volume"].notna().any():
            fuel_ini = float(df["fuel_volume"].dropna().iloc[0])
            combustivel_inicial_lista.append(fuel_ini)

        # Ground truth de quebra (engineRunning == False / 0) e alerta ECU (check_engine == True / 1)
        quebrou = False
        if "engineRunning" in df.columns:
            motor_ligado = serie_para_bool(df["engineRunning"])
            quebrou = bool((~motor_ligado).any())
            if quebrou:
                passadas_quebra.append(num_passada)
        else:
            motor_ligado = pd.Series([True] * len(df), index=df.index)

        check_eng = False
        if "check_engine" in df.columns:
            check_eng = bool(serie_para_bool(df["check_engine"]).any())
            if check_eng:
                passadas_check_engine.append(num_passada)

        # Filtro WOT (throttle >= 0.90)
        if "throttle" in df.columns:
            df_wot = df[df["throttle"] >= LIMIAR_WOT].copy()
        else:
            df_wot = df.copy()

        n_wot = len(df_wot)
        total_wot += n_wot

        # Filtro de motor ativo dentro do WOT para contagem exata de janelas do Autoencoder
        df_wot_vivo = df_wot[motor_ligado.loc[df_wot.index]].copy()
        n_wot_vivo = len(df_wot_vivo)
        total_wot_motor_vivo += n_wot_vivo

        n_janelas = max(0, n_wot_vivo - TAMANHO_JANELA + 1)
        total_janelas += n_janelas

        # Estatísticas por passada, úteis para gerar gráficos da Curva P-F bruta
        resumo_passadas.append({
            "cenario_id": info["id"],
            "veiculo": info["veiculo"],
            "protocolo": info["protocolo"],
            "numero_passada": num_passada,
            "amostras_brutas": n_bruto,
            "amostras_wot": n_wot,
            "janelas_validas": n_janelas,
            "tempo_max_s": df["tempo"].max() if "tempo" in df.columns else np.nan,
            "water_temp_max": df["water_temperature"].max() if "water_temperature" in df.columns else np.nan,
            "oil_temp_max": df["oil_temperature"].max() if "oil_temperature" in df.columns else np.nan,
            "block_temp_max": df["engineBlockTemperature"].max() if "engineBlockTemperature" in df.columns else np.nan,
            "exhaust_temp_max": df["exhaustTemperature"].max() if "exhaustTemperature" in df.columns else np.nan,
            "turbo_boost_max": df_wot["turboBoost"].max() if ("turboBoost" in df_wot.columns and len(df_wot) > 0) else np.nan,
            "engine_load_mean_wot": df_wot["engine_load"].mean() if ("engine_load" in df_wot.columns and len(df_wot) > 0) else np.nan,
            "rpm_max": df["rpm"].max() if "rpm" in df.columns else np.nan,
            "fuel_volume_inicial": fuel_ini,
            "check_engine": check_eng,
            "motor_quebrou": quebrou,
        })

    df_all = pd.concat(dfs_brutos, ignore_index=True)

    # Auditoria de integridade dos sensores (detecta colunas ausentes, nulas ou constantes)
    problemas_sensores = []
    for col in SENSORES_VERIFICACAO:
        if col not in df_all.columns:
            problemas_sensores.append(f"{col}(ausente)")
        elif df_all[col].isna().all():
            problemas_sensores.append(f"{col}(tudo NaN)")
        elif df_all[col].dropna().nunique() <= 1:
            val = df_all[col].dropna().iloc[0]
            problemas_sensores.append(f"{col}(const={val})")

    resumo_cenario = {
        "cenario_id": info["id"],
        "veiculo": info["veiculo"],
        "arquitetura": info["arquitetura"],
        "tracao": info["tracao"],
        "protocolo": info["protocolo"],
        "total_passadas": len(arquivos),
        "k_quebra": min(passadas_quebra) if passadas_quebra else None,
        "k_ecu_check_engine": min(passadas_check_engine) if passadas_check_engine else None,
        "amostras_brutas_20hz": total_bruto,
        "amostras_wot": total_wot,
        "pct_wot": round((total_wot / total_bruto) * 100, 1) if total_bruto > 0 else 0.0,
        "janelas_validas_w20": total_janelas,
        "water_p1_max": round(resumo_passadas[0]["water_temp_max"], 1),
        "water_final_max": round(resumo_passadas[-1]["water_temp_max"], 1),
        "oil_p1_max": round(resumo_passadas[0]["oil_temp_max"], 1),
        "oil_final_max": round(resumo_passadas[-1]["oil_temp_max"], 1),
        "turbo_boost_max_global": round(df_all["turboBoost"].max(), 2) if "turboBoost" in df_all.columns and df_all["turboBoost"].notna().any() else np.nan,
        "fuel_ini_min": round(min(combustivel_inicial_lista), 2) if combustivel_inicial_lista else np.nan,
        "fuel_ini_max": round(max(combustivel_inicial_lista), 2) if combustivel_inicial_lista else np.nan,
        "alertas_sensores": ", ".join(problemas_sensores) if problemas_sensores else "OK",
    }

    return resumo_cenario, resumo_passadas


def main():
    resumos_cenarios = []
    todos_resumos_passadas = []

    print("🔍 Iniciando varredura exploratória das 8 baterias de teste...\n")
    for info in CENARIOS:
        resumo, passadas = analisar_cenario(info)
        if resumo is not None:
            resumos_cenarios.append(resumo)
            todos_resumos_passadas.extend(passadas)

    if not resumos_cenarios:
        print("❌ Nenhum cenário válido foi processado. Verifique os caminhos no dicionário CENARIOS.")
        return

    df_resumo = pd.DataFrame(resumos_cenarios)
    df_passadas = pd.DataFrame(todos_resumos_passadas)

    # Salva os dois arquivos consolidados para uso nos gráficos
    df_resumo.to_csv("resumo_geral_secao_4_1.csv", index=False)
    df_passadas.to_csv("resumo_por_passada_secao_4_1.csv", index=False)

    print("=== 1. TABELA DE VOLUMETRIA (BASE DA SEÇÃO 4.1) ===")
    cols_vol = [
        "veiculo", "arquitetura", "tracao", "protocolo",
        "total_passadas", "k_quebra", "amostras_brutas_20hz",
        "amostras_wot", "pct_wot", "janelas_validas_w20"
    ]
    print(df_resumo[cols_vol].to_string(index=False))

    print("\n=== TOTAIS CONSOLIDADOS DO EXPERIMENTO ===")
    print(f"Total de passadas gravadas: {df_resumo['total_passadas'].sum()}")
    print(f"Total de amostras brutas (20 Hz): {df_resumo['amostras_brutas_20hz'].sum()}")
    print(f"Total de amostras WOT (throttle >= 0.90): {df_resumo['amostras_wot'].sum()}")
    print(f"Total de janelas deslizantes válidas (W=20): {df_resumo['janelas_validas_w20'].sum()}")

    print("\n=== 2. AUDITORIA FÍSICA E INTEGRIDADE DOS SENSORES ===")
    cols_fis = [
        "cenario_id", "water_p1_max", "water_final_max",
        "oil_p1_max", "oil_final_max", "turbo_boost_max_global",
        "fuel_ini_min", "fuel_ini_max", "k_ecu_check_engine", "alertas_sensores"
    ]
    print(df_resumo[cols_fis].to_string(index=False))

    print("\n✅ Arquivos salvos:")
    print("   - resumo_geral_secao_4_1.csv")
    print("   - resumo_por_passada_secao_4_1.csv")


if __name__ == "__main__":
    main()