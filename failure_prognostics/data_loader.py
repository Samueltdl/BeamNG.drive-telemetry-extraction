import glob
import os
import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# =========================================================================================
# MÓDULO 1: INGESTÃO, AUDITORIA FÍSICA E PRÉ-PROCESSAMENTO (ETL)
# =========================================================================================


def _extrair_numero_passada(caminho_arquivo):
    """Extrai o número inteiro da passada a partir do nome do arquivo CSV."""
    nome = os.path.basename(caminho_arquivo)
    match = re.search(r"(\d+)\.csv$", nome)
    if not match:
        raise ValueError(f"Não foi possível extrair o número da passada de: '{nome}'")
    return int(match.group(1))


def serie_para_bool(serie):
    """Converte colunas booleanas/numéricas/string (True/False, 1/0) com segurança."""
    if serie.dtype == bool:
        return serie
    return serie.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def ingerir_passadas_ordenadas(caminho_pasta, prefixo="telemetria_puxada_", limiar_wot=0.90):
    """
    Lê os arquivos CSV do diretório em ordem cronológica estrita e retorna:
      1. df_wot: registros filtrados sob plena carga (throttle >= limiar_wot) para o Autoencoder.
      2. df_auditoria: resumo físico completo de 100% das passadas gravadas (ground truth),
         extraído antes do filtro WOT para não perder eventos de quebra ou alertas da ECU.
    """
    if not os.path.isdir(caminho_pasta):
        raise FileNotFoundError(f"Diretório não encontrado: '{caminho_pasta}'")

    arquivos = glob.glob(os.path.join(caminho_pasta, f"{prefixo}*.csv"))
    arquivos.sort(key=_extrair_numero_passada)

    if not arquivos:
        raise ValueError(f"Nenhum arquivo '{prefixo}*.csv' encontrado em '{caminho_pasta}'.")

    lista_wot = []
    registros_auditoria = []

    for arquivo in arquivos:
        num_passada = _extrair_numero_passada(arquivo)
        df_bruto = pd.read_csv(arquivo)
        df_bruto["numero_passada"] = num_passada

        # Sinais lógicos de gabarito físico (avaliados no CSV bruto completo)
        if "engineRunning" in df_bruto.columns:
            motor_ativo = serie_para_bool(df_bruto["engineRunning"])
            motor_quebrou = bool((~motor_ativo).any())
        else:
            motor_quebrou = False

        if "check_engine" in df_bruto.columns:
            alerta_ecu = bool(serie_para_bool(df_bruto["check_engine"]).any())
        else:
            alerta_ecu = False

        # Filtro de Carga Ativa (Wide Open Throttle - WOT)
        if "throttle" in df_bruto.columns:
            df_passada_wot = df_bruto[df_bruto["throttle"] >= limiar_wot].copy()
        else:
            df_passada_wot = df_bruto.copy()

        # Auditoria consolidada da passada (garante que nenhuma passada desapareça)
        registros_auditoria.append({
            "numero_passada": num_passada,
            "amostras_brutas": len(df_bruto),
            "amostras_wot": len(df_passada_wot),
            "tempo_pista": float(df_bruto["tempo"].max()) if "tempo" in df_bruto.columns else np.nan,
            "temp_agua_max": float(df_bruto["water_temperature"].max()) if "water_temperature" in df_bruto.columns else np.nan,
            "temp_oleo_max": float(df_bruto["oil_temperature"].max()) if "oil_temperature" in df_bruto.columns else np.nan,
            "temp_bloco_max": float(df_bruto["engineBlockTemperature"].max()) if "engineBlockTemperature" in df_bruto.columns else np.nan,
            "temp_escape_max": float(df_bruto["exhaustTemperature"].max()) if "exhaustTemperature" in df_bruto.columns else np.nan,
            "turbo_boost_max": float(df_passada_wot["turboBoost"].max()) if ("turboBoost" in df_passada_wot.columns and not df_passada_wot.empty) else np.nan,
            "check_engine": alerta_ecu,
            "motor_quebrou": motor_quebrou,
        })

        if not df_passada_wot.empty:
            lista_wot.append(df_passada_wot)

    df_auditoria = pd.DataFrame(registros_auditoria).sort_values("numero_passada").reset_index(drop=True)
    df_wot = pd.concat(lista_wot, ignore_index=True) if lista_wot else pd.DataFrame()

    return df_wot, df_auditoria


def preparar_dados_autoencoder(df_wot, colunas_alvo, tamanho_janela=20, scaler=None):
    """
    Filtra apenas instantes com motor ativo, aplica normalização Min-Max sem vazamento
    de dados (ajustada apenas no baseline) e segmenta em janelas deslizantes isoladas
    por passada, retornando (X_pronto, y_passadas, scaler).
    """
    colunas_faltantes = [c for c in colunas_alvo if c not in df_wot.columns]
    if colunas_faltantes:
        raise KeyError(f"Colunas ausentes no dataset: {colunas_faltantes}")

    # Filtro de Integridade: a rede neural analisa apenas amostras com motor ativo
    if "engineRunning" in df_wot.columns:
        mascara_vivo = serie_para_bool(df_wot["engineRunning"])
        df_proc = df_wot[mascara_vivo].copy()
    else:
        df_proc = df_wot.copy()

    # Garante valores numéricos limpos sem travar o TensorFlow
    df_proc[colunas_alvo] = df_proc[colunas_alvo].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # 1. Normalização Min-Max (fit apenas no baseline; transform no histórico completo)
    if scaler is None:
        scaler = MinMaxScaler()
        df_proc[colunas_alvo] = scaler.fit_transform(df_proc[colunas_alvo])
    else:
        df_proc[colunas_alvo] = scaler.transform(df_proc[colunas_alvo])

    # 2. Janelamento Temporal (Sliding Windows) isolado por passada
    sequencias = []
    passadas_janela = []

    for numero_passada, df_passada in df_proc.groupby("numero_passada", sort=True):
        dados_matriz = df_passada[colunas_alvo].values
        if len(dados_matriz) >= tamanho_janela:
            for i in range(len(dados_matriz) - tamanho_janela + 1):
                sequencias.append(dados_matriz[i : i + tamanho_janela])
                passadas_janela.append(int(numero_passada))

    if sequencias:
        X_pronto = np.asarray(sequencias, dtype=np.float32)
        y_passadas = np.asarray(passadas_janela, dtype=np.int32)
    else:
        X_pronto = np.empty((0, tamanho_janela, len(colunas_alvo)), dtype=np.float32)
        y_passadas = np.empty((0,), dtype=np.int32)

    return X_pronto, y_passadas, scaler


# =========================================================================================
# TESTE DE VALIDAÇÃO DA ETAPA 1 (RODE ESTE ARQUIVO DIRETAMENTE PARA VALIDAR OS 8 CENÁRIOS)
# =========================================================================================
if __name__ == "__main__":
    from config import CENARIOS, COLUNAS_SENSORES, PREFIXO_CSV, TAMANHO_JANELA, LIMIAR_WOT

    print("🔍 Validando Etapa 1 (Ingestão, Baseline e Integridade) nos 8 cenários...\n")
    linhas_check = []

    for cen in CENARIOS:
        try:
            df_wot, df_aud = ingerir_passadas_ordenadas(
                cen["pasta"], prefixo=PREFIXO_CSV, limiar_wot=LIMIAR_WOT
            )
            df_base = df_wot[df_wot["numero_passada"].isin(cen["passadas_saudaveis"])]
            X_base, y_base, scaler = preparar_dados_autoencoder(
                df_base, COLUNAS_SENSORES, tamanho_janela=TAMANHO_JANELA, scaler=None
            )
            X_hist, y_hist, _ = preparar_dados_autoencoder(
                df_wot, COLUNAS_SENSORES, tamanho_janela=TAMANHO_JANELA, scaler=scaler
            )

            k_quebra = df_aud.loc[df_aud["motor_quebrou"], "numero_passada"].min()
            k_ecu = df_aud.loc[df_aud["check_engine"], "numero_passada"].min()
            k_130c = df_aud.loc[df_aud["temp_agua_max"] >= 130.0, "numero_passada"].min()
            passadas_com_janela = len(np.unique(y_hist))

            linhas_check.append({
                "cenario_id": cen["id"],
                "baseline": str(cen["passadas_saudaveis"]),
                "passadas_aud": len(df_aud),
                "passadas_jan": passadas_com_janela,
                "X_treino": str(X_base.shape),
                "X_hist": str(X_hist.shape),
                "k_130c": "-" if pd.isna(k_130c) else int(k_130c),
                "k_ecu": "-" if pd.isna(k_ecu) else int(k_ecu),
                "k_quebra": "-" if pd.isna(k_quebra) else int(k_quebra),
                "status": "OK",
            })
        except Exception as e:
            linhas_check.append({
                "cenario_id": cen["id"],
                "baseline": str(cen["passadas_saudaveis"]),
                "passadas_aud": 0,
                "passadas_jan": 0,
                "X_treino": "-",
                "X_hist": "-",
                "k_130c": "-",
                "k_ecu": "-",
                "k_quebra": "-",
                "status": f"ERRO: {e}",
            })

    print(pd.DataFrame(linhas_check).to_string(index=False))
