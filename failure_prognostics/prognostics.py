import pandas as pd
import numpy as np

# =========================================================================================
# MÓDULO 3: DETECÇÃO NÃO-SUPERVISIONADA, CAUSA RAIZ E PROGNÓSTICO CAUSAL DE RUL (ETAPAS 3 E 4)
# =========================================================================================

SENSORES_TERMICOS = {
    "water_temperature",
    "oil_temperature",
    "engineBlockTemperature",
    "exhaustTemperature",
}

TEMPERATURA_SATURACAO_AGUA = 130.0


def calcular_erros_reconstrucao(modelo, X_completo, y_passadas, colunas_sensores):
    """
    Calcula o erro de reconstrução (MSE) global e decomposto por sensor para cada janela
    e agrega os resultados por passada.
    """
    if len(X_completo) == 0:
        raise ValueError("Tensor X_completo está vazio; não há janelas para avaliar.")

    reconstrucoes = modelo.predict(X_completo, verbose=0)
    erros_quad = np.square(X_completo - reconstrucoes)  # (N_janelas, W, F)

    mse_janelas = np.mean(erros_quad, axis=(1, 2))      # (N_janelas,)
    mse_sensores_janela = np.mean(erros_quad, axis=1)   # (N_janelas, F)

    # 1. Agregação do erro global por passada
    df_jan = pd.DataFrame({
        "numero_passada": y_passadas,
        "erro_mse": mse_janelas,
    })
    df_mse_passada = (
        df_jan.groupby("numero_passada", as_index=False)
        .agg(
            erro_mse=("erro_mse", "mean"),
            erro_mse_std=("erro_mse", "std"),
            erro_mse_max=("erro_mse", "max"),
            n_janelas=("erro_mse", "count"),
        )
        .sort_values("numero_passada")
        .reset_index(drop=True)
    )
    df_mse_passada["erro_mse_std"] = df_mse_passada["erro_mse_std"].fillna(0.0)

    # 2. Decomposição do MSE por sensor e participação térmica causal por passada
    cols_mse_sensores = [f"mse_{col}" for col in colunas_sensores]
    df_sens_jan = pd.DataFrame(mse_sensores_janela, columns=cols_mse_sensores)
    df_sens_jan.insert(0, "numero_passada", y_passadas)

    df_mse_sensores = (
        df_sens_jan.groupby("numero_passada", as_index=False)[cols_mse_sensores]
        .mean()
        .sort_values("numero_passada")
        .reset_index(drop=True)
    )

    matriz_sens = df_mse_sensores[cols_mse_sensores].values
    soma_sens = np.sum(matriz_sens, axis=1)
    idx_max = np.argmax(matriz_sens, axis=1)
    val_max = np.max(matriz_sens, axis=1)

    # Percentual causal do erro atribuído ao subsistema térmico em cada passada
    cols_termicas = [f"mse_{c}" for c in colunas_sensores if c in SENSORES_TERMICOS]
    soma_termica = df_mse_sensores[cols_termicas].sum(axis=1).values if cols_termicas else np.zeros(len(df_mse_sensores))

    df_mse_sensores["sensor_principal"] = [colunas_sensores[i] for i in idx_max]
    df_mse_sensores["pct_sensor_principal"] = np.where(soma_sens > 0, (val_max / soma_sens) * 100.0, 0.0)
    df_mse_sensores["pct_erro_termico"] = np.where(soma_sens > 0, (soma_termica / soma_sens) * 100.0, 0.0)

    return mse_janelas, df_mse_passada, df_mse_sensores


def calibrar_limiar_alerta(
    mse_janelas,
    y_passadas,
    passadas_saudaveis,
    metodo="media_3sigma",
    fator_sigma=3.0,
    percentil=99.0,
):
    """
    Calibra o Limiar_alerta de forma estritamente causal usando apenas as janelas
    pertencentes às passadas saudáveis (self-baseline) do próprio veículo.
    """
    mascara_base = np.isin(y_passadas, passadas_saudaveis)
    erros_base = mse_janelas[mascara_base]

    if len(erros_base) == 0:
        raise ValueError(
            f"Nenhuma janela encontrada para as passadas de baseline {passadas_saudaveis}."
        )

    mu_base = float(np.mean(erros_base))
    sigma_base = float(np.std(erros_base, ddof=1)) if len(erros_base) > 1 else 0.0
    p95_base = float(np.percentile(erros_base, 95))
    p99_base = float(np.percentile(erros_base, 99))
    max_base = float(np.max(erros_base))

    if metodo == "media_3sigma":
        limiar = mu_base + fator_sigma * sigma_base
    elif metodo == "percentil":
        limiar = float(np.percentile(erros_base, percentil))
    else:
        raise ValueError(f"Método de limiar desconhecido: '{metodo}'.")

    limiar = max(float(limiar), 1e-6)

    return {
        "metodo": metodo,
        "fator_sigma": fator_sigma,
        "percentil": percentil,
        "n_janelas_base": int(len(erros_base)),
        "mu_base": mu_base,
        "sigma_base": sigma_base,
        "mu_mais_2sigma": mu_base + 2.0 * sigma_base,
        "mu_mais_3sigma": mu_base + 3.0 * sigma_base,
        "p95_base": p95_base,
        "p99_base": p99_base,
        "max_base": max_base,
        "limiar_alerta": limiar,
    }


def consolidar_historico_mse(df_auditoria, df_mse_passada, df_mse_sensores, info_limiar):
    """
    Une os resultados do Autoencoder à auditoria física partindo de df_auditoria (left join),
    garantindo que nenhuma passada — especialmente a passada final de quebra — desapareça.
    """
    historico = pd.merge(df_auditoria, df_mse_passada, on="numero_passada", how="left")
    historico = pd.merge(
        historico,
        df_mse_sensores[["numero_passada", "sensor_principal", "pct_sensor_principal", "pct_erro_termico"]],
        on="numero_passada",
        how="left",
    )

    limiar = info_limiar["limiar_alerta"]
    mu_base = max(info_limiar["mu_base"], 1e-9)

    historico["limiar_alerta"] = limiar
    historico["razao_baseline"] = historico["erro_mse"] / mu_base
    historico["acima_limiar"] = historico["erro_mse"].fillna(-1.0) >= limiar

    return historico.sort_values("numero_passada").reset_index(drop=True)


def resumir_causa_raiz(df_mse_sensores, historico, colunas_sensores, apenas_anomalas=True):
    """
    Calcula o ranking percentual médio de contribuição de cada um dos 10 sensores para o MSE.
    """
    cols_mse = [f"mse_{col}" for col in colunas_sensores]
    df_join = pd.merge(
        df_mse_sensores,
        historico[["numero_passada", "acima_limiar"]],
        on="numero_passada",
        how="inner",
    )

    if apenas_anomalas and df_join["acima_limiar"].any():
        df_alvo = df_join[df_join["acima_limiar"]]
    else:
        df_alvo = df_join

    medias_por_sensor = df_alvo[cols_mse].mean()
    soma_total = float(medias_por_sensor.sum())

    linhas = []
    for col, col_mse in zip(colunas_sensores, cols_mse):
        val = float(medias_por_sensor[col_mse])
        pct = (val / soma_total * 100.0) if soma_total > 0 else 0.0
        linhas.append({
            "sensor": col,
            "mse_medio": val,
            "contribuicao_pct": round(pct, 2),
        })

    return pd.DataFrame(linhas).sort_values("contribuicao_pct", ascending=False).reset_index(drop=True)


def avaliar_prognostico_causal(
    historico_consolidado,
    janela_tendencia=3,
    limiar_colapso_externo=None,
    fator_colapso_mecanico=8.0,
    fator_colapso_termico=150.0,
    fator_risco_pos_130c=1.50,
    pct_termico_corte=60.0,
    fator_salto_abrupto=3.0,
    temp_agua_corte_termico=100.0,
):
    """
    Executa o monitoramento passada a passada de forma 100% CAUSAL (sem lookahead bias):
      - Na passada k, consulta exclusivamente dados de 1 até k;
      - No instante do primeiro rompimento do limiar (Ponto P), identifica o perfil da anomalia:
          * Salto abrupto (MSE >= 3.0 * limiar_alerta) com água nominal (< 100 °C) -> 'mecanico'
          * Aumento gradual com água >= 100 °C e dominância térmica >= 60% -> 'termico'
        Saturação física da água (>= 130 °C) sempre força o modo térmico.
      - Projeta RUL_Termico rumo a 130 °C e RUL_Colapso via regressão linear sobre o MSE;
      - Classifica cada passada em 6 estados ordenados do mais severo ao mais leve.
    """
    hist = historico_consolidado.copy().sort_values("numero_passada").reset_index(drop=True)
    limiar_alerta = float(hist["limiar_alerta"].iloc[0])

    agua_atingiu_130c = False
    mse_ref_130c = None
    perfil_travado = None

    perfis_causais = []
    limiares_colapso_usados = []
    taxas_degradacao = []
    ruls_termicos = []
    ruls_colapsos = []
    status_motor = []

    for idx in range(len(hist)):
        erro_atual = hist.loc[idx, "erro_mse"]
        agua_max = float(hist.loc[idx, "temp_agua_max"])
        quebrou = bool(hist.loc[idx, "motor_quebrou"])
        pct_termico = float(hist.loc[idx, "pct_erro_termico"]) if pd.notna(hist.loc[idx, "pct_erro_termico"]) else 0.0
        acima_limiar = bool(hist.loc[idx, "acima_limiar"])

        if agua_max >= TEMPERATURA_SATURACAO_AGUA:
            if not agua_atingiu_130c:
                agua_atingiu_130c = True
                if pd.notna(erro_atual):
                    mse_ref_130c = float(erro_atual)

        # Classificação causal travada no primeiro rompimento do Limiar_alerta (Ponto P)
        if acima_limiar and perfil_travado is None and pd.notna(erro_atual):
            razao_salto = float(erro_atual) / limiar_alerta
            if razao_salto >= fator_salto_abrupto and agua_max < temp_agua_corte_termico:
                perfil_travado = "mecanico"
            elif agua_max >= temp_agua_corte_termico and pct_termico >= pct_termico_corte:
                perfil_travado = "termico"
            elif pct_termico >= 70.0:
                perfil_travado = "termico"
            else:
                perfil_travado = "mecanico"

        if agua_atingiu_130c:
            modo_termico_ativo = True
        elif perfil_travado is not None:
            modo_termico_ativo = (perfil_travado == "termico")
        else:
            modo_termico_ativo = False

        perfil_atual = "termico" if modo_termico_ativo else "mecanico"
        perfis_causais.append(perfil_atual)

        if limiar_colapso_externo is not None:
            limiar_colapso_ativo = float(limiar_colapso_externo)
        elif modo_termico_ativo:
            limiar_colapso_ativo = limiar_alerta * fator_colapso_termico
        else:
            limiar_colapso_ativo = limiar_alerta * fator_colapso_mecanico
        limiares_colapso_usados.append(limiar_colapso_ativo)

        # 1. Colapso físico real (engineRunning == False)
        if quebrou:
            taxas_degradacao.append(np.nan)
            ruls_termicos.append(0.0 if modo_termico_ativo else np.nan)
            ruls_colapsos.append(0.0)
            status_motor.append("COLAPSO_CATASTROFICO")
            continue

        # 2. Calibração inicial da janela de tendência
        if idx + 1 < janela_tendencia or pd.isna(erro_atual):
            taxas_degradacao.append(np.nan)
            ruls_termicos.append(np.nan)
            ruls_colapsos.append(np.nan)
            status_motor.append("CALIBRANDO_TENDENCIA")
            continue

        fatia = hist.iloc[idx - janela_tendencia + 1 : idx + 1]
        fatia_valida = fatia.dropna(subset=["erro_mse"])

        if len(fatia_valida) >= 2:
            taxa_mse, _ = np.polyfit(
                fatia_valida["numero_passada"].values.astype(float),
                fatia_valida["erro_mse"].values.astype(float),
                1,
            )
            taxa_agua, _ = np.polyfit(
                fatia["numero_passada"].values.astype(float),
                fatia["temp_agua_max"].values.astype(float),
                1,
            )
        else:
            taxa_mse, taxa_agua = 0.0, 0.0

        taxas_degradacao.append(float(taxa_mse))

        # --- RUL TÉRMICA (ESTÁGIO 1: RUMO AOS 130 °C) ---
        if not modo_termico_ativo:
            r1 = np.nan
        elif agua_atingiu_130c:
            r1 = 0.0
        elif not acima_limiar or taxa_agua <= 0.05:
            r1 = np.inf
        else:
            r1 = round(max(0.0, (TEMPERATURA_SATURACAO_AGUA - agua_max) / taxa_agua), 1)
        ruls_termicos.append(r1)

        # --- RUL DE COLAPSO (ESTÁGIO 2: RUMO AO LIMIAR DE COLAPSO) ---
        if not acima_limiar:
            r2 = np.inf
        elif erro_atual >= limiar_colapso_ativo:
            r2 = 0.0
        elif taxa_mse <= 1e-4:
            r2 = np.inf
        else:
            r2 = round(max(0.0, (limiar_colapso_ativo - float(erro_atual)) / taxa_mse), 1)
        ruls_colapsos.append(r2)

        # --- ÁRVORE DE DECISÃO DOS 6 ESTADOS (DO MAIS SEVERO AO MAIS LEVE) ---
        em_risco_iminente = False
        if acima_limiar:
            if modo_termico_ativo:
                escalada_pos_130 = (
                    agua_atingiu_130c
                    and mse_ref_130c is not None
                    and float(erro_atual) >= mse_ref_130c * fator_risco_pos_130c
                )
                perto_colapso_termico = float(erro_atual) >= limiar_colapso_ativo * 0.70
                em_risco_iminente = escalada_pos_130 or perto_colapso_termico
            else:
                em_risco_iminente = float(erro_atual) >= limiar_colapso_ativo * 0.50

        if em_risco_iminente:
            status_motor.append("RISCO_QUEBRA_IMINENTE")
        elif agua_atingiu_130c:
            status_motor.append("DANO_PERMANENTE_130C")
        elif acima_limiar:
            status_motor.append("ANOMALIA_DETECTADA")
        else:
            status_motor.append("SAUDAVEL")

    hist["perfil_causal"] = perfis_causais
    hist["limiar_colapso_usado"] = limiares_colapso_usados
    hist["taxa_degradacao_mse"] = taxas_degradacao
    hist["status"] = status_motor
    hist["RUL_Termico"] = ruls_termicos
    hist["RUL_Colapso"] = ruls_colapsos

    return hist


# =========================================================================================
# TESTE DE VALIDAÇÃO DA ETAPA 4 (PROGNÓSTICO 100% CAUSAL + ATINGIBILIDADE DOS 6 ESTADOS)
# =========================================================================================
if __name__ == "__main__":
    from config import CENARIOS, COLUNAS_SENSORES, PREFIXO_CSV, TAMANHO_JANELA, LIMIAR_WOT, SEED_PADRAO
    from data_loader import ingerir_passadas_ordenadas, preparar_dados_autoencoder
    from autoencoder import treinar_autoencoder

    testes = [
        ("covet_torque", 2),   # janela_tendencia=2 para falha mecânica rápida
        ("covet_termico", 3),  # janela_tendencia=3 para falha térmica progressiva
    ]

    for cid, jan_tend in testes:
        cen = next(c for c in CENARIOS if c["id"] == cid)
        print("\n" + "=" * 96)
        print(f"🧪 VALIDANDO ETAPA 4 (CAUSAL): {cen['id']} | Baseline: {cen['passadas_saudaveis']} | janela_tendencia={jan_tend}")
        print("=" * 96)

        df_wot, df_aud = ingerir_passadas_ordenadas(cen["pasta"], prefixo=PREFIXO_CSV, limiar_wot=LIMIAR_WOT)
        df_base = df_wot[df_wot["numero_passada"].isin(cen["passadas_saudaveis"])]

        X_base, _, scaler = preparar_dados_autoencoder(df_base, COLUNAS_SENSORES, TAMANHO_JANELA, scaler=None)
        X_hist, y_hist, _ = preparar_dados_autoencoder(df_wot, COLUNAS_SENSORES, TAMANHO_JANELA, scaler=scaler)

        modelo, _, _ = treinar_autoencoder(
            X_base, TAMANHO_JANELA, len(COLUNAS_SENSORES),
            ativacao_saida="sigmoid", seed=SEED_PADRAO, epochs=150
        )

        mse_jan, df_mse_p, df_mse_s = calcular_erros_reconstrucao(modelo, X_hist, y_hist, COLUNAS_SENSORES)
        info_lim = calibrar_limiar_alerta(mse_jan, y_hist, cen["passadas_saudaveis"])
        hist_base = consolidar_historico_mse(df_aud, df_mse_p, df_mse_s, info_lim)
        relatorio = avaliar_prognostico_causal(hist_base, janela_tendencia=jan_tend)

        contagem_estados = relatorio["status"].value_counts().to_dict()
        print(f"Limiar_alerta: {info_lim['limiar_alerta']:.6f}")
        print(f"Estados atingidos nesta bateria: {contagem_estados}")

        cols_show = [
            "numero_passada", "erro_mse", "pct_erro_termico", "perfil_causal",
            "temp_agua_max", "temp_oleo_max", "status", "RUL_Termico", "RUL_Colapso"
        ]
        if len(relatorio) <= 15:
            print("\n--- Relatório Completo ---")
            print(relatorio[cols_show].to_string(index=False))
        else:
            print("\n--- Primeiras 8 Passadas ---")
            print(relatorio[cols_show].head(8).to_string(index=False))
            print("\n--- Transição 130°C -> Risco Iminente -> Colapso (Passadas 25 a 40) ---")
            print(relatorio.iloc[24:][cols_show].to_string(index=False))
