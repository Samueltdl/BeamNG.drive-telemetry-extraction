import numpy as np
import pandas as pd

# =========================================================================================
# MÓDULO 4: VALIDAÇÃO QUANTITATIVA, MATRIZ DE CONFUSÃO E HORIZONTE GO/NO-GO (ETAPA 5)
# =========================================================================================

ESTADOS_ANOMALOS = {
    "ANOMALIA_DETECTADA",
    "DANO_PERMANENTE_130C",
    "RISCO_QUEBRA_IMINENTE",
    "COLAPSO_CATASTROFICO",
}


def construir_ground_truth_passadas(
    relatorio,
    passadas_saudaveis,
    tipo_falha,
    delta_agua_c=3.0,
    delta_oleo_c=5.0,
):
    """
    Define o gabarito físico (y_real: 0=saudável, 1=degradação ativa) de forma objetiva
    e reproduzível para cada passada da bateria:
      - Degradação Térmica: passadas de baseline = 0; após o baseline, y_real = 1 assim que
        a temperatura da água excede o teto do baseline em >= delta_agua_c OU o óleo excede
        em >= delta_oleo_c (ou em caso de quebra física).
      - Excesso de Torque: passada de baseline = 0; passadas subsequentes sob sobrecarga
        estrutural cumulativa rumo à ruptura = 1.
    """
    df = relatorio.copy().sort_values("numero_passada").reset_index(drop=True)
    max_base = max(passadas_saudaveis)

    if tipo_falha == "termico":
        df_base = df[df["numero_passada"].isin(passadas_saudaveis)]
        teto_agua = float(df_base["temp_agua_max"].max())
        teto_oleo = float(df_base["temp_oleo_max"].max())

        cond_pos_base = df["numero_passada"] > max_base
        cond_deriva_fisica = (
            (df["temp_agua_max"] >= teto_agua + delta_agua_c)
            | (df["temp_oleo_max"] >= teto_oleo + delta_oleo_c)
            | (df["motor_quebrou"].astype(bool))
        )
        y_real = (cond_pos_base & cond_deriva_fisica).astype(bool)
    elif tipo_falha == "torque":
        y_real = (df["numero_passada"] > max_base).astype(bool)
    else:
        raise ValueError(f"tipo_falha desconhecido: '{tipo_falha}'. Use 'termico' ou 'torque'.")

    return y_real


def calcular_metricas_binarias(y_true, y_pred):
    """
    Calcula matriz de confusão (TP, TN, FP, FN), Precisão, Revocação (Recall) e F1-Score,
    com proteção contra divisão por zero (ex.: ECU que nunca aciona check_engine).
    """
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)

    tp = int(np.sum(yt & yp))
    tn = int(np.sum((~yt) & (~yp)))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))

    precisao = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precisao * recall / (precisao + recall)) if (precisao + recall) > 0 else 0.0

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "precisao": round(precisao, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def avaliar_cenario_completo(
    relatorio,
    info_cenario,
    info_limiar,
    mse_janelas=None,
    y_passadas=None,
):
    """
    Consolida todas as métricas quantitativas (Seção 4.4) e de horizonte Go/No-Go / RUL
    (Seção 4.3) para uma bateria experimental, confrontando o Autoencoder com a ECU nativa.

    Retorna:
      - relatorio_enriquecido: DataFrame por passada acrescido de y_real, y_pred_ia,
                               classificacao_ia (TP/TN/FP/FN) e rul_real_colapso
      - resumo_metricas: dicionário pronto para compor a tabela consolidada dos 8 cenários
    """
    df = relatorio.copy().sort_values("numero_passada").reset_index(drop=True)
    passadas_base = info_cenario["passadas_saudaveis"]
    tipo_falha = info_cenario["tipo_falha"]

    # 1. Gabarito físico (y_real) e predições binárias (Autoencoder vs. ECU nativa)
    y_real = construir_ground_truth_passadas(df, passadas_base, tipo_falha)
    y_pred_ia = df["acima_limiar"].astype(bool) | df["status"].isin(ESTADOS_ANOMALOS)
    y_pred_ecu = df["check_engine"].astype(bool)

    # Classificação individual por passada para auditoria de erros (Seção 4.4)
    classificacao = []
    for yt, yp in zip(y_real, y_pred_ia):
        if yt and yp:
            classificacao.append("TP")
        elif (not yt) and (not yp):
            classificacao.append("TN")
        elif (not yt) and yp:
            classificacao.append("FP")
        else:
            classificacao.append("FN")

    df["y_real"] = y_real
    df["y_pred_ia"] = y_pred_ia
    df["classificacao_ia"] = classificacao

    met_ia = calcular_metricas_binarias(y_real, y_pred_ia)
    met_ecu = calcular_metricas_binarias(y_real, y_pred_ecu)

    # 2. Taxa de falsos alarmes no nível de janelas (W=20) dentro do próprio baseline
    fpr_janelas_base_pct = np.nan
    if mse_janelas is not None and y_passadas is not None:
        mascara_base = np.isin(y_passadas, passadas_base)
        erros_base = mse_janelas[mascara_base]
        if len(erros_base) > 0:
            limiar = float(info_limiar["limiar_alerta"])
            fpr_janelas_base_pct = round(float(np.mean(erros_base >= limiar) * 100.0), 2)

    # 3. Marcos temporais e Horizonte de Prognóstico (Go/No-Go nos Boxes)
    k_quebra_series = df.loc[df["motor_quebrou"].astype(bool), "numero_passada"]
    k_quebra = int(k_quebra_series.min()) if not k_quebra_series.empty else int(df["numero_passada"].max())

    df["rul_real_colapso"] = np.maximum(0, k_quebra - df["numero_passada"])

    # Primeiro alerta da IA após o baseline (ou em qualquer passada caso ocorra FP no baseline)
    fora_base = df[~df["numero_passada"].isin(passadas_base)]
    k_alerta_series = fora_base.loc[fora_base["y_pred_ia"], "numero_passada"]
    k_alerta = int(k_alerta_series.min()) if not k_alerta_series.empty else None

    k_ecu_series = df.loc[y_pred_ecu, "numero_passada"]
    k_ecu = int(k_ecu_series.min()) if not k_ecu_series.empty else None

    delta_k_ia = (k_quebra - k_alerta) if k_alerta is not None else None
    delta_k_ecu = (k_quebra - k_ecu) if k_ecu is not None else None
    antecipacao_pct = round((delta_k_ia / k_quebra) * 100.0, 1) if (delta_k_ia is not None and k_quebra > 0) else 0.0
    validado_go_nogo = bool(delta_k_ia is not None and delta_k_ia >= 1)

    # 4. Erro Médio Absoluto (MAE) estritamente PRÉ-EVENTO (exclui a própria passada de 130°C / quebra)
    # 4a. MAE da RUL_Termico nas últimas 5 passadas ANTES de atingir 130 °C
    mae_rul_termico = np.nan
    pass_130 = df.loc[df["temp_agua_max"] >= 130.0, "numero_passada"]
    if not pass_130.empty:
        k_130 = int(pass_130.min())
        zona_t = df[(df["numero_passada"] >= max(1, k_130 - 5)) & (df["numero_passada"] < k_130)].copy()
        zona_t = zona_t[np.isfinite(zona_t["RUL_Termico"])]
        if not zona_t.empty:
            rul_real_t = np.maximum(0, k_130 - zona_t["numero_passada"].values)
            mae_rul_termico = round(float(np.mean(np.abs(zona_t["RUL_Termico"].values - rul_real_t))), 2)

    # 4b. MAE da RUL_Colapso estritamente PRÉ-COLAPSO (exclui motor_quebrou == True)
    df_pre = df[~df["motor_quebrou"].astype(bool)].copy()
    zona_c = df_pre[df_pre["status"] == "RISCO_QUEBRA_IMINENTE"].copy()
    zona_c = zona_c[np.isfinite(zona_c["RUL_Colapso"])]
    if zona_c.empty:
        zona_c = df_pre[(df_pre["numero_passada"] >= max(1, k_quebra - 5)) & (df_pre["acima_limiar"])].copy()
        zona_c = zona_c[np.isfinite(zona_c["RUL_Colapso"])]
    mae_rul_colapso = (
        round(float(np.mean(np.abs(zona_c["RUL_Colapso"].values - zona_c["rul_real_colapso"].values))), 2)
        if not zona_c.empty
        else np.nan
    )

    # 4c. MAE complementar nas últimas 3 passadas pré-colapso com alerta ativo
    zona_c3 = df_pre[(df_pre["numero_passada"] >= max(1, k_quebra - 3)) & (df_pre["acima_limiar"])].copy()
    zona_c3 = zona_c3[np.isfinite(zona_c3["RUL_Colapso"])]
    mae_rul_colapso_ult3 = (
        round(float(np.mean(np.abs(zona_c3["RUL_Colapso"].values - zona_c3["rul_real_colapso"].values))), 2)
        if not zona_c3.empty
        else np.nan
    )

    resumo = {
        "cenario_id": info_cenario["id"],
        "veiculo": info_cenario["veiculo"],
        "arquitetura": info_cenario["arquitetura"],
        "tracao": info_cenario["tracao"],
        "protocolo": info_cenario["protocolo"],
        "tipo_falha": tipo_falha,
        "total_passadas": int(len(df)),
        "mu_base": round(float(info_limiar["mu_base"]), 6),
        "sigma_base": round(float(info_limiar["sigma_base"]), 6),
        "limiar_alerta": round(float(info_limiar["limiar_alerta"]), 6),
        "mse_max": round(float(df["erro_mse"].max()), 6),
        "fpr_janelas_base_pct": fpr_janelas_base_pct,
        "k_alerta": k_alerta,
        "k_ecu": k_ecu,
        "k_quebra": k_quebra,
        "delta_k_ia": delta_k_ia,
        "delta_k_ecu": delta_k_ecu,
        "antecipacao_pct": antecipacao_pct,
        "validado_go_nogo": validado_go_nogo,
        "mae_rul_termico": mae_rul_termico,
        "mae_rul_colapso": mae_rul_colapso,
        "mae_rul_colapso_ult3": mae_rul_colapso_ult3,
        # Métricas Autoencoder
        "TP": met_ia["TP"],
        "TN": met_ia["TN"],
        "FP": met_ia["FP"],
        "FN": met_ia["FN"],
        "precisao": met_ia["precisao"],
        "recall": met_ia["recall"],
        "f1_score": met_ia["f1_score"],
        # Métricas ECU original (linha de base reativa)
        "ecu_TP": met_ecu["TP"],
        "ecu_FN": met_ecu["FN"],
        "ecu_precisao": met_ecu["precisao"],
        "ecu_recall": met_ecu["recall"],
        "ecu_f1_score": met_ecu["f1_score"],
    }

    return df, resumo


def gerar_tabela_agregada_protocolos(df_resumo):
    """
    Agrega métricas (macro-média e micro-soma de TP/TN/FP/FN) por protocolo de falha e global.
    """
    linhas = []
    grupos = [
        ("Degradação Térmica", df_resumo[df_resumo["tipo_falha"] == "termico"]),
        ("Excesso de Torque", df_resumo[df_resumo["tipo_falha"] == "torque"]),
        ("Consolidado Global (8 cenários)", df_resumo),
    ]

    for nome, g in grupos:
        if g.empty:
            continue
        tp, tn, fp, fn = int(g["TP"].sum()), int(g["TN"].sum()), int(g["FP"].sum()), int(g["FN"].sum())
        micro_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        micro_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

        linhas.append({
            "grupo": nome,
            "n_cenarios": len(g),
            "TP_sum": tp,
            "TN_sum": tn,
            "FP_sum": fp,
            "FN_sum": fn,
            "precisao_macro": round(float(g["precisao"].mean()), 4),
            "recall_macro": round(float(g["recall"].mean()), 4),
            "f1_macro": round(float(g["f1_score"].mean()), 4),
            "f1_micro": round(micro_f1, 4),
            "delta_k_medio": round(float(g["delta_k_ia"].dropna().mean()), 2),
            "ecu_f1_macro": round(float(g["ecu_f1_score"].mean()), 4),
        })

    return pd.DataFrame(linhas)


# =========================================================================================
# TESTE DE VALIDAÇÃO DA ETAPA 5 (COVE_TORQUE + COVET_TERMICO: IA vs. ECU NATIVA)
# =========================================================================================
if __name__ == "__main__":
    from config import CENARIOS, COLUNAS_SENSORES, PREFIXO_CSV, TAMANHO_JANELA, LIMIAR_WOT, SEED_PADRAO
    from data_loader import ingerir_passadas_ordenadas, preparar_dados_autoencoder
    from autoencoder import treinar_autoencoder
    from prognostics import (
        calcular_erros_reconstrucao,
        calibrar_limiar_alerta,
        consolidar_historico_mse,
        avaliar_prognostico_causal,
    )

    testes = [
        ("covet_torque", 2),
        ("covet_termico", 3),
    ]

    resumos = []
    for cid, jan_tend in testes:
        cen = next(c for c in CENARIOS if c["id"] == cid)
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

        rel_enr, resumo = avaliar_cenario_completo(relatorio, cen, info_lim, mse_jan, y_hist)
        resumos.append(resumo)

        erros_class = rel_enr[rel_enr["classificacao_ia"].isin(["FP", "FN"])]
        print(f"\n🔎 Auditoria de Erros ({cid}): {len(erros_class)} divergência(s)")
        if not erros_class.empty:
            print(
                erros_class[
                    ["numero_passada", "erro_mse", "limiar_alerta", "temp_agua_max", "temp_oleo_max", "status", "classificacao_ia"]
                ].to_string(index=False)
            )

    df_res = pd.DataFrame(resumos)

    print("\n=== 1. HORIZONTE DE PROGNÓSTICO (GO/NO-GO) E RUL ===")
    cols_go = [
        "cenario_id", "k_alerta", "k_ecu", "k_quebra", "delta_k_ia",
        "delta_k_ecu", "antecipacao_pct", "validado_go_nogo", "mae_rul_termico", "mae_rul_colapso"
    ]
    print(df_res[cols_go].to_string(index=False))

    print("\n=== 2. MÉTRICAS DIAGNÓSTICAS: AUTOENCODER vs. ECU ORIGINAL ===")
    cols_met = [
        "cenario_id", "TP", "TN", "FP", "FN", "precisao", "recall", "f1_score",
        "fpr_janelas_base_pct", "ecu_recall", "ecu_f1_score"
    ]
    print(df_res[cols_met].to_string(index=False))

    print("\n=== 3. RESUMO AGREGADO ===")
    print(gerar_tabela_agregada_protocolos(df_res).to_string(index=False))
