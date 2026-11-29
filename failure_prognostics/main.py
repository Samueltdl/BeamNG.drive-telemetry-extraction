from pathlib import Path
import time
import numpy as np
import pandas as pd

from config import (
    CENARIOS,
    COLUNAS_SENSORES,
    LIMIAR_WOT,
    PREFIXO_CSV,
    SEED_PADRAO,
    TAMANHO_JANELA,
)
from data_loader import ingerir_passadas_ordenadas, preparar_dados_autoencoder
from autoencoder import treinar_autoencoder
from prognostics import (
    avaliar_prognostico_causal,
    calcular_erros_reconstrucao,
    calibrar_limiar_alerta,
    consolidar_historico_mse,
    resumir_causa_raiz,
)
from metrics import avaliar_cenario_completo, gerar_tabela_agregada_protocolos

# =========================================================================================
# ORQUESTRADOR EM LOTE DOS 8 CENÁRIOS + DUELO SIGMOID vs. LINEAR (ETAPA 6)
# =========================================================================================

PASTA_SAIDA = Path(__file__).resolve().parent / "resultados_experimento"
ATIVACOES_TESTE = ["sigmoid"]
EPOCAS_MAX = 150
JANELA_TENDENCIA_POR_TIPO = {
    "termico": 3,
    "torque": 2,
}


def executar_bateria_por_ativacao(ativacao_saida):
    """
    Executa o pipeline completo nos 8 cenários para uma ativação de saída ('sigmoid' ou 'linear'):
      - Passo A: Ingestão, treino determinístico, MSE por passada/sensor e limiar causal (mu+3s);
      - Passo B: Calibração cruzada Leave-One-Vehicle-Out (LOVO) dos fatores de colapso da RUL,
                 prognóstico causal (6 estados) e cálculo completo de métricas (IA vs. ECU).
    """
    print("\n" + "=" * 96)
    print(f"🚀 INICIANDO EXPERIMENTO COMPLETO (8 CENÁRIOS) — ATIVAÇÃO DE SAÍDA: '{ativacao_saida.upper()}'")
    print("=" * 96)

    intermediarios = []

    # -------------------------------------------------------------------------------------
    # PASSO A: Treinamento individual e extração causal do MSE e do Limiar_alerta
    # -------------------------------------------------------------------------------------
    for idx, cen in enumerate(CENARIOS, start=1):
        t0 = time.perf_counter()
        print(f"  [{idx}/8] Processando {cen['id']:18s} ({ativacao_saida})...", end=" ", flush=True)

        df_wot, df_aud = ingerir_passadas_ordenadas(
            cen["pasta"], prefixo=PREFIXO_CSV, limiar_wot=LIMIAR_WOT
        )
        df_base = df_wot[df_wot["numero_passada"].isin(cen["passadas_saudaveis"])]

        X_base, _, scaler = preparar_dados_autoencoder(
            df_base, COLUNAS_SENSORES, tamanho_janela=TAMANHO_JANELA, scaler=None
        )
        X_hist, y_hist, _ = preparar_dados_autoencoder(
            df_wot, COLUNAS_SENSORES, tamanho_janela=TAMANHO_JANELA, scaler=scaler
        )

        modelo, _, info_treino = treinar_autoencoder(
            X_base,
            tamanho_janela=TAMANHO_JANELA,
            num_features=len(COLUNAS_SENSORES),
            ativacao_saida=ativacao_saida,
            seed=SEED_PADRAO,
            epochs=EPOCAS_MAX,
        )

        mse_jan, df_mse_p, df_mse_s = calcular_erros_reconstrucao(
            modelo, X_hist, y_hist, COLUNAS_SENSORES
        )
        info_limiar = calibrar_limiar_alerta(
            mse_jan, y_hist, cen["passadas_saudaveis"], metodo="media_3sigma", fator_sigma=3.0
        )
        hist_base = consolidar_historico_mse(df_aud, df_mse_p, df_mse_s, info_limiar)

        # Razão observada entre pico de MSE e limiar_alerta (usada apenas nos OUTROS carros via LOVO)
        mse_pico = float(hist_base["erro_mse"].max())
        razao_pico_limiar = mse_pico / float(info_limiar["limiar_alerta"])

        dt = time.perf_counter() - t0
        print(
            f"OK ({dt:4.1f}s | épocas={info_treino['epocas_executadas']:3d} | "
            f"limiar={info_limiar['limiar_alerta']:.5f} | pico={mse_pico:.4f})"
        )

        intermediarios.append({
            "cenario": cen,
            "info_treino": info_treino,
            "info_limiar": info_limiar,
            "mse_janelas": mse_jan,
            "y_passadas": y_hist,
            "df_mse_sensores": df_mse_s,
            "hist_base": hist_base,
            "razao_pico_limiar": razao_pico_limiar,
        })

    # -------------------------------------------------------------------------------------
    # PASSO B: Calibração LOVO (zero vazamento do carro avaliado), RUL causal e Métricas
    # -------------------------------------------------------------------------------------
    todos_relatorios = []
    todos_resumos = []
    todas_contrib_passada = []
    todos_rankings_causa_raiz = []

    for item in intermediarios:
        cen = item["cenario"]
        veiculo_atual = cen["veiculo"]

        # Seleciona fatores de colapso exclusivamente dos OUTROS 3 veículos da frota (LOVO)
        razoes_term_outros = [
            x["razao_pico_limiar"]
            for x in intermediarios
            if x["cenario"]["veiculo"] != veiculo_atual and x["cenario"]["tipo_falha"] == "termico"
        ]
        razoes_mec_outros = [
            x["razao_pico_limiar"]
            for x in intermediarios
            if x["cenario"]["veiculo"] != veiculo_atual and x["cenario"]["tipo_falha"] == "torque"
        ]

        fator_termico_lovo = float(np.median(razoes_term_outros)) if razoes_term_outros else 150.0
        fator_mecanico_lovo = float(np.median(razoes_mec_outros)) if razoes_mec_outros else 8.0

        jan_tend = JANELA_TENDENCIA_POR_TIPO[cen["tipo_falha"]]

        relatorio = avaliar_prognostico_causal(
            item["hist_base"],
            janela_tendencia=jan_tend,
            fator_colapso_mecanico=fator_mecanico_lovo,
            fator_colapso_termico=fator_termico_lovo,
        )

        rel_enr, resumo = avaliar_cenario_completo(
            relatorio,
            info_cenario=cen,
            info_limiar=item["info_limiar"],
            mse_janelas=item["mse_janelas"],
            y_passadas=item["y_passadas"],
        )

        # Metadados de rastreabilidade do experimento
        rel_enr.insert(0, "protocolo", cen["protocolo"])
        rel_enr.insert(0, "veiculo", cen["veiculo"])
        rel_enr.insert(0, "cenario_id", cen["id"])
        rel_enr.insert(0, "ativacao_saida", ativacao_saida)

        resumo["ativacao_saida"] = ativacao_saida
        resumo["epocas_treino"] = item["info_treino"]["epocas_executadas"]
        resumo["melhor_epoca"] = item["info_treino"]["melhor_epoca"]
        resumo["melhor_val_loss"] = round(item["info_treino"]["melhor_val_loss"], 6)
        resumo["razao_pico_base"] = round(
            float(rel_enr["erro_mse"].max()) / max(float(item["info_limiar"]["mu_base"]), 1e-9), 2
        )
        resumo["fator_lovo_termico"] = round(fator_termico_lovo, 2)
        resumo["fator_lovo_mecanico"] = round(fator_mecanico_lovo, 2)

        # Causa raiz (ranking dos 10 sensores nas passadas anômalas)
        ranking_cr = resumir_causa_raiz(
            item["df_mse_sensores"], rel_enr, COLUNAS_SENSORES, apenas_anomalas=True
        )
        ranking_cr.insert(0, "protocolo", cen["protocolo"])
        ranking_cr.insert(0, "veiculo", cen["veiculo"])
        ranking_cr.insert(0, "cenario_id", cen["id"])
        ranking_cr.insert(0, "ativacao_saida", ativacao_saida)

        resumo["top1_sensor"] = ranking_cr.loc[0, "sensor"]
        resumo["top1_pct"] = ranking_cr.loc[0, "contribuicao_pct"]
        resumo["top2_sensor"] = ranking_cr.loc[1, "sensor"]
        resumo["top2_pct"] = ranking_cr.loc[1, "contribuicao_pct"]

        df_s = item["df_mse_sensores"].copy()
        df_s.insert(0, "cenario_id", cen["id"])
        df_s.insert(0, "ativacao_saida", ativacao_saida)

        todos_relatorios.append(rel_enr)
        todos_resumos.append(resumo)
        todas_contrib_passada.append(df_s)
        todos_rankings_causa_raiz.append(ranking_cr)

    df_relatorios = pd.concat(todos_relatorios, ignore_index=True)
    df_resumos = pd.DataFrame(todos_resumos)
    df_agregado = gerar_tabela_agregada_protocolos(df_resumos)
    df_agregado.insert(0, "ativacao_saida", ativacao_saida)
    df_contrib = pd.concat(todas_contrib_passada, ignore_index=True)
    df_causa_raiz = pd.concat(todos_rankings_causa_raiz, ignore_index=True)

    # Exportação dos arquivos consolidados desta ativação
    PASTA_SAIDA.mkdir(parents=True, exist_ok=True)
    df_relatorios.to_csv(PASTA_SAIDA / f"resultados_por_passada_{ativacao_saida}.csv", index=False)
    df_resumos.to_csv(PASTA_SAIDA / f"resumo_8_cenarios_{ativacao_saida}.csv", index=False)
    df_agregado.to_csv(PASTA_SAIDA / f"resumo_agregado_{ativacao_saida}.csv", index=False)
    df_contrib.to_csv(PASTA_SAIDA / f"contribuicao_sensores_{ativacao_saida}.csv", index=False)
    df_causa_raiz.to_csv(PASTA_SAIDA / f"causa_raiz_resumo_{ativacao_saida}.csv", index=False)

    return df_relatorios, df_resumos, df_agregado, df_causa_raiz


def main():
    t_inicio = time.perf_counter()
    resultados_resumo = {}
    resultados_agregado = {}

    for ativacao in ATIVACOES_TESTE:
        _, df_res, df_agr, _ = executar_bateria_por_ativacao(ativacao)
        resultados_resumo[ativacao] = df_res
        resultados_agregado[ativacao] = df_agr

    # -------------------------------------------------------------------------------------
    # CONSOLIDAÇÃO DO DUELO SIGMOID vs. LINEAR
    # -------------------------------------------------------------------------------------
    # df_sig = resultados_resumo["sigmoid"]
    # df_lin = resultados_resumo["linear"]

    # comp = pd.merge(
    #     df_sig[
    #         [
    #             "cenario_id", "protocolo", "k_quebra", "k_ecu",
    #             "limiar_alerta", "k_alerta", "delta_k_ia", "FP", "FN",
    #             "precisao", "recall", "f1_score", "fpr_janelas_base_pct",
    #             "razao_pico_base", "mae_rul_colapso", "top1_sensor", "top1_pct",
    #         ]
    #     ],
    #     df_lin[
    #         [
    #             "cenario_id", "limiar_alerta", "k_alerta", "delta_k_ia", "FP", "FN",
    #             "precisao", "recall", "f1_score", "fpr_janelas_base_pct",
    #             "razao_pico_base", "mae_rul_colapso", "top1_sensor", "top1_pct",
    #         ]
    #     ],
    #     on="cenario_id",
    #     suffixes=("_sig", "_lin"),
    # )
    # comp.to_csv(PASTA_SAIDA / "comparativo_ativacoes_sigmoid_vs_linear.csv", index=False)

    # df_agr_total = pd.concat(
    #     [resultados_agregado["sigmoid"], resultados_agregado["linear"]], ignore_index=True
    # )
    # df_agr_total.to_csv(PASTA_SAIDA / "comparativo_agregado_sigmoid_vs_linear.csv", index=False)

    # -------------------------------------------------------------------------------------
    # IMPRESSÃO DO RELATÓRIO COMPARATIVO NO TERMINAL
    # -------------------------------------------------------------------------------------
    # print("\n" + "=" * 96)
    # print("📊 1. DUELO SIGMOID vs. LINEAR — DESEMPENHO POR CENÁRIO (8 BATERIAS)")
    # print("=" * 96)
    # cols_duelo = [
    #     "cenario_id", "k_quebra",
    #     "k_alerta_sig", "delta_k_ia_sig", "FP_sig", "FN_sig", "f1_score_sig", "razao_pico_base_sig",
    #     "k_alerta_lin", "delta_k_ia_lin", "FP_lin", "FN_lin", "f1_score_lin", "razao_pico_base_lin",
    # ]
    # print(comp[cols_duelo].to_string(index=False))

    # print("\n" + "=" * 96)
    # print("📈 2. RESUMO AGREGADO: SIGMOID vs. LINEAR (MACRO / MICRO F1 E ECU)")
    # print("=" * 96)
    # print(df_agr_total.to_string(index=False))

    for ativacao in ATIVACOES_TESTE:
        df_r = resultados_resumo[ativacao]
        print("\n" + "-" * 96)
        print(f"🔎 3. DETALHAMENTO COMPLETO — ATIVAÇÃO '{ativacao.upper()}'")
        print("-" * 96)
        cols_det = [
            "cenario_id", "mu_base", "limiar_alerta", "mse_max", "k_alerta", "k_ecu",
            "k_quebra", "delta_k_ia", "antecipacao_pct", "validado_go_nogo",
            "precisao", "recall", "f1_score", "mae_rul_termico", "mae_rul_colapso",
            "top1_sensor", "top1_pct",
        ]
        print(df_r[cols_det].to_string(index=False))

    dt_total = time.perf_counter() - t_inicio
    print("\n" + "=" * 96)
    print(f"✅ Etapa 6 concluída em {dt_total:.1f}s! Arquivos exportados em:")
    print(f"   {PASTA_SAIDA}")
    print("=" * 96)


if __name__ == "__main__":
    main()