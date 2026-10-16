from config import CAMINHO_DATASET, COLUNAS_SENSORES, TAMANHO_JANELA, PASSADAS_SAUDAVEIS
from data_loader import ingerir_passadas_ordenadas, preparar_dados_autoencoder
from autoencoder import construir_autoencoder
from prognostics import avaliar_historico_universal

# =========================================================================================
# EXECUÇÃO PRINCIPAL (MAIN)
# =========================================================================================

if __name__ == '__main__':

    # 1. Ingestão e Limpeza de Dados
    df_motor = ingerir_passadas_ordenadas(CAMINHO_DATASET)

    # 2. Separação do Baseline (Motor Saudável) e Treinamento do Min-Max Scaler
    df_treino = df_motor[df_motor['numero_passada'].isin(PASSADAS_SAUDAVEIS)]
    X_treino, _, escalonador = preparar_dados_autoencoder(
        df_treino, COLUNAS_SENSORES, tamanho_janela=TAMANHO_JANELA, scaler=None
    )

    # 3. Preparação do Histórico Completo utilizando o Scaler treinado na puxada saudável
    X_historico, y_passadas, _ = preparar_dados_autoencoder(
        df_motor, COLUNAS_SENSORES, tamanho_janela=TAMANHO_JANELA, scaler=escalonador
    )

    # 4. Construção e Treinamento do Modelo Preditivo (Autoencoder)
    autoencoder = construir_autoencoder(TAMANHO_JANELA, len(COLUNAS_SENSORES))
    print("\n[AI] Treinando a assinatura saudável da Inteligência Artificial...")
    autoencoder.fit(
        X_treino, X_treino,
        epochs=50,
        batch_size=32,
        validation_split=0.1, # 10% dos dados para validação interna contra Overfitting
        verbose=1
    )

    # 5. Avaliação do Motor e Emissão dos Diagnósticos por Passada
    relatorio = avaliar_historico_universal(
        autoencoder, X_historico, y_passadas, df_bruto=df_motor,
        limiar_alerta=0.015,
        janela_tendencia=2
    )
    
    print("\n=== RELATÓRIO UNIVERSAL DE PROGNÓSTICO DE FALHAS ===")
    colunas_exibicao = ['numero_passada', 'tempo_pista', 'erro_mse', 'temp_agua_max', 'temp_oleo_max', 'status', 'RUL_Termico', 'RUL_Colapso']
    print(relatorio[colunas_exibicao].to_string(index=False))
