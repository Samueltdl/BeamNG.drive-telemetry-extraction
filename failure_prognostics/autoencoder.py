import os
import random
import numpy as np
import keras
from keras import layers, models, callbacks

# =========================================================================================
# MÓDULO 2: INTELIGÊNCIA ARTIFICIAL (REDE NEURAL AUTOENCODER E TREINAMENTO DETERMINÍSTICO)
# =========================================================================================


def fixar_sementes(seed=42):
    """
    Garante reprodutibilidade entre execuções limpando a sessão anterior do Keras
    e fixando as sementes aleatórias do Python, NumPy e backend (TensorFlow/Keras).
    """
    keras.backend.clear_session()
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)

    # Ativa determinismo em operações paralelas caso o backend seja TensorFlow
    try:
        import tensorflow as tf
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def construir_autoencoder(tamanho_janela, num_features, ativacao_saida="linear"):
    """
    Constrói a arquitetura simétrica do Autoencoder Denso (128 -> 64 -> 16 -> 64 -> 128).
    Permite alternar a ativação da camada de saída entre 'linear' e 'sigmoid' para
    comparação experimental controlada.
    """
    if ativacao_saida not in ("linear", "sigmoid"):
        raise ValueError(f"Ativação de saída inválida: '{ativacao_saida}'. Use 'linear' ou 'sigmoid'.")

    shape_entrada = (tamanho_janela, num_features)

    modelo = models.Sequential([
        # ENCODER: Comprime progressivamente as correlações multivariadas da janela (20 x 10 = 200)
        layers.Input(shape=shape_entrada),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(64, activation="relu"),

        # BOTTLENECK: Representação latente compacta (16 neurônios)
        layers.Dense(16, activation="relu"),

        # DECODER: Reconstrução simétrica da assinatura saudável
        layers.Dense(64, activation="relu"),
        layers.Dense(128, activation="relu"),

        # CAMADA DE SAÍDA PARAMETRIZÁVEL ('linear' ou 'sigmoid')
        layers.Dense(shape_entrada[0] * shape_entrada[1], activation=ativacao_saida),
        layers.Reshape(shape_entrada),
    ])

    modelo.compile(optimizer="adam", loss="mse")
    return modelo


def treinar_autoencoder(
    X_treino,
    tamanho_janela,
    num_features,
    ativacao_saida="linear",
    seed=42,
    epochs=100,
    batch_size=32,
    val_ratio=0.10,
    patience=10,
    verbose=0,
):
    """
    Treina o Autoencoder de forma determinística e sem viés cronológico na validação:
      - Embaralha a ordem das janelas (mantendo intacta a sequência de 20 passos internos)
        antes de separar 90% treino / 10% validação;
      - Aplica EarlyStopping com restauração dos melhores pesos para evitar overfitting.
    """
    if len(X_treino) < 10:
        raise ValueError(f"Número insuficiente de janelas de treino ({len(X_treino)}).")

    fixar_sementes(seed)

    # Divisão determinística treino/validação embaralhando janelas fechadas de 1,0 s
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X_treino))
    n_val = max(1, int(round(len(X_treino) * val_ratio)))
    idx_val = indices[:n_val]
    idx_tr = indices[n_val:]

    X_tr = X_treino[idx_tr]
    X_val = X_treino[idx_val]

    modelo = construir_autoencoder(
        tamanho_janela=tamanho_janela,
        num_features=num_features,
        ativacao_saida=ativacao_saida,
    )

    parada_antecipada = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        min_delta=1e-5,
        restore_best_weights=True,
    )

    historico = modelo.fit(
        X_tr,
        X_tr,
        validation_data=(X_val, X_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=[parada_antecipada],
        verbose=verbose,
    )

    val_losses = historico.history["val_loss"]
    melhor_epoca = int(np.argmin(val_losses)) + 1

    info_treino = {
        "ativacao_saida": ativacao_saida,
        "seed": seed,
        "n_janelas_treino": len(X_tr),
        "n_janelas_val": len(X_val),
        "epocas_executadas": len(val_losses),
        "melhor_epoca": melhor_epoca,
        "melhor_val_loss": float(np.min(val_losses)),
    }

    return modelo, historico, info_treino


# =========================================================================================
# TESTE DE VALIDAÇÃO DA ETAPA 2 (REPRODUTIBILIDADE + LINEAR vs. SIGMOID EM 1 CENÁRIO)
# =========================================================================================
if __name__ == "__main__":
    from config import CENARIOS, COLUNAS_SENSORES, PREFIXO_CSV, TAMANHO_JANELA, LIMIAR_WOT, SEED_PADRAO
    from data_loader import ingerir_passadas_ordenadas, preparar_dados_autoencoder

    # Usa o cenário mais rápido (covet_torque) para validar reprodutibilidade e ativações
    cen_teste = next(c for c in CENARIOS if c["id"] == "covet_torque")
    print(f"🧪 Validando Etapa 2 no cenário '{cen_teste['id']}'...\n")

    df_wot, _ = ingerir_passadas_ordenadas(cen_teste["pasta"], prefixo=PREFIXO_CSV, limiar_wot=LIMIAR_WOT)
    df_base = df_wot[df_wot["numero_passada"].isin(cen_teste["passadas_saudaveis"])]
    X_base, _, scaler = preparar_dados_autoencoder(df_base, COLUNAS_SENSORES, TAMANHO_JANELA, scaler=None)
    X_hist, y_hist, _ = preparar_dados_autoencoder(df_wot, COLUNAS_SENSORES, TAMANHO_JANELA, scaler=scaler)

    # 1. Teste de reprodutibilidade (2 treinos idênticos com 'linear' e mesma seed)
    m1, _, info1 = treinar_autoencoder(X_base, TAMANHO_JANELA, len(COLUNAS_SENSORES), ativacao_saida="linear", seed=SEED_PADRAO)
    mse1 = np.mean(np.square(X_hist - m1.predict(X_hist, verbose=0)), axis=(1, 2))

    m2, _, info2 = treinar_autoencoder(X_base, TAMANHO_JANELA, len(COLUNAS_SENSORES), ativacao_saida="linear", seed=SEED_PADRAO)
    mse2 = np.mean(np.square(X_hist - m2.predict(X_hist, verbose=0)), axis=(1, 2))

    diff_max = float(np.max(np.abs(mse1 - mse2)))
    print("=== 1. TESTE DE REPRODUTIBILIDADE (LINEAR x2) ===")
    print(f"Treino 1 -> Épocas: {info1['epocas_executadas']} (melhor: {info1['melhor_epoca']}) | val_loss: {info1['melhor_val_loss']:.6f}")
    print(f"Treino 2 -> Épocas: {info2['epocas_executadas']} (melhor: {info2['melhor_epoca']}) | val_loss: {info2['melhor_val_loss']:.6f}")
    print(f"Diferença máxima absoluta no MSE entre os dois treinos: {diff_max:.8f}")
    print("Status reprodutibilidade:", "OK (100% determinístico)" if diff_max < 1e-6 else "ATENÇÃO (variação numérica)")

    # 2. Teste funcional com ativação 'sigmoid'
    ms, _, infos = treinar_autoencoder(X_base, TAMANHO_JANELA, len(COLUNAS_SENSORES), ativacao_saida="sigmoid", seed=SEED_PADRAO)
    mses = np.mean(np.square(X_hist - ms.predict(X_hist, verbose=0)), axis=(1, 2))

    print("\n=== 2. COMPARAÇÃO RÁPIDA POR PASSADA (LINEAR vs. SIGMOID) ===")
    print(f"Sigmoid  -> Épocas: {infos['epocas_executadas']} (melhor: {infos['melhor_epoca']}) | val_loss: {infos['melhor_val_loss']:.6f}")
    for p in np.unique(y_hist):
        e_lin = float(np.mean(mse1[y_hist == p]))
        e_sig = float(np.mean(mses[y_hist == p]))
        print(f"Passada {p:2d} | MSE Linear: {e_lin:.6f} | MSE Sigmoid: {e_sig:.6f}")
