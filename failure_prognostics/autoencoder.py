from keras import layers, models

# =========================================================================================
# MÓDULO 2: INTELIGÊNCIA ARTIFICIAL (APRENDIZADO NÃO-SUPERVISIONADO)
# =========================================================================================

def construir_autoencoder(tamanho_janela, num_features):
    """
    Constrói a arquitetura matemática do Autoencoder utilizando Keras/TensorFlow.
    O Autoencoder é treinado apenas com dados saudáveis. Ele aprende a comprimir e reconstruir
    a assinatura ideal. Quando exposto a uma anomalia, ele erra a reconstrução.
    """
    shape_entrada = (tamanho_janela, num_features) # Dimensões do tensor (tempo, sensores)
    
    modelo = models.Sequential([
        # ENCODER: Comprime progressivamente as variáveis, forçando a rede a aprender as
        # correlações vitais mais puras (como a relação intrínseca entre RPM e pressão do turbo)
        layers.Input(shape=shape_entrada),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(64, activation='relu'),
        
        # BOTTLENECK: Representação latente. O ponto de compressão máxima onde os ruídos são descartados.
        layers.Dense(16, activation='relu'),
        
        # DECODER: Tenta reconstruir a série temporal original a partir da compressão
        layers.Dense(64, activation='relu'),
        layers.Dense(128, activation='relu'),
        
        # CAMADA DE SAÍDA: A ativação 'linear' (e não 'sigmoid') permite que a rede extrapole
        # os limites originais quando os sensores em falha ultrapassarem a escala máxima de 1.0
        layers.Dense(shape_entrada[0] * shape_entrada[1], activation='linear'),
        layers.Reshape(shape_entrada)
    ])
    
    # O modelo é otimizado minimizando o Erro Quadrático Médio (MSE).
    # Quanto menor o MSE, mais perfeita é a reconstrução do estado saudável do motor.
    modelo.compile(optimizer='adam', loss='mse')
    return modelo
