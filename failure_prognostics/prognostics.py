import pandas as pd
import numpy as np

# =========================================================================================
# MÓDULO 3: PROGNÓSTICO DE FALHAS E CÁLCULO DE VIDA ÚTIL RESTANTE (RUL)
# =========================================================================================

def avaliar_historico_universal(
    modelo, X_completo, y_passadas, df_bruto, 
    limiar_alerta=0.015, janela_tendencia=3
):
    """
    Algoritmo universal de prognóstico. Calcula o Erro MSE de cada passada, detecta 
    automaticamente o tipo de falha (Térmica Lenta vs. Mecânica Súbita) e projeta
    a Vida Útil Restante (RUL) baseando-se na velocidade de degradação da curva (Regressão).
    """
    # Pede à IA para reconstruir todo o histórico. Em seguida, calcula a diferença 
    # matemática (MSE) entre a telemetria real e o que a IA reconstruiu.
    reconstrucoes = modelo.predict(X_completo, verbose=0)
    erros_por_janela = np.mean(np.square(X_completo - reconstrucoes), axis=(1, 2))
    
    # Agrupa o erro médio da IA por cada número de puxada
    df_resultados = pd.DataFrame({'numero_passada': y_passadas, 'erro_mse': erros_por_janela})
    historico = df_resultados.groupby('numero_passada')['erro_mse'].mean().reset_index()
    
    # Extrai a "Verdade Física" (Ground Truth) diretamente dos logs do simulador
    auditoria = df_bruto.groupby('numero_passada').agg(
        tempo_pista=('tempo', 'max'),
        temp_agua_max=('water_temperature', 'max'),
        temp_oleo_max=('oil_temperature', 'max'),
        motor_quebrou=('engineRunning', lambda x: (x == 0).any())
    ).reset_index()
    historico = pd.merge(historico, auditoria, on='numero_passada', how='left')
    
    # ============================================================================
    # AUTO-CALIBRAÇÃO INTELIGENTE (Identifica o tipo de cenário físico)
    # ============================================================================
    passadas_quebra = historico[historico['motor_quebrou'] == True]
    limiar_colapso = (passadas_quebra['erro_mse'].iloc[0] * 0.95) if not passadas_quebra.empty else 0.950
    
    passadas_130 = historico[historico['temp_agua_max'] >= 130.0]
    cenario_termico = not passadas_130.empty
    
    if cenario_termico:
        # Quebra por Degradação Térmica (Ex: Falta de radiador, água satura em 130°C)
        limiar_dano_130c = passadas_130['erro_mse'].iloc[0]
        print(f"\n[MODO: DEGRADAÇÃO TÉRMICA] Limiar 130°C: {limiar_dano_130c:.4f} | Colapso: {limiar_colapso:.4f}")
    else:
        # Quebra Mecânica Súbita (Ex: Excesso de Torque). A água não ferveu. 
        # Desativa o alerta de 130°C para não gerar falso positivo cruzado.
        limiar_dano_130c = np.inf
        print(f"\n[MODO: COLAPSO MECÂNICO / SOBRECARGA] Limiar Colapso Súbito: {limiar_colapso:.4f}")

    rul_estagio_1, rul_estagio_2, status_motor = [], [], []
    
    # Laço de monitoramento simulando o acompanhamento nos boxes, passada a passada
    for idx in range(len(historico)):
        erro_atual = historico.loc[idx, 'erro_mse']
        agua_max = historico.loc[idx, 'temp_agua_max']
        quebrou = historico.loc[idx, 'motor_quebrou']
        
        # Aguarda N passadas para conseguir desenhar a reta de tendência
        if idx + 1 < janela_tendencia:
            rul_estagio_1.append(np.nan)
            rul_estagio_2.append(np.nan)
            status_motor.append("CALIBRANDO_TENDENCIA")
            continue
            
        # Regressão Linear Simples (Numpy Polyfit) para calcular a inclinação (Taxa de Degradação)
        fatia = historico.iloc[idx - janela_tendencia + 1 : idx + 1]
        taxa_degradacao, _ = np.polyfit(fatia['numero_passada'].values, fatia['erro_mse'].values, 1)
        
        # --- CÁLCULO DE RUL (VIDA ÚTIL RESTANTE EM NÚMERO DE PASSADAS) ---
        # Estágio 1: Passadas restantes até o dano térmico permanente (se aplicável)
        if cenario_termico and (erro_atual >= limiar_dano_130c or agua_max >= 130.0):
            r1 = 0.0
        elif erro_atual < limiar_alerta or taxa_degradacao <= 0.001:
            r1 = np.inf
        else:
            r1 = round(max(0.0, (limiar_dano_130c - erro_atual) / taxa_degradacao), 1)
        rul_estagio_1.append(r1 if cenario_termico else np.nan)
        
        # Estágio 2: Passadas restantes até o colapso estrutural do motor
        if erro_atual >= limiar_colapso or quebrou:
            r2 = 0.0
        elif erro_atual < limiar_alerta or taxa_degradacao <= 0.001:
            r2 = np.inf
        else:
            r2 = round(max(0.0, (limiar_colapso - erro_atual) / taxa_degradacao), 1)
        rul_estagio_2.append(r2)
        
        # --- ALGORITMO DE CLASSIFICAÇÃO DE STATUS DE RISCO ---
        if quebrou or erro_atual >= limiar_colapso:
            status_motor.append("COLAPSO_CATASTROFICO")
        elif cenario_termico and erro_atual >= limiar_dano_130c:
            status_motor.append("DANO_PERMANENTE_130C")
        elif (not cenario_termico and erro_atual >= limiar_colapso * 0.50) or (cenario_termico and erro_atual >= limiar_dano_130c * 1.50):
            status_motor.append("RISCO_QUEBRA_IMINENTE")
        elif erro_atual >= limiar_alerta:
            status_motor.append("ANOMALIA_DETECTADA")
        else:
            status_motor.append("SAUDAVEL")
            
    historico['status'] = status_motor
    historico['RUL_Termico'] = rul_estagio_1
    historico['RUL_Colapso'] = rul_estagio_2
    
    return historico
