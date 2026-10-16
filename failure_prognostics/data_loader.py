import pandas as pd
import numpy as np
import glob
import os
from sklearn.preprocessing import MinMaxScaler

# =========================================================================================
# MÓDULO 1: INGESTÃO E PRÉ-PROCESSAMENTO (ETL)
# =========================================================================================

def ingerir_passadas_ordenadas(caminho_pasta, prefixo="telemetria_puxada_"):
    """
    Lê os arquivos CSV do diretório, ordena cronologicamente e unifica os dados.
    Aplica um filtro de domínio: a Inteligência Artificial só analisa o motor sob 
    estresse real (acelerador >= 90%), ignorando desacelerações e marcha lenta.
    """
    arquivos = glob.glob(os.path.join(caminho_pasta, f"{prefixo}*.csv"))
    # Ordenação lógica garante que puxada_2 venha antes de puxada_10
    arquivos.sort(key=lambda x: int(os.path.basename(x).split('_')[-1].split('.')[0]))
    
    lista_df = []
    
    for indice, arquivo in enumerate(arquivos):
        df_passada = pd.read_csv(arquivo) # Carrega o CSV na memória usando Pandas
        df_passada['numero_passada'] = indice + 1 # Cria um rastreador cronológico da vida do motor
        
        # Filtro de Carga Ativa: Mantém apenas as linhas onde o piloto está com pé cravado (WOT)
        if 'throttle' in df_passada.columns:
            df_passada = df_passada[df_passada['throttle'] >= 0.90].copy()
            
        lista_df.append(df_passada)
        
    if not lista_df:
        raise ValueError("Nenhum arquivo CSV correspondente foi encontrado na pasta.")
        
    # Concatena o histórico inteiro do veículo em uma única tabela (DataFrame) contínua
    df_historico_completo = pd.concat(lista_df, ignore_index=True)
    return df_historico_completo


def preparar_dados_autoencoder(df_historico, colunas_alvo, tamanho_janela=20, scaler=None):
    """
    Prepara os dados matemáticos para a Rede Neural.
    Aplica Normalização (Min-Max) para alinhar grandezas e Segmentação Temporal (Sliding Windows)
    para evitar a 'cegueira temporal', dando contexto histórico contínuo ao algoritmo.
    """
    # Filtro de Integridade: A IA só lê os dados enquanto o motor está vivo na simulação
    if 'engineRunning' in df_historico.columns:
        df_processamento = df_historico[df_historico['engineRunning'] > 0].copy()
    else:
        df_processamento = df_historico.copy()
        
    # Preenchimento de nulos com zero para evitar que a matriz de dados trave o TensorFlow
    df_processamento[colunas_alvo] = df_processamento[colunas_alvo].fillna(0)
    
    # 1. Normalização Matemática (Min-Max Scaler do Scikit-Learn)
    # Transforma métricas de escalas diferentes (ex: RPM na casa dos milhares e Pressão em decimais)
    # para uma mesma proporção, garantindo que nenhuma variável ofusque a outra na rede neural.
    if scaler is None:
        scaler = MinMaxScaler()
        df_processamento[colunas_alvo] = scaler.fit_transform(df_processamento[colunas_alvo])
    else:
        # Se um scaler treinado no Baseline for fornecido, apenas aplica a proporção aprendida
        df_processamento[colunas_alvo] = scaler.transform(df_processamento[colunas_alvo])
    
    sequencias = []
    passadas_janela = []
    
    # 2. Janelamento Temporal (Sliding Windows)
    # Agrupa os milissegundos isolados em blocos contínuos (ex: janelas de 20 instantes de tempo).
    # Isso permite que a IA compreenda a inclinação/tendência da curva, e não apenas pontos isolados.
    for numero_passada, df_passada in df_processamento.groupby('numero_passada'):
        dados_matriz = df_passada[colunas_alvo].values
        
        if len(dados_matriz) >= tamanho_janela:
            for i in range(len(dados_matriz) - tamanho_janela + 1):
                janela = dados_matriz[i : i + tamanho_janela]
                sequencias.append(janela)
                passadas_janela.append(numero_passada)
            
    # Converte listas para Arrays N-Dimensionais do NumPy (formato exigido pelo TensorFlow)
    X_pronto = np.array(sequencias)
    y_passadas = np.array(passadas_janela)
    
    return X_pronto, y_passadas, scaler
