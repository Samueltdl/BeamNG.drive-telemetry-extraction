from config import COLUNAS, PRECISAO
#=================================================================
# Funções auxiliares para manipulação de dados de telemetria
#=================================================================

# Arredonda os valores de uma linha de telemetria de acordo com a precisão definida em PRECISAO
def arredondar_linha(linha):
    for col, casas in PRECISAO.items():
        if col in linha and casas is not None and linha[col] is not None:
            try:
                linha[col] = round(linha[col], casas)
            except (TypeError, ValueError):
                pass
    return linha

# Extrai os valores de telemetria de um dicionário e retorna uma linha formatada para CSV
def extrair_linha(tempo_segundos, e, d):
    linha = {'tempo': tempo_segundos}
    for col in COLUNAS:
        if col == 'damage':
            linha[col] = d.get('damage', 0.0)
        elif col != 'tempo':
            linha[col] = e.get(col)
    return linha
