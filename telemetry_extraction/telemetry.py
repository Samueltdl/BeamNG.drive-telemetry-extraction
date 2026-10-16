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
    
    # Acessa o subgrupo de deformação com segurança (se não existir, retorna um dict vazio)
    grupos_dano = d.get('deform_group_damage', {})
    
    for col in COLUNAS:
        # --- LÓGICA DE EXTRAÇÃO DOS RÓTULOS DE DANO (GROUND TRUTH) ---
        if col == 'damage_mainEngine':
            linha[col] = grupos_dano.get('mainEngine', {}).get('damage', 0.0)
            
        elif col == 'damage_radiator':
            linha[col] = grupos_dano.get('radiator_damage', {}).get('damage', 0.0)
            
        elif col == 'damage_oilpan':
            linha[col] = grupos_dano.get('oilpan_damage', {}).get('damage', 0.0)
            
        elif col == 'damage_turbo':
            linha[col] = grupos_dano.get('mainEngine_turbo', {}).get('damage', 0.0)
            
        # --- LÓGICA DE EXTRAÇÃO DOS SENSORES COMUNS ---
        elif col != 'tempo':
            linha[col] = e.get(col)
            
    return linha
