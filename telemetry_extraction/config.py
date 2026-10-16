# Configurações do Veículo de Teste
VEICULO_MODELO = 'barstow' 
VEICULO_CONFIG = 'vehicles/barstow/gavrilbarstowquebraporestressetermico089589.pc'
# 'vehicles/covet/covetquebraporestressetermico466095.pc'
# 'vehicles/covet/covetquebraporexcessoderotacao720315.pc'

# ============================================
# 'vehicles/barstow/gavrilbarstowquebraporexcessodetorque174534.pc'
# 'vehicles/barstow/gavrilbarstowquebraporestressetermico089589.pc'

# Coordenadas de Spawn
POSICAO_LARGADA = (-190.429, -158.714, 119.543) # Posição de largada do carro (x, y, z)

#ANGULO_GRAUS = -126.534 # Ângulo de largada do carro (em graus, sentido anti-horário)
ANGULO_GRAUS = -128

# Configurações da Puxada
MAX_STEPS = 1500  # Limite de passos por puxada (aprox. 1 minuto a 25Hz)
DISTANCIA_ALVO_METROS = 201 # Distância alvo em metros

# COLUNAS DO CSV (organizadas por categoria)
COLUNAS = [
    'tempo',
    # Térmico / lubrificação
    'rpm', 'radiator_fan_spin', 'water_temperature', 'oil_temperature', 'oil',
    'engine_load', 'exhaust_flow', 'check_engine', 'exhaustTemperature', 'engineBlockTemperature',
    # Turbo
    'turboBoost', 'turboBoostMax', 'turboRPM', 'turboSpin', 'turboRpmRatio',
    # Embreagem / transmissão
    'clutch', 'clutch_ratio', 'lockupClutchRatio', 'clutch_input', 'driveshaft',
    'gear', 'gear_index', 'gearModeIndex', 'is_shifting',
    # Dinâmica / tração
    'wheelspeed', 'avg_wheel_av', 'accXSmooth', 'accYSmooth', 'accZSmooth',
    #'wheelThermals',
    # Piloto / contexto
    'throttle', 'throttle_input', 'engine_throttle',
    'fuel', 'fuel_volume', 'odometer', 'trip',
    'ignition', 'ignitionLevel', 'engineRunning', 'running',
    'maxrpm', 'idlerpm',
    # Dano (referência de evento, não é degradação progressiva)
    'damage_mainEngine', 'damage_radiator', 'damage_oilpan', 'damage_turbo',
]

# Quantas casas decimais cada coluna deve ter
PRECISAO = {
    'rpm': 0,                   # inteiro é suficiente
    'radiator_fan_spin': 3,
    'water_temperature': 1,      # 1 casa já é mais que suficiente
    'exhaustTemperature': 1,
    'engineBlockTemperature': 1,
    'oil_temperature': 1,
    'oil': 0,                   # É booleano (0 ou 1)
    'engine_load': 3,
    'exhaust_flow': 3,
    'check_engine': None,        # booleano, não arredonda
    'turboBoost': 2,
    'turboBoostMax': 2,
    'turboRPM': 0,
    'turboSpin': 3,
    'turboRpmRatio': 3,
    'clutch': 3,
    'clutch_ratio': 3,
    'lockupClutchRatio': 3,
    'clutch_input': 3,
    'driveshaft': 2,
    'gear': 1,
    'gear_index': 0,
    'gearModeIndex': 0,
    'is_shifting': None,
    'wheelspeed': 3,              # m/s -- 3 casas dá precisão de mm/s
    'avg_wheel_av': 3,
    'accXSmooth': 3,
    'accYSmooth': 3,
    'accZSmooth': 3,
    'throttle': 3,
    'throttle_input': 3,
    'engine_throttle': 3,
    'fuel': 3,
    'fuel_volume': 2,
    'odometer': 4,
    'trip': 4,
    'ignitionLevel': 0,
    'maxrpm': 0,
    'idlerpm': 0,
    'damage_mainEngine': 3,
    'damage_radiator': 3,
    'damage_oilpan': 3,
    'damage_turbo': 3,
}
