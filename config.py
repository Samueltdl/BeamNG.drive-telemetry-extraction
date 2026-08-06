# Coordenadas de Spawn
POSICAO_LARGADA = (-190.429, -158.714, 119.543) # Posição de largada do carro (x, y, z)
ANGULO_GRAUS = -125.534 # Ângulo de largada do carro (em graus, sentido anti-horário)

# Configurações da Puxada
NUM_PUXADAS = 3 # Número de puxadas por sessão
MAX_STEPS = 1500  # Limite de passos por puxada (aprox. 1 minuto a 25Hz)
ROTA_IDEAL_TROCA = 6500 # Limite de rotação para troca de marcha (RPM)
VELOCIDADE_FINAL_KMH = 110 # Velocidade final em km/h (aprox. 30m/s)

# COLUNAS DO CSV (organizadas por categoria)
COLUNAS = [
    'tempo',
    # Térmico / lubrificação
    'rpm', 'water_temperature', 'oil_temperature', 'oil', 'lowpressure',
    'engine_load', 'exhaust_flow', 'check_engine',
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
    'damage',
]

# Quantas casas decimais cada coluna deve ter
PRECISAO = {
    'rpm': 0,                    # inteiro é suficiente
    'water_temperature': 1,      # 1 casa já é mais que suficiente
    'oil_temperature': 1,
    'oil': 3,
    'lowpressure': 0,            # é booleano (0/1)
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
    'damage': 1,
}
