import math
from beamngpy import BeamNGpy, Scenario, Vehicle
from beamngpy.sensors import Electrics, Damage
from config import POSICAO_LARGADA, ANGULO_GRAUS, VEICULO_MODELO, VEICULO_CONFIG

# Conecta ao BeamNGpy, tentando se conectar a uma instância já aberta ou iniciando uma nova
def conectar_beamng():
    bng = BeamNGpy('localhost', 25252, home='D:\\SteamLibrary\\steamapps\\common\\BeamNG.drive')
    try:
        print("\n🔌 Tentando conectar ao BeamNG.drive já aberto...")
        bng.open(launch=False) 
        print("\n✅ Conectado com sucesso à instância ativa!")
    except Exception:
        print("\n❌ Jogo fechado. Iniciando uma nova instância do zero...")
        bng.open(launch=True)
    return bng

# Configura o cenário e o veículo no BeamNGpy, incluindo posição, rotação e sensores
def configurar_cenario(bng):
    print("\n🛣️ Criando o cenário e veículo...")
    scenario = Scenario('west_coast_usa', 'arrancada')
    vehicle = Vehicle('carro_teste', model=VEICULO_MODELO, part_config=VEICULO_CONFIG)

    # Calcula Quaternion para posição e rotação do veículo com base no ângulo de largada
    eixo_z = math.sin(math.radians(ANGULO_GRAUS) / 2)
    eixo_w = math.cos(math.radians(ANGULO_GRAUS) / 2)
    ROT_QUAT= (0.0, 0.0, eixo_z, eixo_w) # Armazena rotação do veículo na pista para ser usada no teleporte de volta para a largada posteriormente

    scenario.add_vehicle(vehicle, pos=POSICAO_LARGADA, rot_quat=ROT_QUAT)

    print("📂 Carregando mapa...")
    scenario.make(bng)
    bng.scenario.load(scenario)
    bng.scenario.start()

    print("🔌 Configurando sensores do veículo...")
    electrics = Electrics() # Sensor para capturar dados elétricos do veículo
    damage = Damage() # Sensor para capturar dados de dano do veículo
    vehicle.sensors.attach('electrics', electrics)
    vehicle.sensors.attach('damage', damage)
    vehicle.ai.set_mode('disabled') # Desativa a IA para controle manual do veículo
    vehicle.set_shift_mode('arcade') # Define o câmbio como "arcade", que basicamente troca as marchas sozinho

    return scenario, vehicle, ROT_QUAT
