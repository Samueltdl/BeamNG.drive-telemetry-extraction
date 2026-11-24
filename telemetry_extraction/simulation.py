import math
from beamngpy import BeamNGpy, Scenario, Vehicle
from beamngpy.sensors import Electrics, Damage
from config import POSICAO_LARGADA, ANGULO_GRAUS, VEICULO_MODELO, VEICULO_CONFIG

MAPA_CENARIO = 'west_coast_usa'
NOME_CENARIO = 'arrancada'

# Conecta ao BeamNGpy, tentando se conectar a uma instância já aberta ou iniciando uma nova
def conectar_beamng():
    bng = BeamNGpy('localhost', 25252, home='C:\\Program Files (x86)\\Steam\\steamapps\\content\\app_284160\\depot_284161')
    try:
        print("\n🔌 Tentando conectar ao BeamNG.drive já aberto...")
        bng.open(launch=False) 
        print("\n✅ Conectado com sucesso à instância ativa!")
    except Exception:
        print("\n❌ Jogo fechado. Iniciando uma nova instância do zero...")
        bng.open(launch=True)
    return bng

# Verifica se o mapa desejado já está carregado na instância ativa
def cenario_ja_carregado(bng, mapa_esperado):
    try:
        cenario_atual = bng.scenario.get_current(connect=False)
        if cenario_atual and cenario_atual.level and (mapa_esperado in str(cenario_atual.level).lower()):
            return cenario_atual
    except Exception:
        pass
    return None

# Configura o cenário (se ainda não estiver carregado) e o veículo no BeamNGpy
def configurar_cenario(bng):
    # Calcula Quaternion para posição e rotação do veículo com base no ângulo de largada
    eixo_z = math.sin(math.radians(ANGULO_GRAUS) / 2)
    eixo_w = math.cos(math.radians(ANGULO_GRAUS) / 2)
    ROT_QUAT = (0.0, 0.0, eixo_z, eixo_w) # Armazena rotação do veículo na pista para ser usada no teleporte de volta para a largada posteriormente

    vehicle = Vehicle('carro_teste', model=VEICULO_MODELO, part_config=VEICULO_CONFIG)
    scenario = cenario_ja_carregado(bng, MAPA_CENARIO)

    if scenario is not None:
        print(f"\n⚡ Mapa '{MAPA_CENARIO}' já está carregado! Pulando carregamento de cenário...")

        # Remove veículos anteriores para evitar colisão na linha de largada
        veiculos_ativos = bng.vehicles.get_current()
        for v_antigo in veiculos_ativos.values():
            print(f"🧹 Removendo veículo anterior ({v_antigo.vid})...")
            bng.vehicles.despawn(v_antigo)

        # Faz o spawn apenas do novo veículo diretamente na coordenada de largada
        print(f"🚗 Inserindo novo veículo ({VEICULO_MODELO}) na pista...")
        bng.vehicles.spawn(vehicle, pos=POSICAO_LARGADA, rot_quat=ROT_QUAT)

        if not vehicle.is_connected():
            vehicle.connect(bng)

        bng.vehicles.switch(vehicle)
        bng.control.resume()  # Garante que a física não ficou pausada do bng.step() anterior
    else:
        print(f"\n🛣️ Criando o cenário '{MAPA_CENARIO}' e veículo ({VEICULO_MODELO})...")
        scenario = Scenario(MAPA_CENARIO, NOME_CENARIO)
        scenario.add_vehicle(vehicle, pos=POSICAO_LARGADA, rot_quat=ROT_QUAT)

        print("📂 Carregando mapa pela primeira vez...")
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
