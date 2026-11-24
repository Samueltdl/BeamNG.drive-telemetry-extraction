import csv, time, os
from simulation import conectar_beamng, configurar_cenario
from telemetry import extrair_linha, arredondar_linha
import config

# Função de reabastecimento do veículo
def reload_fuel (vehicle):
    # Procura o tanque de combustível do carro e seta o volume para 15 Litros exatos
    # através de um comando LUA enviado enviado para o simulador
    vehicle.queue_lua_command("""
        for k, tank in pairs(energyStorage.getStorages()) do 
            if tank.type == 'fuelTank' then 
                tank:setRemainingVolume(15) 
            end 
        end
        """)

# Função principal
def main():
    # 1. SETUP INICIAL
    bng = conectar_beamng()
    scenario, vehicle, ROT_QUAT = configurar_cenario(bng)

    directory_name = f"dataset_{config.VEICULO_MODELO}"
    os.makedirs(directory_name, exist_ok=True)
    print(f"📂 Diretório de salvamento configurado: ./{directory_name}/")

    current_pull = 1 # Contador para o número de puxadas
    broken_engine = False # Booleano para identificar quando o motor quebrou e interromper o loop de puxadas

    # Ajustando o volume do tanque antes da primera puxada
    reload_fuel(vehicle)
    print("   ⛽ Ajustando volume de combustível no tanque para a primeira puxada (15 litros).")

    time.sleep(2) # Pausa antes da primeira puxada para garantir que o veículo e o cenário estejam totalmente carregados

    # 2. LOOP DE PUXADAS
    while not broken_engine:
        nome_arquivo = f'telemetria_puxada_{current_pull}.csv'
        path = os.path.join(directory_name, nome_arquivo)
        
        print(f"\n==========================================")
        print(f"🏁 INICIANDO PUXADA {current_pull}")
        print(f"==========================================")

        # Se não for a primeira puxada, reseta a física e o cenário
        if current_pull > 1:
            print("⏪ Teletransportando o carro para a largada (MANTENDO CONDIÇÕES FÍSICAS)...")
            # Teletranspotando o veículo de volta para a largada, porém mantendo as condições físicas e de desgaste provocadas pela puxada
            vehicle.teleport(pos=config.POSICAO_LARGADA, rot_quat=ROT_QUAT, reset=False)

            reload_fuel(vehicle) # Reabastecendo o veículo
            print("   ⛽ Reabastecimento rápido concluído (15 Litros).")

            time.sleep(1.5) # Pausa para a suspensão do carro assentar no chão
            
        print("🔥 LARGADA! Acelerador em 100%...")

        # Inicia a gravação
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=config.COLUNAS)
            writer.writeheader()
            
            estado_corrida = 'acelerando' # 'acelerando' ou 'freando'
            odometer_inicial = None # Será definido na primeira iteração do loop

            # Arranca e vira o volante reto (0.0)
            vehicle.control(throttle=1.0, steering=0.0, brake=0.0)

            for step in range(config.MAX_STEPS): # Roda o número de puxadas definidas no arquivo config.py
                bng.step(1) # Avança a simulação em 1 passo (aprox. 0.05s a 20Hz)

                # Comando lua para acessar diretamente variáveis que não estão disponibilizadas na BeamNgpy
                comando_lua = """
                if powertrain.getDevice("mainEngine") then
                    local thermals = powertrain.getDevice("mainEngine").thermals
                    electrics.values.exhaustTemperature = thermals.exhaustTemperature or 0
                    electrics.values.engineBlockTemperature = thermals.engineBlockTemperature or 0
                    electrics.values.oilLubricationCoef = thermals.oilLubricationCoef or 1
                    electrics.values.oilStarvingZ = thermals.oilStarvingSevernessZ or 0
                end
                """
                vehicle.queue_lua_command(comando_lua)

                vehicle.sensors.poll() # Atualiza os dados dos sensores do veículo
                
                e = vehicle.sensors['electrics']
                d = vehicle.sensors['damage']

                # --- GRAVAÇÃO DA TELEMETRIA ---
                tempo_segundos = round(step * 0.05, 3) # Transforma o step (tick) em segundos (assumindo ~0.05s (20Hz) por step no bng.step(1))
                linha = extrair_linha(tempo_segundos, e, d)
                linha = arredondar_linha(linha)
                writer.writerow(linha)

                # VERIFICAÇÃO DAS VARIÁVEIS
                odometer_atual = e.get('odometer', 0) or 0
                rpm_atual = e.get('rpm', 0) or 0
                vel_atual = (e.get('wheelspeed', 0) or 0) * 3.6
                motor_ligado = e.get('engineRunning', True)

                # Condição para monitorar se o motor quebrou
                if not motor_ligado:
                    print(f"   💥 FALHA CATASTRÓFICA DETECTADA! O motor quebrou na {current_pull}ª puxada.")
                    print(f"   🛑 Encerrando todos os testes imediatamente.")
                    vehicle.control(throttle=0.0, brake=1.0) # Pisa no freio por segurança
                    broken_engine = True # Altera o valor do booleano encerrando o loop
                    break # Quebra o loop da puxada atual (o loop mestre também precisa ser ajustado para parar)

                # Registra a posição zero na largada
                if odometer_inicial is None:
                    odometer_inicial = odometer_atual

                distancia_percorrida = odometer_atual - odometer_inicial # Calcula quantos metros o carro já percorreu
                
                # A lógica de frenagem é baseada no estado atual da corrida
                if estado_corrida == 'acelerando':

                    # Se o carro chegou na distância percorrida alvo, aciona os freios
                    if distancia_percorrida >= config.DISTANCIA_ALVO_METROS:
                        print(f"   🛑 Fim da pista! {distancia_percorrida}m percorridos. Acionando freios... (Vel: {vel_atual:.0f} km/h)")
                        vehicle.control(throttle=0.0, brake=0.50)
                        estado_corrida = 'freando'
                
                elif estado_corrida == 'freando':
                    if vel_atual < 1.0:
                        vehicle.control(throttle=0.0, brake=0.0)
                        print(f"   ✅ Carro parado. Encerrando coleta {current_pull}.")
                        time.sleep(1)
                        break 
                


        current_pull += 1 # Incrementa o contador de puxadas, caso o motor ainda não tenha quebrado

    print("\n🎉 AUTOMATIZAÇÃO CONCLUÍDA! Todos os CSVs foram gerados.\n")

if __name__ == '__main__':
    main()
