import csv, time
from simulation import conectar_beamng, configurar_cenario
from telemetry import extrair_linha, arredondar_linha
import config

def main():
    # 1. SETUP INICIAL
    bng = conectar_beamng()
    scenario, vehicle, ROT_QUAT = configurar_cenario(bng)

    # 2. LOOP DE PUXADAS
    for puxada_atual in range(1, config.NUM_PUXADAS + 1):
        nome_arquivo = f'telemetria_puxada_{puxada_atual}.csv'
        
        print(f"\n==========================================")
        print(f"🏁 INICIANDO PUXADA {puxada_atual} DE {config.NUM_PUXADAS}")
        print(f"==========================================")

        # Se não for a primeira puxada, reseta a física e o cenário
        if puxada_atual > 1:
            print("⏪ Teletransportando o carro para a largada (MANTENDO CONDIÇÕES FÍSICAS)...")
            # Teletranspotando o veículo de volta para a largada, porém mantendo as condições físicas e de desgaste provocadas pela puxada
            vehicle.teleport(pos=config.POSICAO_LARGADA, rot_quat=ROT_QUAT, reset=False)
            time.sleep(2) # Pausa para a suspensão do carro assentar no chão
            
        print("🔥 LARGADA! Acelerador em 100%...")

        # Inicia a gravação
        with open(nome_arquivo, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=config.COLUNAS)
            writer.writeheader()
            
            marcha_atual = 2 # No BeamNG.drive, a marcha 1 é referente ao neutro, por isso a 1ª marcha real é a 2
            estado_corrida = 'acelerando' # 'acelerando' ou 'freando'
            odometer_inicial = None # Será definido na primeira iteração do loop

            # Arranca, vira o volante reto (0.0) e engata a 1ª marcha real (marcha 2 no BeamNG.drive)
            vehicle.control(throttle=1.0, steering=0.0, brake=0.0, gear=marcha_atual)

            for step in range(config.MAX_STEPS): # Roda o número de puxadas definidas no arquivo config.py
                bng.step(1) # Avança a simulação em 1 passo (aprox. 0.05s a 20Hz)
                vehicle.sensors.poll() # Atualiza os dados dos sensores do veículo
                
                e = vehicle.sensors['electrics']
                d = vehicle.sensors['damage']

                odometer_atual = e.get('odometer', 0) or 0
                rpm_atual = e.get('rpm', 0) or 0
                vel_atual = (e.get('wheelspeed', 0) or 0) * 3.6
                motor_ligado = e.get('engineRunning', True)

                if not motor_ligado:
                    print(f"   💥 FALHA CATASTRÓFICA DETECTADA! O motor quebrou na {puxada_atual}ª puxada.")
                    print(f"   🛑 Encerrando todos os testes imediatamente.")
                    vehicle.control(throttle=0.0, brake=1.0) # Pisa no freio por segurança
                    break # Quebra o loop da puxada atual (o loop mestre também precisa ser ajustado para parar)

                # Registra a posição zero na largada
                if odometer_inicial is None:
                    odometer_inicial = odometer_atual

                distancia_percorrida = odometer_atual - odometer_inicial # Calcula quantos metros o carro já percorreu
                
                # A lógica de troca de marchas e frenagem é baseada no estado atual da corrida
                # Essa lógica de troca de machas não está funcionando bem, precisa ser arrumada mais adiante
                if estado_corrida == 'acelerando':
                    if rpm_atual >= config.ROTA_IDEAL_TROCA: 
                        marcha_atual += 1
                        vehicle.control(gear=marcha_atual)
                        print(f"   [SHIFT] Marcha {marcha_atual} engatada! (RPM: {rpm_atual:.0f})")

                    # Se o carro chegou na distância percorrida alvo, aciona os freios
                    if distancia_percorrida >= config.DISTANCIA_ALVO_METROS:
                        print(f"   🛑 Fim da pista! {distancia_percorrida}m percorridos. Acionando freios... (Vel: {vel_atual:.0f} km/h)")
                        vehicle.control(throttle=0.0, brake=1.0, gear=2)
                        estado_corrida = 'freando'
                
                elif estado_corrida == 'freando':
                    if vel_atual < 2.0:
                        print(f"   ✅ Carro parado. Encerrando coleta {puxada_atual}.")
                        break 
                
                # --- GRAVAÇÃO DA TELEMETRIA ---
                tempo_segundos = round(step * 0.05, 3) # Transforma o step (tick) em segundos (assumindo ~0.05s (20Hz) por step no bng.step(1))
                linha = extrair_linha(tempo_segundos, e, d)
                linha = arredondar_linha(linha)
                writer.writerow(linha)

    print("\n🎉 AUTOMATIZAÇÃO CONCLUÍDA! Todos os CSVs foram gerados.\n")

if __name__ == '__main__':
    main()
