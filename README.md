# Extração e análise de telemetria do BeamNG.drive

Projeto em Python para coletar telemetria de veículos no BeamNG.drive e analisar sinais associados ao desgaste e à falha do motor. A coleta é automatizada com BeamNGpy; a análise usa um autoencoder para comparar cada passada com uma referência inicial do motor.

O repositório contém os scripts e conjuntos de dados experimentais já coletados. Os alertas e a vida útil restante (RUL) produzidos pela análise são estimativas heurísticas do código atual, ainda não validadas para outros veículos ou condições.

## Estrutura do repositório

```text
.
├── requirements.txt
├── data/
│   ├── dataset_barstow_quebra_por_torque/
│   ├── dataset_covet_quebra_por_temperatura/
│   └── dataset_covet_quebra_por_torque/
├── failure_prognostics/
│   ├── config.py          # dataset, sensores, janela e baseline
│   ├── main.py            # orquestra treinamento e prognóstico
│   ├── data_loader.py     # leitura, filtragem e janelamento dos CSVs
│   ├── autoencoder.py     # arquitetura do autoencoder
│   └── prognostics.py     # métricas, status e estimativa de RUL
└── telemetry_extraction/
    ├── config.py          # veículo, pista, distância e colunas
    ├── main.py            # coleta automatizada das passadas
    ├── simulation.py      # conexão, cenário, veículo e sensores
    ├── telemetry.py       # extração e arredondamento dos sinais
    └── plot_graphic.py    # gráficos de uma passada
```

Os datasets atuais contêm 4 passadas de Barstow por torque, 4 de Covet por torque e 41 de Covet por temperatura. Cada conjunto usa arquivos `telemetria_puxada_N.csv`; alguns também contêm gráficos PNG na pasta `gráficos`.

## Fluxo do projeto

1. O coletor conecta ao simulador, cria um cenário em `west_coast_usa` e posiciona o veículo configurado.
2. Em cada passada, aplica acelerador total, registra sensores em passos de aproximadamente `0,05 s`, freia após a distância configurada e reabastece o tanque.
3. O veículo é reposicionado sem reiniciar a física, preservando o desgaste acumulado. A coleta termina quando `engineRunning` indica que o motor parou.
4. O analisador ordena os CSVs por número de passada, filtra trechos com acelerador acima de 90%, normaliza os sensores e forma janelas temporais.
5. O autoencoder é treinado com as passadas definidas como saudáveis. O erro médio de reconstrução (MSE) é agregado por passada e usado para classificar o estado do motor e estimar RUL.

## Pré-requisitos

- Windows 64-bit com BeamNG.drive instalado. A coleta pode depender de conteúdo ou mods locais, incluindo a configuração de veículo selecionada em `telemetry_extraction/config.py`.
- Python 3 de 64 bits. Python 3.11 é uma opção prática para começar; confirme a compatibilidade com as versões instaladas das bibliotecas.
- Dependências Python listadas em `requirements.txt` (BeamNGpy, Keras, TensorFlow, NumPy, Pandas, scikit-learn e Matplotlib).

O caminho do simulador está atualmente definido em `telemetry_extraction/simulation.py` como `D:\SteamLibrary\steamapps\common\BeamNG.drive`; ajuste `home` para a instalação local. A conexão usa `localhost:25252`. Para conectar a uma instância já aberta, o servidor/API do BeamNG precisa estar acessível nessa porta. A documentação oficial do BeamNGpy é centrada no BeamNG.tech; este projeto o usa com BeamNG.drive, então confira a compatibilidade entre a versão do simulador e da biblioteca antes de trocá-las.

## Instalação local (PowerShell)

Execute a partir da raiz do repositório:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Se `py -3.11` não estiver disponível, instale uma versão compatível do Python e crie o ambiente com `python -m venv .venv`. No Prompt de Comando, ative-o com `.\.venv\Scripts\activate.bat`; em Linux/macOS, use `source .venv/bin/activate`.

`requirements.txt` lista os pacotes usados pelo coletor, pelo analisador e pelos gráficos, sem fixar versões. Instalações feitas em momentos diferentes podem resolver versões distintas; Python 3.11 é a versão sugerida para começar. O fluxo atual pode rodar com TensorFlow em CPU; não é necessário configurar GPU. No Windows nativo, as versões recentes do TensorFlow não oferecem suporte oficial a GPU. Consulte a [documentação de instalação do TensorFlow](https://www.tensorflow.org/install/pip).

## Coletar novas passadas

Antes da coleta, revise em `telemetry_extraction/config.py`:

- `VEICULO_MODELO` e `VEICULO_CONFIG`: modelo e configuração de peças;
- `POSICAO_LARGADA` e `ANGULO_GRAUS`: posição e orientação iniciais;
- `MAX_STEPS`: limite de passos por passada;
- `DISTANCIA_ALVO_METROS`: distância antes do início da frenagem.

Revise também o caminho `home` e a porta em `telemetry_extraction/simulation.py`. Rode da raiz:

```powershell
python .\telemetry_extraction\main.py
```

O programa tenta conectar a uma instância existente e, se não conseguir, tenta iniciar o simulador. **Na versão atual, os CSVs são gravados em `dataset_<VEICULO_MODELO>` relativo ao diretório de execução**, portanto o comando acima cria `dataset_barstow/` na raiz; o coletor ainda não direciona automaticamente a saída para `data/`.

O contador começa em 1 a cada execução e os arquivos são abertos em modo de escrita. Se a pasta de saída já tiver arquivos com os mesmos nomes, eles serão sobrescritos. Copie ou renomeie os dados anteriores antes de repetir uma coleta que precise preservá-los.

## Analisar um conjunto de dados

O dataset padrão está definido em `failure_prognostics/config.py` como `./data/dataset_covet_quebra_por_torque`. Execute o comando a partir da raiz para que esse caminho relativo seja resolvido corretamente:

```powershell
python .\failure_prognostics\main.py
```

Para usar outro conjunto, altere `CAMINHO_DATASET` em `failure_prognostics/config.py`. Nesse arquivo também ficam `COLUNAS_SENSORES`, `TAMANHO_JANELA` (padrão 20) e `PASSADAS_SAUDAVEIS` (padrão `[1]`). O `main.py` treina por 50 épocas, com lote 32, e imprime um relatório por passada; não salva o modelo ou o relatório em arquivo.

O analisador seleciona trechos de alta carga e ignora amostras em que `engineRunning` indica que o motor está parado. O modelo usa 10 sinais de rotação, carga, velocidade, temperaturas e turbo. A classificação e o RUL usam MSE, limiares e uma tendência linear entre passadas; interprete-os como estimativas experimentais.

## Gerar gráficos

`telemetry_extraction/plot_graphic.py` mostra RPM/velocidade, temperaturas, acelerador/carga e pressão do turbo. Por padrão, lê a passada 41 do conjunto Covet por temperatura em `data/`. O caminho é resolvido a partir da localização do script, então não depende do diretório atual:

```powershell
python .\telemetry_extraction\plot_graphic.py
```

## Formato dos dados

Cada linha representa uma amostra. `tempo` é calculado como `passo × 0,05`. As demais colunas incluem sinais térmicos, rotação e carga do motor, turbo, transmissão, velocidade, aceleração, acelerador, combustível, estado do motor e campos de dano.

O coletor atual define 47 colunas em `telemetry_extraction/config.py`. Os CSVs existentes têm 49, incluindo `oilLubricationCoef` e `oilStarvingSevernessZ`, que não fazem parte da configuração atual de exportação. O autoencoder não usa essas duas colunas extras.

## Dependências e referências

- [Documentação do BeamNGpy](https://documentation.beamng.com/api/beamngpy/v1.33/readme.html) e [matriz de compatibilidade](https://github.com/BeamNG/BeamNGpy/blob/master/COMPATIBILITY.md)
- [Instalação do TensorFlow](https://www.tensorflow.org/install/pip)
- [Instalação do scikit-learn](https://scikit-learn.org/stable/install.html)

## Testes

O repositório não contém atualmente uma suíte de testes automatizados. A coleta exige uma instalação funcional do simulador; a análise e os gráficos dependem de CSVs nos caminhos configurados.
