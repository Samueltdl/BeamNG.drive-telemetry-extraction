# Coleta Automatizada de Telemetria no BeamNG.tech e Diagnóstico/Prognóstico de Falhas de Motor via Machine Learning

Pipeline experimental completo em Python dividido em dois módulos integrados para engenharia de confiabilidade automotiva e manutenção preditiva (*Prognostics and Health Management* — PHM):

1. **Coleta Automatizada de Telemetria (`telemetry_extraction/` + `vehicles/`)**: Orquestra ensaios destrutivos repetitivos de arrancada (*drag racing*, 201 m) no simulador físico **BeamNG.tech / BeamNG.drive** via **BeamNGpy** e injeção de comandos **Lua** em tempo real (20 Hz). Preserva integralmente o acúmulo térmico e a fadiga mecânica entre puxadas consecutivas até o colapso catastrófico do motor.
2. **Diagnóstico e Prognóstico de Falhas com Machine Learning (`failure_prognostics/`)**: Pipeline não-supervisionado e estritamente causal baseado em um **Autoencoder Denso Simétrico** treinado sob política *Self-Baseline*. Realiza detecção precoce de anomalias, análise de **Causa Raiz** por decomposição do erro nos sensores, classificação operacional em **6 estados**, projeção de **Vida Útil Restante (RUL)** calibrada com validação cruzada *Leave-One-Vehicle-Out* (LOVO) e confronto quantitativo direto contra o sistema de diagnóstico original da ECU (`check_engine`).

O repositório inclui ainda um módulo de **Auditoria Física e Volumétrica (`audit/`)**, as configurações customizadas de peças dos veículos (`vehicles/`), os **datasets completos já coletados (`data/`)** e os **resultados e gráficos consolidados em 300 DPI (`failure_prognostics/resultados_experimento/`)**.

---

## Sumário

- [Visão Geral da Arquitetura](#visão-geral-da-arquitetura)
- [Estrutura do Repositório](#estrutura-do-repositório)
- [Matriz Experimental e Conjuntos de Dados](#matriz-experimental-e-conjuntos-de-dados)
- [Módulo 1: Coleta Automatizada de Telemetria (`telemetry_extraction/`)](#módulo-1-coleta-automatizada-de-telemetria-telemetry_extraction)
- [Módulo Auxiliar: Auditoria Física dos Datasets (`audit/`)](#módulo-auxiliar-auditoria-física-dos-datasets-audit)
- [Módulo 2: Diagnóstico e Prognóstico via Machine Learning (`failure_prognostics/`)](#módulo-2-diagnóstico-e-prognóstico-via-machine-learning-failure_prognostics)
- [Resultados Experimentais Consolidados](#resultados-experimentais-consolidados)
- [Pré-requisitos e Instalação](#pré-requisitos-e-instalação)
- [Guia de Execução](#guia-de-execução)
- [Referências](#referências)

---

## Visão Geral da Arquitetura

```mermaid
flowchart LR
    subgraph M1["Módulo 1: Coleta Automatizada (BeamNG.tech)"]
        A["Configuração do Veículo (.pc)<br/>Térmico vs. Excesso de Torque"] --> B["Simulação BeamNGpy + Lua<br/>Arrancadas de 201 m a 20 Hz"]
        B -->|"Teleporte sem reset físico<br/>+ Reabastecimento 15 L"| B
        B -->|"Até engineRunning == False"| C["Arquivos CSV Brutos<br/>(47 variáveis por amostra)"]
    end

    subgraph AU["Auditoria Física"]
        C --> D["Varredura Exploratória<br/>Curvas P-F e Integridade"]
    end

    subgraph M2["Módulo 2: Machine Learning (Diagnóstico e Prognóstico)"]
        C --> E["ETL Causal + Filtro WOT<br/>(throttle >= 0.90, 10 sensores)"]
        E --> F["MinMaxScaler (Self-Baseline)<br/>+ Janelas Deslizantes (W = 20)"]
        F --> G["Autoencoder Denso Simétrico<br/>(200 → 128 → 64 → 16 → 64 → 128 → 200)"]
        G --> H["Limiar Estatístico (μ + 3σ)<br/>+ Causa Raiz por Sensor"]
        H --> I["Árvore Causal de 6 Estados<br/>+ RUL (Calibração LOVO)"]
        I --> J["Validação Quantitativa<br/>Autoencoder vs. ECU Nativa"]
    end
```

---

## Estrutura do Repositório

```text
.
├── requirements.txt                         # Dependências Python do projeto
├── README.md                                # Documentação completa do projeto
│
├── telemetry_extraction/                    # MÓDULO 1: Coleta automatizada no simulador
│   ├── config.py                            # Modelo, arquivo .pc, coordenadas, distância e 47 colunas
│   ├── simulation.py                        # Conexão BeamNGpy, gestão de cenário/mapa e sensores
│   ├── main.py                              # Loop de arrancadas, injeção Lua, teleporte e parada na quebra
│   ├── telemetry.py                         # Extração segura de sensores/danos e arredondamento numérico
│   └── plot_graphic.py                      # Inspeção visual rápida de uma passada individual (3 painéis)
│
├── vehicles/                                # Configurações customizadas de peças (.pc) para indução de falha
│   ├── bolide/                              # Civetta Bolide (térmico e torque)
│   ├── covet/                               # Ibishu Covet (térmico)
│   ├── etki/                                # ETK I-Series (térmico e torque)
│   └── sunburst2/                           # Hirochi Sunburst (térmico e torque)
│
├── data/                                    # Conjuntos de dados experimentais coletados (telemetria_puxada_N.csv)
│   ├── dataset_covet_temperatura/           # 40 passadas — Ibishu Covet (Degradação Térmica)
│   ├── dataset_covet_torque/                # 4 passadas  — Ibishu Covet (Excesso de Torque)
│   ├── dataset_etki_temperatura/            # 72 passadas — ETK I-Series (Degradação Térmica)
│   ├── dataset_etki_torque/                 # 4 passadas  — ETK I-Series (Excesso de Torque)
│   ├── dataset_bolide_temperatura/          # 40 passadas — Civetta Bolide (Degradação Térmica)
│   ├── dataset_bolide_temperatura_2/        # 49 passadas — Civetta Bolide (Coleta térmica complementar)
│   ├── dataset_bolide_torque/               # 5 passadas  — Civetta Bolide (Excesso de Torque)
│   ├── dataset_sunburst_temperatura/        # 44 passadas — Hirochi Sunburst (Degradação Térmica)
│   └── dataset_sunburst_torque/             # 12 passadas — Hirochi Sunburst (Excesso de Torque)
│
├── audit/                                   # MÓDULO AUXILIAR: Auditoria física e exploratória dos datasets
│   ├── varredura_datasets.py                # Validação de volumetria, sensores, combustível e marcos de falha
│   ├── audit_graphics.py                    # Geração das curvas P-F térmicas brutas e contraste entre protocolos
│   ├── resumo_geral_secao.csv               # Tabela consolidada de volumetria e auditoria das 8 baterias
│   ├── resumo_por_passada.csv               # Estatísticas físicas máximas/médias por passada
│   ├── fig_curva_pf_termica.png             # Evolução térmica bruta nos 4 veículos
│   └── fig_contraste_protocolos.png         # Comparativo físico: falha térmica lenta vs. sobrecarga rápida
│
└── failure_prognostics/                     # MÓDULO 2: Diagnóstico e prognóstico de falhas com Machine Learning
    ├── config.py                            # Hiperparâmetros globais, 10 sensores, Self-Baseline e 8 cenários
    ├── data_loader.py                       # Ingestão ordenada, auditoria bruta, filtro WOT, MinMax e janelamento
    ├── autoencoder.py                       # Sementes determinísticas, arquitetura simétrica e EarlyStopping
    ├── prognostics.py                       # MSE global/por sensor, limiar μ+3σ, causa raiz, 6 estados e RUL causal
    ├── metrics.py                           # Gabarito físico, matriz de confusão, Go/No-Go, MAE de RUL e IA vs. ECU
    ├── main.py                              # Orquestrador em lote dos 8 cenários com calibração cruzada LOVO
    ├── mse_graphics.py                      # Gráficos de curvas MSE (semáforo) e heatmap de causa raiz
    ├── rul_graphics.py                      # Gráficos de evolução dos 6 estados (Go/No-Go) e convergência de RUL
    ├── ia_vs_ecu_graphics.py                # Painel comparativo global de F1-Score e Recall Gap (IA vs. ECU)
    └── resultados_experimento/              # Tabelas CSV exportadas e figuras científicas de alta resolução
```

---

## Matriz Experimental e Conjuntos de Dados

O experimento principal abrange **8 cenários controlados**, combinando **4 plataformas veiculares** de arquiteturas mecânicas e sistemas de tração distintos submetidas a **2 protocolos de falha**:

- **Protocolo 1 — Degradação Térmica (Falha Progressiva)**: Configurações com arrefecimento subdimensionado frente ao regime severo, gerando acúmulo gradual de calor ao longo de dezenas de arrancadas até a saturação do sensor de temperatura da água (`130,0 °C`), degradação lubrificante/estrutural e travamento termomecânico.
- **Protocolo 2 — Excesso de Torque (Falha Abrupta)**: Configurações com sobrealimentação elevada (`turboBoost` agressivo) sobre componentes internos originais e radiador de competição, provocando ruptura mecânica rápida por fadiga estrutural em poucas passadas enquanto a água permanece próxima à faixa nominal (`95 °C` a `116 °C`).

| Cenário (`id`) | Veículo | Arquitetura / Tração | Protocolo de Falha | Passadas (`k_quebra`) | Amostras Brutas (20 Hz) | Amostras WOT | Janelas (`W=20`) | Diretório em `data/` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `covet_termico` | Ibishu Covet | I4 Transv. / FWD | Degradação Térmica | 40 | 16.444 | 11.776 | 11.015 | `dataset_covet_temperatura` |
| `covet_torque` | Ibishu Covet | I4 Transv. / FWD | Excesso de Torque | 4 | 969 | 679 | 602 | `dataset_covet_torque` |
| `etki_termico` | ETK I-Series | I6 Long. / RWD | Degradação Térmica | 72 | 30.581 | 21.505 | 20.136 | `dataset_etki_temperatura` |
| `etki_torque` | ETK I-Series | I6 Long. / RWD | Excesso de Torque | 4 | 1.408 | 963 | 886 | `dataset_etki_torque` |
| `bolide_termico` | Civetta Bolide | V8 Central / RWD | Degradação Térmica | 40 | 14.670 | 7.714 | 6.953 | `dataset_bolide_temperatura` |
| `bolide_torque` | Civetta Bolide | V8 Central / RWD | Excesso de Torque | 5 | 1.610 | 884 | 788 | `dataset_bolide_torque` |
| `sunburst_termico` | Hirochi Sunburst | Boxer-4 / AWD | Degradação Térmica | 44 | 15.492 | 10.419 | 9.583 | `dataset_sunburst_temperatura` |
| `sunburst_torque` | Hirochi Sunburst | Boxer-4 / AWD | Excesso de Torque | 12 | 3.774 | 2.426 | 2.197 | `dataset_sunburst_torque` |
| **Total Consolidado** | **4 veículos** | **FWD / RWD / AWD** | **8 baterias oficiais** | **221** | **84.948** | **56.366** | **52.160** | — |

---

## Módulo 1: Coleta Automatizada de Telemetria (`telemetry_extraction/`)

O coletor automatiza ensaios de arrancada no mapa `west_coast_usa` conectando-se à API do **BeamNG.tech / BeamNG.drive** na porta `25252`.

### Dinâmica do Ensaio Automatizado

1. **Conexão e Reaproveitamento Inteligente de Cenário (`simulation.py`)**:
   - Tenta acoplar-se a uma instância já aberta do simulador (`launch=False`); se fechada, inicia uma nova instância automaticamente (`launch=True`).
   - Verifica se o mapa `west_coast_usa` já está carregado em memória. Caso positivo, remove veículos anteriores (`despawn`) e posiciona o novo veículo diretamente na linha de largada sem recarregar o mapa.
   - Anexa os sensores `Electrics` e `Damage`, desabilita a IA nativa de direção e define o câmbio no modo `arcade` para trocas de marcha consistentes.
2. **Controle de Massa e Injeção Lua em Tempo Real (`main.py`)**:
   - Antes de cada largada, um comando Lua ajusta cada tanque de combustível (`fuelTank`) para exatos **15 litros** (resultando em 15 L nos carros de tanque único e 30 L no Civetta Bolide, que possui dois tanques laterais), eliminando variações de massa entre puxadas.
   - A simulação avança de forma síncrona passo a passo (`bng.step(1)`, `Δt ≈ 0,05 s` / 20 Hz) com acelerador cravado em 100% (`throttle=1.0`) e direção reta (`steering=0.0`).
   - Em cada passo, um script Lua lê variáveis internas da árvore termodinâmica do motor (`powertrain.getDevice("mainEngine").thermals`), expondo `exhaustTemperature` e `engineBlockTemperature` diretamente para coleta via `Electrics`.
3. **Frenagem por Hodômetro e Preservação do Desgaste**:
   - Ao percorrer `DISTANCIA_ALVO_METROS` (`201 m`), o coletor zera o acelerador e aciona frenagem controlada (`brake=0.50`) até a imobilização do veículo (`velocidade < 1,0 km/h`).
   - Para a puxada seguinte, o carro é teletransportado de volta à largada com **`reset=False`**, preservando todo o histórico térmico e o dano estrutural acumulado no motor.
   - O loop encerra-se automaticamente no instante em que `engineRunning` torna-se `False` (quebra catastrófica), acionando freio máximo e fechando o último CSV.

### Variáveis Exportadas (47 Colunas por CSV)

Cada arquivo `telemetria_puxada_N.csv` registra 47 variáveis arredondadas segundo `PRECISAO` em `telemetry_extraction/config.py`:

- **Base Temporal (1)**: `tempo` (`passo × 0,05 s`).
- **Térmico, Lubrificação e Motor (10)**: `rpm`, `radiator_fan_spin`, `water_temperature`, `oil_temperature`, `oil`, `engine_load`, `exhaust_flow`, `check_engine`, `exhaustTemperature`, `engineBlockTemperature`.
- **Turbocompressor (5)**: `turboBoost`, `turboBoostMax`, `turboRPM`, `turboSpin`, `turboRpmRatio`.
- **Embreagem e Transmissão (9)**: `clutch`, `clutch_ratio`, `lockupClutchRatio`, `clutch_input`, `driveshaft`, `gear`, `gear_index`, `gearModeIndex`, `is_shifting`.
- **Dinâmica, Controles e Estado Operacional (18)**: `wheelspeed`, `avg_wheel_av`, `accXSmooth`, `accYSmooth`, `accZSmooth`, `throttle`, `throttle_input`, `engine_throttle`, `fuel`, `fuel_volume`, `odometer`, `trip`, `ignition`, `ignitionLevel`, `engineRunning`, `running`, `maxrpm`, `idlerpm`.
- **Rótulos Físicos de Dano (`deform_group_damage`) (4)**: `damage_mainEngine`, `damage_radiator`, `damage_oilpan`, `damage_turbo`.

---

## Módulo Auxiliar: Auditoria Física dos Datasets (`audit/`)

Antes da modelagem por aprendizado de máquina, os scripts em `audit/` verificam a integridade física e estatística das 8 baterias:

- **`varredura_datasets.py`**: Inspeciona todos os CSVs cronologicamente, contabiliza amostras brutas (20 Hz), amostras em plena carga (`throttle >= 0.90`) e janelas válidas (`W = 20`), audita o volume inicial de combustível, identifica a passada exata de quebra (`k_quebra`) e o primeiro acionamento de `check_engine` (`k_ecu`), além de detectar eventuais sensores ausentes, nulos ou constantes.
- **`audit_graphics.py`**: Gera em 300 DPI as curvas P-F termodinâmicas brutas dos 4 veículos e o gráfico comparativo entre os picos de temperatura de óleo e pressão de turbo nos protocolos térmico e de torque.

---

## Módulo 2: Diagnóstico e Prognóstico via Machine Learning (`failure_prognostics/`)

O módulo de IA opera de maneira **100% não-supervisionada no treinamento** e **estritamente causal na inferência** (ao avaliar a passada $k$, o sistema acessa exclusivamente informações das passadas $1 \dots k$, sem *lookahead bias*).

### 1. Pré-processamento, Filtro WOT e Política *Self-Baseline* (`data_loader.py` e `config.py`)

- **Auditoria Bruta Preservada**: Antes de qualquer filtragem, cada passada tem seus indicadores físicos máximos e sinais lógicos (`check_engine` e `motor_quebrou`) registrados em `df_auditoria`, garantindo que falhas abruptas com poucas amostras nunca desapareçam do relatório final.
- **Filtro de Plena Carga (WOT)**: Seleciona apenas amostras sob solicitação máxima (`throttle >= 0.90`) e com motor em funcionamento (`engineRunning == True`), isolando o regime dinâmico de interesse e descartando fases de frenagem ou marcha lenta.
- **Vetor Multivariado (10 Sensores)**:
  `rpm`, `engine_load`, `exhaust_flow`, `wheelspeed`, `water_temperature`, `oil_temperature`, `exhaustTemperature`, `engineBlockTemperature`, `turboBoost`, `turboRPM`.
- **Política *Self-Baseline* e Normalização Sem Vazamento**:
  - Cenários térmicos treinam apenas com as passadas iniciais saudáveis `[1, 2, 3]`; cenários de excesso de torque treinam apenas com a passada `[1]`.
  - O `MinMaxScaler` é ajustado (`fit`) **somente nas passadas de baseline** do próprio veículo e aplicado (`transform`) às demais passadas.
- **Janelamento Deslizante Isolado**: Segmentação em janelas de `TAMANHO_JANELA = 20` passos (`1,0 s` a 20 Hz) geradas internamente por passada, formando tensores de entrada com formato `(N_janelas, 20, 10)`.

### 2. Arquitetura do Autoencoder e Reprodutibilidade (`autoencoder.py`)

- **Determinismo Estrito**: Limpeza de sessão Keras, fixação de sementes globais (`seed = 42` para Python, NumPy e Keras/TensorFlow) e ativação de `enable_op_determinism()`.
- **Topologia Densa Simétrica**:
  - **Entrada**: `(20, 10)` → `Flatten` (`200` dimensões)
  - **Encoder**: `Dense(128, ReLU)` → `Dense(64, ReLU)`
  - **Bottleneck (Espaço Latente)**: `Dense(16, ReLU)`
  - **Decoder**: `Dense(64, ReLU)` → `Dense(128, ReLU)`
  - **Saída**: `Dense(200, ativacao='sigmoid' | 'linear')` → `Reshape(20, 10)`
- **Treinamento**: Otimizador `Adam`, perda `MSE`, divisão determinística `90%` treino / `10%` validação (embaralhando janelas fechadas de 1,0 s) e `EarlyStopping` (`patience = 10`, `min_delta = 1e-5`, `restore_best_weights = True`, limite de `150` épocas).

### 3. Detecção de Anomalias, Causa Raiz e Prognóstico Causal (`prognostics.py` e `main.py`)

- **Limiar Estatístico Adaptativo**: Calculado exclusivamente sobre as janelas do baseline saudável pela regra paramétrica:

  $$\text{Limiar}_{\text{alerta}} = \mu_{\text{base}} + 3\sigma_{\text{base}}$$

- **Análise de Causa Raiz (Decomposição por Sensor)**: O erro quadrático médio é decomposto nos 10 sensores em cada passada, quantificando a contribuição percentual de cada canal e a fração atribuída ao subsistema térmico (`pct_erro_termico`).
- **Identificação Causal do Modo de Falha (Ponto P)**: No exato instante do primeiro rompimento do limiar de alerta, o algoritmo distingue automaticamente entre anomalia de perfil **`mecanico`** (salto abrupto $\ge 3\times$ o limiar com água $< 100\text{ }^\circ\text{C}$) e perfil **`termico`** (elevação gradual com água $\ge 100\text{ }^\circ\text{C}$ e dominância térmica $\ge 60\%$, ou saturação física da água em $130\text{ }^\circ\text{C}$).
- **Classificação em 6 Estados Operacionais**:
  1. `CALIBRANDO_TENDENCIA`: Passadas iniciais enquanto a janela móvel de regressão é preenchida.
  2. `SAUDAVEL`: Erro MSE abaixo do $\text{Limiar}_{\text{alerta}}$.
  3. `ANOMALIA_DETECTADA`: Rompimento do limiar estatístico (Ponto P da curva P-F).
  4. `DANO_PERMANENTE_130C`: Saturação física do líquido de arrefecimento ($\ge 130,0\text{ }^\circ\text{C}$).
  5. `RISCO_QUEBRA_IMINENTE`: Proximidade crítica do teto de colapso ou escalada severa pós-130 °C.
  6. `COLAPSO_CATASTROFICO`: Falha física consumada (`engineRunning == False`).
- **Estimativa de Vida Útil Restante (RUL) e Calibração LOVO**:
  - `RUL_Termico` (Estágio 1): Projeta por regressão linear móvel o número de passadas restantes até a água atingir `130,0 °C`.
  - `RUL_Colapso` (Estágio 2): Projeta por regressão linear móvel sobre o MSE as passadas restantes até o limiar de colapso. Para evitar vazamento de dados do veículo em teste, o fator multiplicador do teto de colapso é obtido por validação cruzada **Leave-One-Vehicle-Out (LOVO)** — utilizando a mediana da razão pico/limiar observada apenas nos **outros 3 veículos** da frota.

---

## Resultados Experimentais Consolidados

Os resultados abaixo correspondem à execução oficial com ativação `sigmoid` nos 8 cenários (`failure_prognostics/resultados_experimento/resumo_8_cenarios_sigmoid.csv` e `resumo_agregado_sigmoid.csv`), totalizando **221 passadas avaliadas** (18 passadas saudáveis e 203 passadas sob degradação ativa):

### Desempenho Agregado: Autoencoder vs. ECU Original (`check_engine`)

| Grupo Experimental | Cenários | TP (IA) | TN (IA) | FP (IA) | FN (IA) | Precisão (IA) | Recall Macro (IA) | F1 Macro (IA) | F1 Macro (ECU) | Antecipação Média IA (`Δk`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Degradação Térmica** | 4 | 179 | 14 | 0 | 3 | 100,0% | 98,02% | **0,9900** | 0,0132 | **43,75 passadas** (88,6%) |
| **Excesso de Torque** | 4 | 21 | 4 | 0 | 0 | 100,0% | 100,00% | **1,0000** | 0,3917 | **4,25 passadas** (60,8%) |
| **Consolidado Global** | **8** | **200** | **18** | **0** | **3** | **100,0%** | **99,01%** | **0,9950** | **0,2024** | **24,00 passadas** |

### Destaques Diagnósticos e de Prognóstico (*Go/No-Go*)

- **Zero Falsos Alarmes por Passada (`0 FP`)**: O modelo classificou corretamente todas as 18 passadas saudáveis (`100%` de precisão em todos os 8 cenários).
- **Superação do *Recall Gap* da ECU**: Das 203 passadas em degradação real, o Autoencoder detectou **200 passadas (`98,5%`)**, apresentando apenas 3 falsos negativos (atraso pontual de 1 passada no início da deriva térmica). Em contraste, a luz `check_engine` da ECU original omitiu **199 das 203 passadas (`98,0%` de omissão)**, acionando apenas na própria passada da quebra em 5 cenários (`Δk_ecu = 0`) e jamais acionando em 3 cenários térmicos.
- **Horizonte *Go/No-Go* Validado em 100% da Frota**: Todos os 8 cenários emitiram alerta preventivo antes da ruptura (`Δk_ia >= 2`), proporcionando margem real de parada nos boxes tanto em falhas térmicas lentas (`35` a `67` passadas de antecedência) quanto em sobrecargas bruscas de torque (`2` a `10` passadas de antecedência).
- **Coerência Física na Causa Raiz**: A decomposição do MSE apontou sensores termodinâmicos internos (`engineBlockTemperature` e `oil_temperature`) no topo das anomalias térmicas (acima de 96% da energia do erro somada com `water_temperature`), enquanto nos cenários de torque capturou simultaneamente o estresse térmico interno no bloco/óleo e desvios dinâmicos de tração e sobrealimentação (`wheelspeed`, `turboBoost`, `rpm`).

---

## Pré-requisitos e Instalação

### Requisitos de Sistema

- **Sistema Operacional**: Windows 10/11 (64-bit) para execução do simulador; o módulo de Machine Learning e os scripts de auditoria/gráficos são multiplataforma (Windows, Linux e macOS) quando executados sobre os CSVs já existentes em `data/`.
- **Simulador** *(necessário apenas para novas coletas no Módulo 1)*: **BeamNG.tech** ou **BeamNG.drive** instalado localmente.
- **Python**: Python 3.10 ou 3.11 (64-bit recomendado para compatibilidade direta com TensorFlow/Keras).

### Instalação do Ambiente Virtual (PowerShell)

Execute os comandos abaixo a partir da **raiz do repositório**:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Nota**: Caso `py -3.11` não esteja instalado no sistema, utilize `python -m venv .venv`. Em Linux/macOS, ative o ambiente com `source .venv/bin/activate`. O treinamento dos Autoencoders é leve e roda integralmente em CPU em poucos segundos, não exigindo GPU dedicada.

---

## Guia de Execução

> **Importante**: Execute todos os comandos abaixo a partir do **diretório raiz do repositório**, pois os mapeamentos dos datasets utilizam caminhos relativos (`./data/...`).

### 1. Executar o Pipeline Completo de Machine Learning (8 Cenários)

Treina os Autoencoders de forma determinística, realiza a calibração cruzada LOVO, executa o prognóstico causal passada a passada, confronta a IA com a ECU e exporta todas as tabelas CSV para `failure_prognostics/resultados_experimento/`:

```powershell
python .\failure_prognostics\main.py
```

Para gerar ou atualizar todas as figuras científicas em alta resolução (300 DPI) a partir dos resultados gerados:

```powershell
python .\failure_prognostics\mse_graphics.py
python .\failure_prognostics\rul_graphics.py
python .\failure_prognostics\ia_vs_ecu_graphics.py
```

Você também pode executar individualmente os scripts de validação modular de cada etapa:

```powershell
python .\failure_prognostics\data_loader.py   # Valida ETL, baseline e shapes nos 8 cenários
python .\failure_prognostics\autoencoder.py   # Valida determinismo (seed) e ativações linear vs. sigmoid
python .\failure_prognostics\prognostics.py   # Valida os 6 estados operacionais e RUL causal
python .\failure_prognostics\metrics.py       # Valida matriz de confusão, Go/No-Go e comparação com ECU
```

### 2. Executar a Auditoria Física e Exploratória dos Datasets

Para recalcular a volumetria completa das 8 baterias e gerar os gráficos exploratórios das curvas P-F brutas:

```powershell
python .\audit\varredura_datasets.py
python .\audit\audit_graphics.py
```

### 3. Coletar Novas Baterias de Telemetria no Simulador

1. **Ajuste o caminho do simulador**: Em `telemetry_extraction/simulation.py`, atualize o parâmetro `home` na função `conectar_beamng()` para apontar para o diretório local de instalação do seu BeamNG.tech / BeamNG.drive (verifique também se a porta `25252` está disponível).
2. **Configure o ensaio**: Em `telemetry_extraction/config.py`, defina:
   - `VEICULO_MODELO` (ex.: `'bolide'`, `'covet'`, `'etki'`, `'sunburst2'`);
   - `VEICULO_CONFIG` apontando para o respectivo arquivo `.pc` (disponível na pasta `vehicles/` ou no diretório de configurações do usuário no simulador);
   - `POSICAO_LARGADA`, `ANGULO_GRAUS`, `MAX_STEPS` e `DISTANCIA_ALVO_METROS`.
3. **Inicie a coleta automatizada**:

```powershell
python .\telemetry_extraction\main.py
```

Os arquivos `telemetria_puxada_1.csv ... telemetria_puxada_N.csv` serão gravados em `./dataset_<VEICULO_MODELO>/`. Após o término da bateria (quebra do motor), mova ou renomeie a pasta gerada para `./data/` antes de iniciar um novo experimento com o mesmo modelo para evitar sobrescrita.

Para visualizar rapidamente os sinais brutos de uma passada específica em 3 gráficos sincronizados (ajustando a variável `caminho_csv` no início do script para o CSV desejado em `data/`):

```powershell
python .\telemetry_extraction\plot_graphic.py
```

---

## Referências

- [Documentação Oficial do BeamNG.tech & BeamNGpy](https://documentation.beamng.com/api/beamngpy/)
- [Matriz de Compatibilidade BeamNGpy](https://github.com/BeamNG/BeamNGpy/blob/master/COMPATIBILITY.md)
- [Documentação do Keras / TensorFlow](https://keras.io/)
- [Documentação do scikit-learn](https://scikit-learn.org/stable/)
