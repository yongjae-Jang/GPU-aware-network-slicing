# 6G 테스트베드용 SM-aware 업링크 PRB 제어 xApp

AI 객체인식 단말 2대와 일반 영상 스트리밍 단말 2대가 한 셀의 업링크를 함께 사용할 때, **다음 100 ms 동안 각 서비스에 몇 개의 PRB를 배정할지 제안**하는 Python 패키지입니다. 사전 학습한 PPO 정책이 CPU에서 단말의 무선 상태와 AI 서비스의 GPU 연산 상태를 함께 읽습니다.

예제에서는 현재 예산이 **AI 서비스 137개, 일반 서비스 136개**입니다. 동봉된 모델이 같은 입력을 한 번 처리하면 **AI 서비스 198개, 일반 서비스 75개**를 제안합니다. 이 값은 서비스별 예산입니다. 실제로 각 UE가 몇 개의 PRB를 받았는지는 기지국의 MAC grant에서 확인합니다.

## 1. 내 PC에서 예제 실행하기

Python과 PyTorch를 설치할 수 있는 PC에서 실행할 수 있습니다. 샘플과 학습된 가중치는 이 폴더에 들어 있습니다. 오프라인 실행에는 GPU, 기지국, FlexRIC 연결이 필요하지 않습니다.

**Windows · PowerShell** — 파일 탐색기에서 `README.md`와 `actor.pt`가 보이는 폴더를 열고, 주소 표시줄에 `powershell`을 입력한 뒤 Enter를 누릅니다. Python 3.11 또는 3.12를 설치한 환경을 예로 듭니다.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe sm_runtime.py --input sample_input.json --offline
.\.venv\Scripts\python.exe verify_6g.py
```

**Linux · Bash** — 같은 폴더에서 실행합니다. 테스트베드에 이미 호환되는 PyTorch 환경이 있다면 그 환경의 Python으로 마지막 두 명령을 실행해도 됩니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python sm_runtime.py --input sample_input.json --offline
.venv/bin/python verify_6g.py
```

| 명령 | 결과에서 확인할 값 |
| --- | --- |
| `sm_runtime.py --input sample_input.json --offline` | 출력 JSON의 `service_prbs`가 `{"yolo": 198, "live": 75}`이면 예제 추론 성공 |
| `verify_6g.py` | `valid_model_sm_cases: 40`, `invalid_cases: 11`, `bridge_contract: "PASS"`이면 입력 검증과 Python 브리지 응답 검사를 통과. 함께 출력되는 CPU 추론 시간은 PC마다 다름 |

샘플의 관측 시각은 0입니다. `--offline`은 저장된 관측 시각을 기준으로 예제를 재생합니다. 내 입력으로 실험하려면 `sample_input.json`을 복사해 값을 바꾸고 `--input` 뒤에 새 파일명을 넣습니다. 패키지의 검증 스크립트는 장비에 제어 명령을 보내지 않습니다.

## 2. 어떤 정보로 예산을 결정하나?

**PRB**는 기지국이 무선 전송에 배정하는 자원 단위입니다. **SM**은 GPU에서 연산을 수행하는 하드웨어 단위(Streaming Multiprocessor)입니다. 이 정책은 외부 모듈에서 이미 선택한 YOLO 모델과 그 모델에 배정한 SM 개수를 입력으로 받습니다. YOLO 모델 선택과 GPU SM 배정은 외부 모듈이 담당합니다.

| 입력 | 개수 | 필드와 의미 |
| --- | ---: | --- |
| UE별 업링크 상태 | 16 | 각 UE의 `ul_buffer_bytes`(대기 데이터, byte), `ul_snr_db`(SNR, dB), `ul_tp_mbps`(처리량, Mbps), `ul_prb_avg`(평균 사용 PRB) |
| 현재 적용된 서비스별 예산 | 2 | `service_prbs.yolo`와 `service_prbs.live`. 합계 273, 각 서비스 최소 5 |
| AI 서비스의 연산 상태 | 2 | `model_id`는 `26n / 26s / 26m / 26l / 26x` 중 하나, `allocated_sm`은 24~80의 정수. GPU 사용률(%)과 단위가 다름 |

UE 순서는 `yolo_1`, `yolo_2`(AI 서비스), `live_1`, `live_2`(일반 서비스)입니다. 각 관측 시각과 처리량 측정 구간은 데이터의 유효성을 검사할 때 사용합니다. 모델에 들어가는 값은 표의 20개입니다.

매 제어 주기에 세 개의 학습된 정책이 가능한 PRB 배분 264가지에 각각 확률을 부여합니다. 후보별로 세 확률의 평균을 구한 뒤 가장 높은 후보를 선택합니다. AI 서비스가 `q`개이면 일반 서비스는 `273 - q`개이며, `q`는 5~268입니다. 이 모델의 운영 조건은 서비스 간 잔여 PRB 대여 금지(`borrow_unused_prbs=false`)입니다. 이 조건을 실제 무선 할당에 반영하는 곳은 기지국 스케줄러입니다.

## 3. 연구실 Linux 테스트베드에서 연동하기

실시간 연동에는 네 UE가 연결된 OAI/FlexRIC 환경, `PPO4R` 메시지를 지원하도록 빌드된 C xApp(`xapp_slice_ppo_ctrl`), 현재 모델·SM 상태를 제공하는 프로세스가 필요합니다. 이 저장소에는 Python 추론 코드, 학습된 가중치, dApp 연동 어댑터가 들어 있습니다. C xApp 실행 파일, RAN, dApp 에이전트·클라이언트(`xapp_client.py`) 및 학습 코드는 별도로 준비합니다.

| 데이터 흐름 | 담당 작업 |
| --- | --- |
| C xApp → Python 브리지 | 로컬 Unix 도메인 데이터그램 소켓으로 네 UE의 무선 지표와 현재 적용 예산을 전달 |
| cuPHY dApp → Python writer → `compute_state.json` | TCP로 받은 모델·SM 관측을 같은 파일에 한 쌍으로 기록. 브리지가 매 요청 시 읽음 |
| Python 브리지 → C xApp → 기지국 | 브리지가 두 서비스의 제안 예산을 반환. C xApp이 E2 제어를 보내고 기지국 스케줄러가 UE별 grant를 결정 |

### 터미널 A — 연산 상태 기록

패키지 폴더에서 시작합니다. 아래 `/path/to/...`는 `xapp_client.py`가 들어 있는 실제 디렉터리로 바꿉니다. 에이전트가 다른 호스트에 있다면 `--agent` 값도 변경합니다.

```bash
export DAPP_CLIENT_DIR="/path/to/dapp_hook/python"
export PPO_SM_INPUT_FILE="$PWD/runs/compute_state.json"
.venv/bin/python dapp_compute_writer.py --agent 127.0.0.1:9810 --output "$PPO_SM_INPUT_FILE"
```

writer는 기본 100 ms 주기로 보고를 요청합니다. 최근 완료 요청에서 모델과 SM을 얻고, SM 관측이 오래되면 해당 모델의 SM 추정값을 사용합니다. 로그의 `from last`와 `from estimate`로 구분할 수 있습니다. 신선한 보고나 사용 가능한 SM 값이 없으면 파일 갱신을 멈춥니다.

이미 다른 프로세스가 아래 형식의 UTF-8 JSON을 갱신한다면 그 파일을 터미널 B에 지정하면 됩니다. `timestamp_ms`는 Unix 밀리초 단위의 관측 시각입니다. 아래 값은 형식 예시입니다. 생산자는 새 관측을 임시 파일에 완전히 쓴 뒤 기존 파일을 한 번에 교체합니다.

```json
{"model_id": "26x", "allocated_sm": 80, "timestamp_ms": 1790000000000}
```

### 터미널 B — PRB 제어 시작

새 터미널을 **같은 패키지 폴더**에서 엽니다. 터미널 A의 환경변수는 자동으로 전달되지 않습니다. `PPO_PYTHON`은 위에서 검증에 성공한 Python 실행 파일을 지정합니다. RNTI 두 쌍과 마지막 `cd` 경로는 현재 테스트베드 값으로 바꿉니다.

```bash
export PPO_BUNDLE="$PWD"
export PPO_PYTHON="$PPO_BUNDLE/.venv/bin/python"
export PPO_SM_INPUT_FILE="$PPO_BUNDLE/runs/compute_state.json"
export PPO_RADIO_INPUT=1
export PPO_MIN_PRBS=5
unset PPO_GPU_INPUT_FIXED
export VA_RNTIS="AI_UE1_RNTI,AI_UE2_RNTI"
export NONVA_RNTIS="일반_UE1_RNTI,일반_UE2_RNTI"
cd /path/to/flexric/build_dgist/examples/xApp/c/slice
./xapp_slice_ppo_ctrl
```

위 통합 방식에서는 C xApp이 Python 브리지를 자동 실행합니다. `PPO ready`가 표시되면 브리지가 요청을 받을 준비가 된 것입니다. 종료할 때는 터미널 B의 C xApp을 먼저 `Ctrl+C`로 끝내고, 터미널 A의 writer를 종료합니다.

### 제안과 실제 적용 확인

| 확인 위치 | 읽는 방법 |
| --- | --- |
| Python 브리지 | `logs/ppo_radio_sm_inputs_*.log`에서 입력과 `proposed_prbs`를 확인. `bridge_us`는 브리지 내부 처리 시간이며 서비스의 E2E 지연은 별도 측정 |
| C xApp / E2 | 성공 응답의 형식은 `<seq> OK <AI PRB> <일반 PRB> <처리시간 µs>`. 실제 제어 전송·적용 결과를 C xApp/E2 측 로그에서 확인 |
| 기지국 MAC | 적용된 서비스 예산과 UE별 UL grant를 같은 시각에 확인. 예를 들어 예산이 198이어도 보낼 데이터가 적으면 실제 사용량은 더 작을 수 있음 |

무선 관측이 **200 ms**, 연산 관측이 **2,000 ms**를 초과해 오래되거나, 관측 시각이 현재보다 **5 ms**를 초과해 앞서 있으면 브리지는 `HOLD`를 기록하고 `ERR 0 0 0`을 반환합니다. 실제 소켓 요청의 측정 구간 허용 범위는 **80~120 ms**입니다. 오류 응답에서 0은 실패 표시입니다. C xApp은 이때 새 제어를 건너뛰고 마지막으로 적용이 확인된 예산을 유지해야 합니다.

## 4. 주요 파일

| 파일 | 역할 |
| --- | --- |
| [sm_runtime.py](sm_runtime.py) · [radio_runtime.py](radio_runtime.py) | 20개 입력 인코딩, 정책 추론 및 출력 생성. 무선 입력 검증은 `radio_runtime.py`를 재사용. 예제 실행 진입점은 `sm_runtime.py` |
| [actor.pt](actor.pt) · [manifest.json](manifest.json) | 세 정책의 가중치와 호환 조건. 실행 시 가중치의 SHA-256을 확인하므로 한 버전의 파일을 함께 배포 |
| [sample_input.json](sample_input.json) · [verify_6g.py](verify_6g.py) | 단일 입력 예제 및 CPU 추론·유효성·브리지 응답을 확인하는 테스트 |
| [ppo_socket_server.py](ppo_socket_server.py) · [sm_reader.py](sm_reader.py) | C xApp의 무선 요청과 연산 상태 파일을 결합해 제안 예산을 응답 |
| [dapp_reader.py](dapp_reader.py) · [dapp_compute_writer.py](dapp_compute_writer.py) | 외부 dApp의 보고를 구독하고 연산 상태 파일을 갱신 |
| [write_compute.py](write_compute.py) | 파일 형식 점검용 1회 기록 도구. 예: `python write_compute.py --output runs/compute_state.json --model 26x --sm 80`. 연속 실험에는 관측을 갱신하는 생산자 사용 |
| [gpu_reader.py](gpu_reader.py) | 별도 NVML 측정 도구. 현재 20입력 정책은 연산 상태 파일을 사용 |

## 5. 확인된 실행 환경과 검증 범위

- **Linux x86-64 · Python 3.12.14 · PyTorch 2.5.1+cpu**에서 위 샘플 추론과 `verify_6g.py`를 실행했습니다. 검증 스크립트는 Python 브리지의 응답 함수를 직접 호출합니다.
- 배포 가중치의 식별자는 `transition_recovery_20261110`입니다. `manifest.json`의 검증 상태는 `simulation_only: true`, `rf_validated: false`입니다. 실시간 소켓 통신, C xApp/E2 적용, 무선 환경의 지연·QoS 성능은 이 오프라인 검증 범위 밖입니다.
