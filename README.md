# plasticbox_py

한화 HCR-14 로봇 기반 **컨베이어 실시간 트래킹 피킹 & 6슬롯 순차 적재 제어** 프로젝트입니다.  
`rt_py/main.py` 단일 진입점으로 RTSS UDP 브릿지, `SystemShm` 상태 공유/타깃 수신, 충돌 자동 복구 및 CSV 로깅을 수행합니다.

---

## 폴더 구조

```text
plasticbox_py/
├── README.md
├── apt-requirements.txt                           # Ubuntu 시스템 필수 APT 패키지 목록
├── requirements.txt                               # Python 필수 라이브러리 목록
├── setup_env.sh                                   # 원클릭 APT + .venv + pip 설치 스크립트
└── rt_py/
    ├── main.py                                    # 메인 실시간 트래킹 피킹 제어 프로그램
    ├── robot.py                                   # Robot 파이썬 래퍼
    ├── trajectory.py                              # 궤적 생성기 래퍼
    ├── rt_bind.so                                 # C++ 실시간 제어 바인딩
    ├── config_rpc.ini                             # HCR CLINK RPC 설정 (rt_bind.so 기준 자동 탐색)
    ├── libclink_api_rpc_client.so                 # HCR CLINK 클라이언트 라이브러리
    ├── libkinematics_hcr_3gen.so                  # HCR 기구학 라이브러리
    ├── kinematics/libkinematics_hcr_3gen.so
    ├── system_shm_py.cpython-312-x86_64-linux-gnu.so
    ├── system_shm_py.pyi                          # SystemShm 타입 정의
    ├── log/                                       # CLINK RPC 로그
    └── uon_log/                                   # 실행 CSV 로그 저장 폴더
```

---

## 환경 설치 (Ubuntu 24.04 / Python 3.12)

### 1. 원클릭 자동 설치 (추천)
```bash
# 시스템 APT 패키지(libpoco-dev 등) + .venv 생성 + Python 필수 라이브러리 설치 + rt_bind.so 검증
./setup_env.sh --with-apt

# 시스템 APT가 이미 설치된 경우 (.venv 및 Python 패키지만 설치)
./setup_env.sh
```

### 2. 수동 설치
```bash
# 1) 시스템 APT 패키지 설치 (rt_bind.so 런타임용 libpoco-dev, libpcre3, python3-venv 등)
sudo apt-get update
grep -vE '^\s*(#|$)' apt-requirements.txt | xargs sudo apt-get install -y

# 2) Python 가상환경 생성 및 패키지 설치
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 실행 방법

```bash
# 가상환경 활성화 후 실행
source .venv/bin/activate
python rt_py/main.py

# 또는 직접 .venv 파이썬으로 실행
.venv/bin/python rt_py/main.py
```

- 실행 시 내부에서 작업 디렉터리를 `rt_py/`로 고정하므로 프로젝트 루트나 `rt_py/` 어디에서 실행해도 동일하게 동작합니다.
- 모든 대기/타이밍 제어는 `time.sleep` 없이 `time.monotonic()` 경과 시간 기반으로 동작합니다.

---

## 주요 설정 상수 (`rt_py/main.py` 상단)

| 상수 | 기본값 | 설명 |
| --- | --- | --- |
| `ROBOT_IP` | `"192.168.100.200"` | HCR-14 컨트롤 박스 IP |
| `RTSS_TARGET_IP` / `PORT` / `HZ` | `"192.168.100.2"` / `9000` / `500` | RTSS UDP 브릿지 수신 PC IP·포트·주기 |
| `COLLISION_SENSITIVITY` | `50.0` | 충돌 민감도 `1~100%` (`1%=200N` ~ `100%=20N`) |
| `RECOVERY_DELAY_SEC` | `1.0` | 충돌 정지 후 락 해제 전 안정화 대기 시간(초) |
| `CAM_TCP_POS` / `CAM_TCP_ROT` | `(0.0615, 0.0010, 0.0308)` / `(0.0, 35.0, 0.0)` | 카메라 TCP 오프셋 `(m, deg)` |
| `SUCTION_TCP_POS` / `SUCTION_TCP_ROT` | `(0.0, 0.0, 0.275)` / `(0.0, 0.0, 0.0)` | 석션 TCP 오프셋 `(m, deg)` |
| `CONVEYOR_POWER` / `CONVEYOR_FORWARD` | `2` / `0` | 컨베이어 전원 / 전진 DO 포트 |
| `SUCTION_PINS` | `[3, 4, 5, 6]` | 석션 DO 출력 포트 목록 |
| `HOME_JOINT_DEG` | `[52.14, -129.7, -41.91, -121.63, 116.92, -43.49]` | 홈 포인트 관절 각도(deg) |
| `PLACE_APPROACH_DEG` | `[-68.14, -96.27, -105.68, -65.2, 90.01, -74.21]` | 고정 배치 어프로치 포인트(deg) |
| `PLACE_DROP_LIST` | 6개 목표 관절 각도 배열 | 1~6번 슬롯 순차 배치 엔드포인트 |

---

## 제어 흐름 (FSM 시퀀스)

1. **초기화 및 홈 이동**
   - `SystemShm("system_shm")` 연결 (`state()` 상태 송신 + `track()` 타깃 수신)
   - 로봇 연결(`open_connection` → `connect_rt` → `servo_on`) 및 충돌 민감도 적용
   - `conn_flange_udp()`로 외부 프로세스가 RTSS UDP 패킷을 직접 수신할 수 있도록 브릿지 개방
   - `move_to_home_sync()`로 홈 포인트 이동 (이동 중 충돌 시 자동 복구 후 재이동)
   - 홈 도달 시 기준 Z 높이(`cam_home_z`) 기록 후 `IDLE` 대기
2. **실시간 트래킹 피킹 & 순차 배치 (`[SPACE]`로 1사이클 실행)**
   - `FOLLOW_WITH_CAMERA`: 카메라 TCP + 컨베이어 ON, `SystemShm.track().read()` 타깃 좌표를 `robot.trackl()`로 추종하며 속도 추정 안정화 대기
   - `PICK_WITH_SUCTION`: 속도 추정 완료 및 오차 5cm 이내 진입 시 석션 TCP로 전환, 실시간 추종하며 `pick_z` 하강 → 도달 시 석션 ON 후 `1.0초` 추종 흡착
   - `LIFT_AFTER_PICK`: 실시간 추종 유지하며 `LIFT_HEIGHT_M(0.30m)` 수직 상승
   - `PLACE_APPROACH`: `trapj(PLACE_APPROACH_DEG)`로 고정 어프로치 이동
   - `PLACE_DROP`: `PLACE_DROP_LIST[place_idx]`로 이동 후 석션 OFF 및 `0.10초` 안착 대기, 다음 슬롯 인덱스 갱신
   - `RETRACT_APPROACH`: `PLACE_APPROACH_DEG`로 후퇴 후 카메라 TCP 복귀
   - `RETURNING_HOME`: `HOME_JOINT_DEG` 복귀 → 컨베이어 OFF → CSV 자동 저장 → `IDLE` 대기

---

## 키보드 조작

| 키 | 동작 |
| --- | --- |
| `SPACE` | `IDLE` 상태에서 트래킹 → 흡착 → 순차 배치 → 홈 복귀 사이클 시작 |
| `R` | 배치 슬롯 번호를 `1/6`번으로 초기화 |
| `C` | 비상 감속 정지 → 컨베이어/석션 OFF → 홈 복귀 |
| `S` | 현재까지 누적된 제어 로그를 `rt_py/uon_log/`에 즉시 CSV 저장 |
| `Q` | 컨베이어/석션 OFF → CSV 자동 저장 → UDP/로봇 안전 종료 |

---

## 안전 및 예외 처리

- **충돌 감지 및 자동 복구 (`hcr_robot.hpp` `pop_alarm()` 연동)**:
  - 충돌/안전 위반 감지 즉시 `robot.stop()` + 컨베이어 OFF + 석션 OFF + `set_camera_tool()` + `SystemState.ERROR(5)` 기록
  - `1.0초` 안정화 대기(`RECOVER_WAIT`) → `begin_safety_recovery(use_direct_teaching=False)`
  - 현재 Z 높이가 처음 홈 높이(`cam_home_z`)보다 낮으면 현재 XY/자세를 유지한 채 `cam_home_z`까지 `0.15 m/s` 저속 수직 상승(`RECOVER_LIFT`)
  - 홈 포인트(`HOME_JOINT_DEG`) 복귀(`RECOVER_HOME`) → `finish_safety_recovery(resume_rt=True)` → `IDLE` 대기
  - 티치팬던트 비상정지(`EMG_PUSHED`) 감지 시 `SystemState.ERROR(5)` 기록 후 안전 종료
- **강제 종료 시 UDP/안전 설정 정리**:
  - `SIGINT`, `SIGTERM`, `SIGHUP` 시그널 핸들러 및 `atexit` 안전망을 통해 강제 종료 시에도 `stop_flange_udp()`, `finish_safety_recovery(resume_rt=False)`, `servo_off()`, `close_connection()`가 실행됩니다.

---

## `SystemShm` 연동 및 CSV 로깅

- **상태 코드 (`shm.state().write(code)`)**: 상태가 바뀔 때만 기록됩니다.
  - `0` (`IDLE`): `IDLE`
  - `2` (`SERVOING`): `FOLLOW_WITH_CAMERA`
  - `3` (`PICKING`): `PICK_WITH_SUCTION`, `LIFT_AFTER_PICK`
  - `4` (`PLACING`): `PLACE_APPROACH`, `PLACE_DROP`, `RETRACT_APPROACH`, `RETURNING_HOME`
  - `5` (`ERROR`): `RECOVER_WAIT`, `RECOVER_LIFT`, `RECOVER_HOME`, 비상정지/오류
- **타깃 수신 (`shm.track().read()`)**: `ObjectPose.valid == True`인 `(4, 4)` `pose` 행렬의 `X, Y`와 `timestamp_image`를 사용합니다.
- **CSV 로그**: 사이클 완료·종료 또는 `S` 키 입력 시 `rt_py/uon_log/robot_tracking_log_YYYYMMDD_HHMMSS.csv`로 저장됩니다.
