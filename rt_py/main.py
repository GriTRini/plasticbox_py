#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import atexit
from collections import deque
import csv
from datetime import datetime
from enum import IntEnum
import os
import select
import signal
import sys
import termios
import time
import tty
from typing import Optional
import numpy as np

_RT_PY_DIR = os.path.dirname(os.path.abspath(__file__))
if _RT_PY_DIR not in sys.path:
    sys.path.insert(0, _RT_PY_DIR)

LOG_DIR = os.path.join(_RT_PY_DIR, "uon_log")

from robot import Robot
from system_shm_py import SystemShm

# ==============================================================================
# 1. 툴 및 하드웨어 파라미터 정의 (단위: m, deg)
# ==============================================================================
CAM_TCP_POS = (0.0615, 0.0010, 0.0308)
CAM_TCP_ROT = (0.0, 35.0, 0.0)  # C++ 기준: Pitch 20.0 deg

# SUCTION_TCP_POS = (0.0, 0.0, 0.32)        # C++ SUC_Z 기준 0.255m
SUCTION_TCP_POS = (0.0, 0.0, 0.275)  # C++ SUC_Z 기준 0.255m
SUCTION_TCP_ROT = (0.0, 0.0, 0.0)

ROBOT_IP = "192.168.100.200"
MODEL_NAME = "hcr14"

RTSS_TARGET_IP = "192.168.100.2"
RTSS_TARGET_PORT = 9000
RTSS_TARGET_HZ = 500
CONVEYOR_FORWARD = 0
CONVEYOR_POWER = 2

# SystemShm 상태 공유 설정
SYSTEM_SHM_NAME = "system_shm"
SYSTEM_SHM_CLIENT_NAME = "StateProducer"
SYSTEM_SHM_TIMEOUT_MS = 5000

# 충돌 감지 및 자동 복구 설정
COLLISION_SENSITIVITY: Optional[float] = 50.0  # 충돌 민감도 1~100% (1%=200N ~ 100%=20N, None이면 기존 설정 유지)
RECOVERY_DELAY_SEC = 1.00                      # 충돌 정지 후 락 해제 전 안정화 대기 시간 (초)
RECOVERABLE_GROUPS = {"COLLISION_DETECTED", "SAFETY_VIOLATED"}

# 피킹 중 충돌 시 이전 5초 관절 각도 역주행 복구 설정
COLLISION_HISTORY_SEC = 5.0          # 기억할 이전 관절 각도 구간 (초)
COLLISION_HISTORY_SAMPLE_SEC = 0.05  # 관절 각도 샘플링 주기 (초)
COLLISION_BACKTRACK_MIN_DEG = 1.5    # 역주행 웨이포인트 간 최소 관절 거리 (deg)
COLLISION_BACKTRACK_VEL_DEG = 25.0   # 역주행 최대 관절 속도 (deg/s)
COLLISION_BACKTRACK_ACC_DEG = 50.0   # 역주행 최대 관절 가속도 (deg/s^2)
COLLISION_BACKTRACK_TIMEOUT_SEC = 10.0  # 역주행 최대 대기 시간 (초)

# 석션 디지털 출력 포트 번호
SUCTION_PINS = [3, 4, 5, 6]

# 조인트 설정 (단위: degree)
HOME_JOINT_DEG = np.array(
    [52.14, -129.7, -41.91, -121.63, 116.92, -43.49], dtype=np.float64
)

# 고정 어프로치 포인트
PLACE_APPROACH_DEG = np.array(
    [-68.14, -96.27, -105.68, -65.2, 90.01, -74.21], dtype=np.float64
)

# 6개 배치 엔드포인트 리스트 (1번 ~ 6번 목표)
PLACE_DROP_LIST = [
    np.array(
        [-69.94, -125.03, -117.37, -27.06, 93.19, -74.20], dtype=np.float64
    ),  # 1번 목표
    np.array(
        [-69.86, -121.89, -132.10, -18.42, 97.86, -74.20], dtype=np.float64
    ),  # 2번 목표
    np.array(
        [-66.89, -124.90, -119.55, -18.80, 103.12, -64.92], dtype=np.float64
    ),  # 3번 목표
    np.array(
        [-66.52, -121.59, -123.18, -25.29, 109.48, -64.92], dtype=np.float64
    ),  # 4번 목표
    np.array(
        [-80.66, -124.69, -118.99, -16.91, 136.47, -74.2], dtype=np.float64
    ),  # 5번 목표
    np.array(
        [-79.45, -118.74, -120.49, -35.05, 136.81, -77.36], dtype=np.float64
    ),  # 6번 목표
]

# Z축 리프트 및 제어 파라미터
LIFT_HEIGHT_M = 0.300  # 피킹 후 리프트 상승량 (30cm = 300mm)

CONTROL_DT_SEC = 0.001
CAM_TRACK_KP = 20.0  # 카메라 추종 시 Z축 출렁임 방지용 완화 게인
CAM_MAX_TASK_ACCEL = 1.2
CAM_MAX_ROT_ACCEL = 2.0

TRACK_KP = 40.0  # 석션 하강/상승 시 추종 게인
ATTRJ_KP = 150.0
MAX_LINEAR_SPEED = 0.9  # [수정 1] 컨베이어 속도(0.3m/s) 추격 여유 확보를 위해 0.5 -> 0.9 상향
TASK_KD = 1.2
MAX_TASK_ACCEL = 2.0
MAX_ROT_ACCEL = 5.0

WORKSPACE_X_LIMITS = (0.50, 1.10)
WORKSPACE_Y_LIMITS = (-1.10, 1.10)

CSV_HEADERS = [
    "time_sec",
    "state",
    "place_slot",
    "vel_filter_ready",
    "tgt_x",
    "tgt_y",
    "tgt_z",
    "cmd_tcp_x",
    "cmd_tcp_y",
    "cmd_tcp_z",
    "act_tcp_x",
    "act_tcp_y",
    "act_tcp_z",
    "act_q0",
    "act_q1",
    "act_q2",
    "act_q3",
    "act_q4",
    "act_q5",
]


class State(IntEnum):
    IDLE = 0
    FOLLOW_WITH_CAMERA = 1  # 1. 카메라 TCP로 타깃 추종 및 속도 추정
    PICK_WITH_SUCTION = (
        2  # 2. 석션 전환 후 실시간 추종 하강 & Z 도달 후 1.0초 추종 흡착
    )
    LIFT_AFTER_PICK = 3  # 3. 실시간 추종(trackl) 유지하며 Z축 수직 상승
    PLACE_APPROACH = 4  # 4. 고정 어프로치(PLACE_APPROACH_DEG) 이동
    PLACE_DROP = 5  # 5. 현재 순서의 엔드포인트(PLACE_DROP_LIST[idx]) 이동 후 석션 OFF
    RETRACT_APPROACH = 6  # 6. 배치 후 고정 어프로치(PLACE_APPROACH_DEG)로 후퇴
    RETURNING_HOME = 7  # 7. 홈 포인트 복귀
    RECOVER_WAIT = 8  # 8. 충돌/안전 위반 감지 후 안정화 대기 -> 락 해제
    RECOVER_BACKTRACK = 9  # 9. 피킹/작업 중 충돌 복구: 이전 ~5초 관절 각도 역주행
    RECOVER_HOME = 10  # 10. 충돌 복구: 홈 포인트 이동 완료 대기 -> 안전 설정 재활성화


class SystemState(IntEnum):
    IDLE = 0
    SERVOING = 2
    PICKING = 3
    PLACING = 4
    ERROR = 5


# 내부 FSM 상태 -> system_shm 상태 코드 매핑 (작업 방식에 맞춰 자유롭게 변경 가능)
STATE_TO_SYSTEM_SHM = {
    State.IDLE: SystemState.IDLE,
    State.FOLLOW_WITH_CAMERA: SystemState.SERVOING,
    State.PICK_WITH_SUCTION: SystemState.PICKING,
    State.LIFT_AFTER_PICK: SystemState.PICKING,
    State.PLACE_APPROACH: SystemState.PLACING,
    State.PLACE_DROP: SystemState.PLACING,
    State.RETRACT_APPROACH: SystemState.PLACING,
    State.RETURNING_HOME: SystemState.PLACING,
    State.RECOVER_WAIT: SystemState.ERROR,
    State.RECOVER_BACKTRACK: SystemState.ERROR,
    State.RECOVER_HOME: SystemState.ERROR,
}


class SystemStatePublisher:
    """system_shm 상태 값이 바뀔 때만 state.write()를 호출합니다."""

    def __init__(self, state_writer):
        self._writer = state_writer
        self._last_code: Optional[int] = None

    def write(self, code: int) -> None:
        code_int = int(code)
        if self._writer is None or self._last_code == code_int:
            return
        try:
            self._writer.write(code_int)
            self._last_code = code_int
        except Exception as e:
            print(f"\n⚠️ [SystemShm 상태 기록 예외]: {e}")

    def write_for_state(self, fsm_state: State) -> None:
        self.write(STATE_TO_SYSTEM_SHM.get(fsm_state, SystemState.IDLE))


def drain_alarms(robot: Robot) -> None:
    """알람 큐에 남아있는 이벤트를 모두 비웁니다."""
    while robot.pop_alarm() is not None:
        pass


def check_robot_alarm(robot: Robot) -> str:
    """
    hcr_robot.hpp의 실시간 이벤트 콜백(pop_alarm)을 확인하여 로봇 상태를 반환합니다.
    반환값: "NONE" | "COLLISION" | "ESTOP"
    """
    while (alarm := robot.pop_alarm()) is not None:
        grp_name, detail, extra = alarm.param
        ts_str = alarm.time.strftime("%H:%M:%S.%f")[:-3]
        print(f"\n[{ts_str}] [LV{alarm.level}] {grp_name} | {detail} | {extra}")

        if detail == "EMG_PUSHED":
            return "ESTOP"
        if grp_name in RECOVERABLE_GROUPS or alarm.level >= 3:
            return "COLLISION"
    return "NONE"


def build_backtrack_waypoints(
    history_snapshot: list, cur_q: np.ndarray
) -> list:
    """충돌 전 약 5초 동안 기록된 관절 각도를 역순(playj 웨이포인트)으로 구성합니다."""
    if not history_snapshot:
        return []

    selected = []
    ref_q = cur_q.copy()

    for _ts, q in reversed(history_snapshot):
        if np.linalg.norm(q - ref_q) >= COLLISION_BACKTRACK_MIN_DEG:
            selected.append(q.copy())
            ref_q = q

    oldest_q = history_snapshot[0][1]
    if not selected:
        if np.linalg.norm(oldest_q - cur_q) >= 0.5:
            selected.append(oldest_q.copy())
    elif np.linalg.norm(oldest_q - selected[-1]) >= 0.5:
        selected.append(oldest_q.copy())

    waypoints = []
    last_idx = len(selected) - 1
    for i, q in enumerate(selected):
        waypoints.append({"q": q, "attrl": 0.00 if i == last_idx else 0.06})
    return waypoints


def set_camera_tool(robot: Robot):
    x, y, z = CAM_TCP_POS
    rx, ry, rz = CAM_TCP_ROT
    robot.set_tcp(x, y, z, rx, ry, rz)
    print(f"\n📷 [TCP 설정] 카메라 Tool: pos={CAM_TCP_POS}, rot={CAM_TCP_ROT}")


def set_suction_tool(robot: Robot):
    x, y, z = SUCTION_TCP_POS
    rx, ry, rz = SUCTION_TCP_ROT
    robot.set_tcp(x, y, z, rx, ry, rz)
    print(f"\n🎯 [TCP 설정] 석션 Tool: pos={SUCTION_TCP_POS}, rot={SUCTION_TCP_ROT}")


def set_suction(robot: Robot, enable: bool):
    """디지털 출력 포트를 제어하여 석션을 켜거나 끕니다."""
    try:
        for pin in SUCTION_PINS:
            robot.set_digital_output(pin, enable)
        status = "ON (흡착 시작)" if enable else "OFF (흡착 해제)"
        print(f"\n💨 [석션 제어] 포트 {SUCTION_PINS} -> {status}")
    except Exception as e:
        print(f"\n⚠️ [석션 DO 제어 에러]: {e}")


def set_conveyor_do(robot: Robot, enable: bool):
    try:
        if enable:
            robot.set_digital_output(CONVEYOR_POWER, True)
            robot.set_digital_output(CONVEYOR_FORWARD, True)
            print(f"\n🏭 [컨베이어] POWER ON -> FORWARD ON")
        else:
            robot.set_digital_output(CONVEYOR_FORWARD, False)
            robot.set_digital_output(CONVEYOR_POWER, False)
            print(f"\n🏭 [컨베이어] FORWARD OFF -> POWER OFF")
    except Exception as e:
        print(f"\n⚠️ [컨베이어 DO 제어 에러]: {e}")


def is_key_pressed() -> bool:
    dr, _, _ = select.select([sys.stdin], [], [], 0)
    return bool(dr)


def move_to_home_sync(
    robot: Robot, sys_state_pub: Optional[SystemStatePublisher] = None
) -> bool:
    """초기 셋팅 시 홈 포인트로 이동하며, 도중 충돌 시 복구 후 다시 홈 포인트로 이동합니다."""
    print("\n🏠 [TrapJ] 초기 홈 포인트로 이동 시작...")
    set_camera_tool(robot)
    set_conveyor_do(robot, False)
    set_suction(robot, False)
    drain_alarms(robot)
    if not robot.trapj(HOME_JOINT_DEG.copy()):
        print("❌ 초기 홈 포인트 TrapJ 명령 전송 실패")
        return False

    count = 0
    init_skip_ticks = 15
    last_act_q = None
    in_recovery = False

    try:
        while True:
            act_q = robot.actual_angles
            if act_q is not None and (
                last_act_q is None or not np.array_equal(act_q, last_act_q)
            ):
                last_act_q = act_q.copy()
                count += 1

                # 초기 홈 이동 중에도 실시간 충돌/비상정지 감시
                if not in_recovery:
                    alarm_status = check_robot_alarm(robot)
                    if alarm_status == "ESTOP":
                        robot.stop()
                        set_conveyor_do(robot, False)
                        set_suction(robot, False)
                        if sys_state_pub is not None:
                            sys_state_pub.write(SystemState.ERROR)
                        print("\n🛑 [초기 홈 이동] 비상정지 버튼 눌림 — SW 복구 불가 (종료)")
                        return False
                    elif alarm_status == "COLLISION":
                        robot.stop()
                        set_conveyor_do(robot, False)
                        set_suction(robot, False)
                        if sys_state_pub is not None:
                            sys_state_pub.write(SystemState.ERROR)
                        print(
                            f"\n🚨 [초기 홈 이동 중 충돌 감지] {RECOVERY_DELAY_SEC:.1f}s 안정화 대기 후 복구 및 홈 재이동..."
                        )
                        wait_end = time.monotonic() + RECOVERY_DELAY_SEC
                        while time.monotonic() < wait_end:
                            pass

                        drain_alarms(robot)
                        if not robot.begin_safety_recovery(use_direct_teaching=False):
                            print("❌ [초기 홈 이동] 소프트웨어 락 해제 실패")
                            return False
                        in_recovery = True

                        if not robot.trapj(HOME_JOINT_DEG.copy()):
                            print("❌ [초기 홈 이동] 복구 후 홈 TrapJ 명령 전송 실패")
                            return False
                        count = 0
                        continue

                q_tol = 0.5 if in_recovery else 0.1
                v_tol = 1.0 if in_recovery else 0.5
                if count > init_skip_ticks and robot.goal_reached(
                    q_th=q_tol, p_th=0.002, v_th=v_tol
                ):
                    if in_recovery:
                        print("\n🏠 [초기 홈 복구 도달] 안전 설정 ON 및 충돌 상태 초기화")
                        if not robot.finish_safety_recovery(resume_rt=True):
                            print("❌ [초기 홈 이동] 안전 설정 재활성화 실패")
                            if sys_state_pub is not None:
                                sys_state_pub.write(SystemState.ERROR)
                            return False
                        in_recovery = False
                        drain_alarms(robot)
                    print(f"✅ 홈 포인트 도달 완료 (Ticks: {count})")
                    return True
    finally:
        if in_recovery:
            print("⚠️ [초기 홈 이동] 복구 중 중단 감지 — 안전 설정 ON 강제 복원")
            robot.finish_safety_recovery(resume_rt=False)


def save_log_to_csv(data_buffer: list, prefix: str = "robot_tracking_log"):
    if not data_buffer:
        print("\n⚠️ 저장할 로그 데이터가 없습니다.")
        return None

    os.makedirs(LOG_DIR, exist_ok=True)
    filename = os.path.join(
        LOG_DIR, f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    print(f"\n💾 데이터 저장 중... (총 {len(data_buffer)} 행 -> {filename})")
    try:
        with open(filename, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADERS)
            writer.writerows(data_buffer)
        print(f"✅ CSV 저장 완료: {os.path.abspath(filename)}")
        return filename
    except Exception as e:
        print(f"❌ CSV 저장 실패: {e}")
        return None


def parse_raw_detection(frame):
    """[수정 2] 작업 영역 및 수치 유효성만 확인하고 점프 필터링은 C++ 내부 필터에 일임"""
    if not frame.status or frame.count <= 0:
        return False, None, 0.0

    raw_ts = frame.timestamp
    if raw_ts > 1e16:
        ts_sec = raw_ts / 1e9
    elif raw_ts > 1e11:
        ts_sec = raw_ts / 1e6
    elif raw_ts > 1e8:
        ts_sec = raw_ts / 1e3
    else:
        ts_sec = float(raw_ts)

    best_idx = int(np.argmax(frame.objects["score"]))
    best_tf = frame.objects[best_idx]["TF"]
    cand_x = float(best_tf[0, 3])
    cand_y = float(best_tf[1, 3])

    if not np.isfinite(cand_x) or not np.isfinite(cand_y):
        return False, None, 0.0
    if np.hypot(cand_x, cand_y) < 0.15:
        return False, None, 0.0

    if not (WORKSPACE_X_LIMITS[0] <= cand_x <= WORKSPACE_X_LIMITS[1]):
        return False, None, 0.0
    if not (WORKSPACE_Y_LIMITS[0] <= cand_y <= WORKSPACE_Y_LIMITS[1]):
        return False, None, 0.0

    return True, (cand_x, cand_y), ts_sec


def main():
    # config_rpc.ini의 상대경로(./log, ./kinematics)가 항상 rt_py 기준으로 동작하도록 작업 디렉터리 고정
    os.chdir(_RT_PY_DIR)

    # 1. SystemShm 연결 (실시간 로봇 상태 공유)
    sys_shm = None
    sys_state_writer = None
    try:
        sys_shm = SystemShm(
            shm_name=SYSTEM_SHM_NAME,
            is_owner=False,
            client_name=SYSTEM_SHM_CLIENT_NAME,
            timeout_ms=SYSTEM_SHM_TIMEOUT_MS,
        )
        sys_state_writer = sys_shm.state()
        print(f"🔗 [SystemShm 연결 완료] '{SYSTEM_SHM_NAME}' 상태 공유 활성화.")
    except Exception as e:
        print(f"⚠️ [SystemShm 연결 실패 - 상태 공유 비활성화]: {e}")
    sys_state_pub = SystemStatePublisher(sys_state_writer)

    # 2. 로봇 실시간 연결
    robot = Robot(model_name=MODEL_NAME, update_dt_ms=1)

    # C++(HcrRobot) 생성자가 등록한 SIGINT/SIGTERM 핸들러를 Python 핸들러로 재등록하여
    # Ctrl+C / kill(SIGTERM) / SIGHUP 강제종료 시에도 finally의 stop_flange_udp()가 반드시 실행되도록 보장
    def _handle_termination_signal(signum, _frame):
        sig_name = signal.Signals(signum).name
        print(f"\n\n🛑 [{sig_name}] 종료 신호 감지 -> UDP/로봇 안전 정리 시작")
        raise KeyboardInterrupt(sig_name)

    for _sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(_sig, _handle_termination_signal)
        except Exception:
            pass

    udp_connected = False
    robot_connected = False
    rt_connected = False
    servo_enabled = False
    old_term_settings = None
    in_recovery = False
    ended_with_error = False
    data_log = []
    is_saved = False
    cleanup_done = False

    def _cleanup_udp_only():
        """예기치 못한 종료 시 최소한 RTSS UDP 스트리밍을 중단하는 atexit 안전망."""
        nonlocal udp_connected
        if udp_connected and hasattr(robot, "stop_flange_udp"):
            try:
                robot.stop_flange_udp()
                udp_connected = False
                print("🔗 [atexit] Flange UDP 스트리밍 중단 완료")
            except Exception:
                pass

    atexit.register(_cleanup_udp_only)

    try:
        print(f"🤖 [{MODEL_NAME.upper()}] 로봇 실시간 연결 시도 중 ({ROBOT_IP})...")
        if not robot.open_connection(ROBOT_IP):
            print("❌ 로봇 TCP/IP 연결 실패")
            sys_state_pub.write(SystemState.ERROR)
            ended_with_error = True
            return
        robot_connected = True

        if not robot.connect_rt(ROBOT_IP):
            print("❌ 로봇 RT 연결 실패")
            sys_state_pub.write(SystemState.ERROR)
            ended_with_error = True
            return
        rt_connected = True

        if not robot.servo_on():
            print("❌ 로봇 서보 온 실패")
            sys_state_pub.write(SystemState.ERROR)
            ended_with_error = True
            return
        servo_enabled = True

        if COLLISION_SENSITIVITY is not None:
            if robot.change_collision_sensitivity(COLLISION_SENSITIVITY):
                print(f"🛡️ [충돌 민감도 설정 완료] {COLLISION_SENSITIVITY:.1f}%")
            else:
                print(f"⚠️ [충돌 민감도 설정 실패] 요청값: {COLLISION_SENSITIVITY:.1f}%")
        drain_alarms(robot)

        # 3. Flange RTSS UDP 브릿지 연결
        try:
            if robot.conn_flange_udp(RTSS_TARGET_IP, RTSS_TARGET_PORT, RTSS_TARGET_HZ):
                udp_connected = True
                print(
                    f"🔗 [Flange UDP 브릿지 완료] {RTSS_TARGET_IP}:{RTSS_TARGET_PORT} ({RTSS_TARGET_HZ}Hz) 스트리밍 시작."
                )
            else:
                print(
                    f"⚠️ [Flange UDP 브릿지 실패] {RTSS_TARGET_IP}:{RTSS_TARGET_PORT} 설정 실패."
                )
        except Exception as e:
            print(f"⚠️ [Flange UDP 브릿지 예외]: {e}")

        set_conveyor_do(robot, False)
        set_suction(robot, False)
        if not move_to_home_sync(robot, sys_state_pub):
            print("❌ 초기 홈 포인트 이동 실패 — 안전 종료합니다.")
            ended_with_error = True
            return
        drain_alarms(robot)

        old_term_settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

        # 피킹 및 배치 제어 파라미터
        pick_z = 0.05  # [m] 참외 표면 피킹 높이
        lift_z = pick_z + LIFT_HEIGHT_M
        z_reach_tol = 0.005  # [m] Z축 목표 도달 판정 허용 오차 (5mm)
        suction_dwell_sec = 1.0  # [s] 석션 ON 후 실시간 추종하며 흡착 유지 시간 (1.0초)
        drop_dwell_sec = 0.10  # [s] 석션 OFF 후 물체 안착 대기 시간

        place_idx = 0  # 현재 배치할 목표 인덱스 (0 ~ 5 -> 1번 ~ 6번 목표)
        num_place_targets = len(PLACE_DROP_LIST)

        suction_on_time = None
        drop_off_time = None
        state_entry_tick = 0
        recover_wait_start = 0.0
        recover_backtrack_start = 0.0
        recover_need_backtrack = False
        recover_history_snapshot = []
        recovery_count = 0

        joint_history = deque()
        last_history_sample_t = 0.0

        state = State.IDLE
        sys_state_pub.write_for_state(state)
        current_time = 0.0

        # C++ R_downward 회전 행렬
        r_downward = np.array(
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
        )

        cam_home_z = float(robot.cmd_tmat[2, 3])
        print(f" -> 홈 도달 완료. 카메라 Z 높이: {cam_home_z:.4f} m")

        target_tmat = np.eye(4, dtype=np.float64)
        target_tmat[:3, :3] = r_downward
        target_tmat[2, 3] = cam_home_z

        tracked_x = float(robot.cmd_tmat[0, 3])
        tracked_y = float(robot.cmd_tmat[1, 3])
        capture_ts = time.time()
        last_seq_id = -1
        has_detected_ever = False

        total_ticks = 0
        last_act_q = None

        print("\n" + "=" * 80)
        print("🎮 조작 안내:")
        print(
            f"  [SPACE] : 트래킹 시작 -> 흡착 -> 고정 어프로치 -> {num_place_targets}개 엔드포인트 순차 배치 -> 홈 복귀"
        )
        print("  [R]     : 배치 목표 번호를 1번(1/6)으로 초기화")
        print("  [C]     : 비상 정지 -> 컨베이어/석션 정지 -> 홈 복귀 (CSV 자동 저장)")
        print("  [S]     : 현재 데이터 즉시 CSV 저장")
        print("  [Q]     : 종료 및 CSV 저장 (컨베이어/석션 자동 정지)")
        print("=" * 80 + "\n")

        while True:
            if is_key_pressed():
                key = sys.stdin.read(1)

                if key == " " and state == State.IDLE:
                    set_camera_tool(robot)
                    set_suction(robot, False)
                    set_conveyor_do(robot, True)

                    cam_home_z = float(robot.cmd_tmat[2, 3])
                    target_tmat[:3, :3] = r_downward
                    target_tmat[2, 3] = cam_home_z
                    has_detected_ever = False
                    last_seq_id = -1
                    suction_on_time = None
                    drop_off_time = None
                    is_saved = False
                    joint_history.clear()
                    cur_q_init = robot.actual_angles
                    if cur_q_init is not None:
                        now_init = time.monotonic()
                        joint_history.append((now_init, cur_q_init.copy()))
                        last_history_sample_t = now_init

                    print(
                        f"\n🚀 [Step 1] 카메라 TCP로 참외 추종 시작 (다음 배치 목표: {place_idx + 1}번/{num_place_targets}번)"
                    )
                    state = State.FOLLOW_WITH_CAMERA

                elif key.lower() == "r":
                    place_idx = 0
                    print(
                        f"\n🔄 [슬롯 초기화] 다음 배치 목표가 1번/{num_place_targets}번으로 리셋되었습니다."
                    )

                elif key.lower() == "c":
                    print("\n🛑 [정지 명령] 감속 정지 및 홈 복귀")
                    robot.stop()
                    set_conveyor_do(robot, False)
                    set_suction(robot, False)
                    set_camera_tool(robot)
                    state = State.RETURNING_HOME
                    state_entry_tick = total_ticks
                    robot.trapj(HOME_JOINT_DEG.copy())

                elif key.lower() == "s":
                    save_log_to_csv(data_log)
                    is_saved = True

                elif key.lower() == "q":
                    print("\n🚪 종료 신호 수신 -> 컨베이어 및 석션 정지 후 안전 종료")
                    set_conveyor_do(robot, False)
                    set_suction(robot, False)
                    break

            act_q = robot.actual_angles
            if act_q is not None and (
                last_act_q is None or not np.array_equal(act_q, last_act_q)
            ):
                last_act_q = act_q.copy()
                total_ticks += 1
                current_time += CONTROL_DT_SEC
                loop_wall_time = time.time()

                # hcr_robot.hpp 실시간 알람/충돌 상태 감시
                if state not in (
                    State.RECOVER_WAIT,
                    State.RECOVER_BACKTRACK,
                    State.RECOVER_HOME,
                ):
                    # 충돌 시 이전 5초 역주행을 위해 관절 각도 히스토리 기록
                    now_mono = time.monotonic()
                    if (now_mono - last_history_sample_t) >= COLLISION_HISTORY_SAMPLE_SEC:
                        joint_history.append((now_mono, act_q.copy()))
                        last_history_sample_t = now_mono
                        while (
                            joint_history
                            and (now_mono - joint_history[0][0]) > COLLISION_HISTORY_SEC
                        ):
                            joint_history.popleft()

                    alarm_status = check_robot_alarm(robot)
                    if alarm_status == "ESTOP":
                        robot.stop()
                        set_conveyor_do(robot, False)
                        set_suction(robot, False)
                        sys_state_pub.write(SystemState.ERROR)
                        ended_with_error = True
                        print("\n🛑 티치팬던트 비상정지 버튼 눌림 — SW 복구 불가 (종료)")
                        break
                    elif alarm_status == "COLLISION":
                        robot.stop()
                        set_conveyor_do(robot, False)
                        set_suction(robot, False)
                        set_camera_tool(robot)
                        recovery_count += 1
                        recover_wait_start = time.monotonic()
                        # 시퀀스 마무리 홈 복귀(RETURNING_HOME) 또는 IDLE에서는 바로 홈 복귀,
                        # 그 외 피킹/배치 진행 중 충돌 시에는 이전 ~5초 관절 각도 역주행 후 홈 복귀
                        recover_need_backtrack = state not in (
                            State.IDLE,
                            State.RETURNING_HOME,
                        )
                        recover_history_snapshot = (
                            list(joint_history) if recover_need_backtrack else []
                        )
                        state = State.RECOVER_WAIT
                        state_entry_tick = total_ticks
                        sys_state_pub.write(SystemState.ERROR)
                        mode_str = (
                            f"이전 {COLLISION_HISTORY_SEC:.0f}초 경로 역주행 후 홈 복귀"
                            if recover_need_backtrack
                            else "홈포인트 직접 복귀"
                        )
                        print(
                            f"\n🚨 충돌/안전 정지 감지! 자동 복구 #{recovery_count} 준비 ({RECOVERY_DELAY_SEC:.1f}s 대기 -> {mode_str})..."
                        )
                        continue

                # 현재 FSM 상태에 맞춰 SystemShm 상태 코드 동기화
                sys_state_pub.write_for_state(state)

                # TODO: 외부 비전/인식 모듈에서 타깃 좌표 수신 시 아래 값 갱신
                is_valid, xy_pos, det_ts, seq_id = False, None, 0.0, last_seq_id

                if is_valid and xy_pos is not None and seq_id != last_seq_id:
                    cand_x, cand_y = xy_pos
                    tracked_x, tracked_y = cand_x, cand_y
                    has_detected_ever = True
                    last_seq_id = seq_id
                    capture_ts = det_ts

                # -------------------------------------------------------------
                # 1. 카메라 추종 단계
                # -------------------------------------------------------------
                if state == State.FOLLOW_WITH_CAMERA:
                    target_tmat[:3, :3] = r_downward
                    target_tmat[0, 3] = tracked_x
                    target_tmat[1, 3] = tracked_y
                    target_tmat[2, 3] = cam_home_z

                    if has_detected_ever:
                        robot.trackl(
                            capture_timestamp=capture_ts,
                            pc_recv_timestamp=loop_wall_time,
                            target_tmat=target_tmat,
                            external_velocity=None,
                            track_kp=CAM_TRACK_KP,
                            attrj_kp=ATTRJ_KP,
                            max_linear_speed=MAX_LINEAR_SPEED,
                            task_kd=TASK_KD,
                            max_task_accel=CAM_MAX_TASK_ACCEL,
                            max_rot_accel=CAM_MAX_ROT_ACCEL,
                            auto_vertical=False,
                        )

                    cur_tcp_xyz = robot.cmd_tmat[:3, 3]
                    pos_err = np.linalg.norm(target_tmat[:3, 3] - cur_tcp_xyz)

                    if (
                        robot.is_tracking_velocity_ready()
                        and pos_err < 0.05
                        and has_detected_ever
                    ):
                        # [수정 3] 툴 전환 및 상태 전이만 수행 (중복 trackl 호출 제거)
                        set_suction_tool(robot)
                        target_tmat[2, 3] = pick_z
                        suction_on_time = None

                        print(
                            f"\n⬇️ [Step 2] 석션 Tool 전환 완료 -> 실시간 추종하며 Z={pick_z:.3f}m 하강 시작"
                        )
                        state = State.PICK_WITH_SUCTION

                # -------------------------------------------------------------
                # 2. 석션 실시간 추종 하강 및 Z축 도달 후 1.0초 추종 흡착 유지
                # -------------------------------------------------------------
                elif state == State.PICK_WITH_SUCTION:
                    target_tmat[:3, :3] = r_downward
                    target_tmat[0, 3] = tracked_x
                    target_tmat[1, 3] = tracked_y
                    target_tmat[2, 3] = pick_z

                    robot.trackl(
                        capture_timestamp=capture_ts,
                        pc_recv_timestamp=loop_wall_time,
                        target_tmat=target_tmat,
                        external_velocity=None,
                        track_kp=TRACK_KP,
                        attrj_kp=ATTRJ_KP,
                        max_linear_speed=MAX_LINEAR_SPEED,
                        task_kd=TASK_KD,
                        max_task_accel=MAX_TASK_ACCEL,
                        max_rot_accel=MAX_ROT_ACCEL,
                        auto_vertical=False,
                    )

                    cur_tcp_xyz = robot.cmd_tmat[:3, 3]
                    z_err = abs(cur_tcp_xyz[2] - pick_z)

                    if suction_on_time is None and z_err <= z_reach_tol:
                        set_suction(robot, True)
                        suction_on_time = current_time
                        print(
                            f"\n⏳ [Step 2-1] 석션 ON 완료 -> {suction_dwell_sec:.1f}초간 실시간 추종하며 흡착 유지"
                        )

                    if (
                        suction_on_time is not None
                        and (current_time - suction_on_time) >= suction_dwell_sec
                    ):
                        lift_z = pick_z + LIFT_HEIGHT_M
                        target_tmat[2, 3] = lift_z
                        print(
                            f"\n📦 [Step 3] {suction_dwell_sec:.1f}초 흡착 완료 -> 실시간 추종 유지하며 Z={lift_z:.3f}m 수직 상승 시작"
                        )
                        state = State.LIFT_AFTER_PICK

                # -------------------------------------------------------------
                # 3. 실시간 추종 유지하며 Z축 수직 상승 (trackl)
                # -------------------------------------------------------------
                elif state == State.LIFT_AFTER_PICK:
                    target_tmat[:3, :3] = r_downward
                    target_tmat[0, 3] = tracked_x
                    target_tmat[1, 3] = tracked_y
                    target_tmat[2, 3] = lift_z

                    robot.trackl(
                        capture_timestamp=capture_ts,
                        pc_recv_timestamp=loop_wall_time,
                        target_tmat=target_tmat,
                        external_velocity=None,
                        track_kp=TRACK_KP,
                        attrj_kp=ATTRJ_KP,
                        max_linear_speed=MAX_LINEAR_SPEED,
                        task_kd=TASK_KD,
                        max_task_accel=MAX_TASK_ACCEL,
                        max_rot_accel=MAX_ROT_ACCEL,
                        auto_vertical=False,
                    )

                    cur_tcp_xyz = robot.cmd_tmat[:3, 3]
                    if abs(cur_tcp_xyz[2] - lift_z) <= z_reach_tol:
                        robot.stop()
                        robot.trapj(PLACE_APPROACH_DEG.copy())
                        state = State.PLACE_APPROACH
                        state_entry_tick = total_ticks
                        print(
                            "\n⬆️ [Step 4] 상승 완료 -> 고정 어프로치(PLACE_APPROACH_DEG)로 이동 시작"
                        )

                # -------------------------------------------------------------
                # 4. 고정 어프로치 도달 (trapj) -> 현재 순서(place_idx)의 엔드포인트로 이동
                # -------------------------------------------------------------
                elif state == State.PLACE_APPROACH:
                    if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                        q_th=0.3, v_th=0.5
                    ):
                        target_drop_deg = PLACE_DROP_LIST[place_idx].copy()
                        robot.trapj(target_drop_deg)
                        state = State.PLACE_DROP
                        state_entry_tick = total_ticks
                        drop_off_time = None
                        print(
                            f"\n📍 [Step 5] 어프로치 도달 -> {place_idx + 1}번/{num_place_targets}번 엔드포인트로 하강 시작"
                        )

                # -------------------------------------------------------------
                # 5. 엔드포인트 도달 -> 석션 OFF -> 고정 어프로치로 복귀
                # -------------------------------------------------------------
                elif state == State.PLACE_DROP:
                    if drop_off_time is None:
                        if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                            q_th=0.3, v_th=0.5
                        ):
                            robot.stop()
                            set_suction(robot, False)
                            drop_off_time = current_time
                    elif (current_time - drop_off_time) >= drop_dwell_sec:
                        completed_slot = place_idx + 1
                        place_idx = (place_idx + 1) % num_place_targets
                        robot.trapj(PLACE_APPROACH_DEG.copy())
                        state = State.RETRACT_APPROACH
                        state_entry_tick = total_ticks
                        print(
                            f"\n📥 [Step 6] {completed_slot}번 엔드포인트 배치 완료 (석션 OFF) -> 고정 어프로치로 복귀 시작 (다음 목표: {place_idx + 1}번)"
                        )

                # -------------------------------------------------------------
                # 6. 고정 어프로치 복귀 완료 (trapj) -> 홈 포인트로 이동
                # -------------------------------------------------------------
                elif state == State.RETRACT_APPROACH:
                    if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                        q_th=0.3, v_th=0.5
                    ):
                        set_camera_tool(robot)
                        robot.trapj(HOME_JOINT_DEG.copy())
                        state = State.RETURNING_HOME
                        state_entry_tick = total_ticks
                        print(
                            "\n🏠 [Step 7] 어프로치 복귀 완료 -> 홈 포인트로 이동 시작"
                        )

                # -------------------------------------------------------------
                # 7. 홈 포인트 복귀 완료
                # -------------------------------------------------------------
                elif state == State.RETURNING_HOME:
                    if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                        q_th=0.3, v_th=0.5
                    ):
                        print(
                            f"\n✅ [사이클 완료] 홈 위치 도달 완료 (다음 배치 목표: {place_idx + 1}번/{num_place_targets}번 - SPACE로 재시작)"
                        )
                        set_conveyor_do(robot, False)
                        state = State.IDLE
                        sys_state_pub.write_for_state(state)
                        if data_log and not is_saved:
                            save_log_to_csv(data_log)
                            is_saved = True

                # -------------------------------------------------------------
                # 8. 충돌 후 안정화 대기 -> 소프트웨어 락 해제 -> (피킹 중 충돌이면 이전 5초 역주행, 아니면 바로 홈)
                # -------------------------------------------------------------
                elif state == State.RECOVER_WAIT:
                    if (time.monotonic() - recover_wait_start) >= RECOVERY_DELAY_SEC:
                        drain_alarms(robot)
                        print(
                            "\n🛠️  [자동 복구] 안전 설정 OFF → Servo ON → 복구 이동 준비"
                        )
                        if not robot.begin_safety_recovery(use_direct_teaching=False):
                            print("❌ 소프트웨어 락 해제 실패 — 안전을 위해 종료합니다.")
                            sys_state_pub.write(SystemState.ERROR)
                            ended_with_error = True
                            break
                        in_recovery = True

                        backtrack_wps = (
                            build_backtrack_waypoints(recover_history_snapshot, act_q)
                            if recover_need_backtrack
                            else []
                        )

                        if backtrack_wps:
                            print(
                                f"\n⏪ [자동 복구] 이전 {COLLISION_HISTORY_SEC:.0f}초 관절 각도 역주행 시작 (웨이포인트 {len(backtrack_wps)}개)"
                            )
                            if len(backtrack_wps) >= 2:
                                peak_vels = np.full(
                                    6, COLLISION_BACKTRACK_VEL_DEG, dtype=np.float64
                                )
                                peak_accs = np.full(
                                    6, COLLISION_BACKTRACK_ACC_DEG, dtype=np.float64
                                )
                                move_ok = robot.playj(
                                    backtrack_wps,
                                    peak_vels=peak_vels,
                                    peak_accs=peak_accs,
                                    p_gain=5.0,
                                )
                            else:
                                move_ok = robot.trapj(backtrack_wps[0]["q"].copy())

                            if not move_ok:
                                print("❌ 복구 역주행 명령 전송 실패")
                                sys_state_pub.write(SystemState.ERROR)
                                ended_with_error = True
                                break
                            recover_backtrack_start = time.monotonic()
                            state = State.RECOVER_BACKTRACK
                            state_entry_tick = total_ticks
                        else:
                            print("\n🏠 [자동 복구] 홈포인트로 직접 복귀 이동 시작")
                            if not robot.trapj(HOME_JOINT_DEG.copy()):
                                print("❌ 홈 복귀 TrapJ 명령 전송 실패")
                                sys_state_pub.write(SystemState.ERROR)
                                ended_with_error = True
                                break
                            state = State.RECOVER_HOME
                            state_entry_tick = total_ticks

                # -------------------------------------------------------------
                # 9. 충돌 복구 이전 5초 각도 역주행 완료 대기 -> 홈포인트 이동 시작
                # -------------------------------------------------------------
                elif state == State.RECOVER_BACKTRACK:
                    backtrack_done = (
                        total_ticks - state_entry_tick
                    ) > 15 and robot.goal_reached(q_th=0.5, v_th=1.0)
                    backtrack_timeout = (
                        time.monotonic() - recover_backtrack_start
                    ) >= COLLISION_BACKTRACK_TIMEOUT_SEC
                    if backtrack_done or backtrack_timeout:
                        if backtrack_timeout and not backtrack_done:
                            print(
                                "\n⚠️ [자동 복구] 역주행 타임아웃 -> 홈포인트 이동 전환"
                            )
                        else:
                            print(
                                "\n⏪ [자동 복구] 이전 5초 경로 역주행 완료 -> 홈포인트로 이동 시작"
                            )
                        robot.stop()
                        if not robot.trapj(HOME_JOINT_DEG.copy()):
                            print("❌ 홈 복귀 TrapJ 명령 전송 실패")
                            sys_state_pub.write(SystemState.ERROR)
                            ended_with_error = True
                            break
                        state = State.RECOVER_HOME
                        state_entry_tick = total_ticks

                # -------------------------------------------------------------
                # 10. 충돌 복구 홈포인트 도달 대기 -> 안전 설정 재활성화
                # -------------------------------------------------------------
                elif state == State.RECOVER_HOME:
                    if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                        q_th=0.5, v_th=1.0
                    ):
                        print(
                            "\n🏠 [충돌 홈 복귀 완료] 안전 설정 ON 및 충돌 상태 초기화"
                        )
                        if not robot.finish_safety_recovery(resume_rt=True):
                            print(
                                "❌ 안전 설정 재활성화 실패 — 안전 설정을 확인하세요!"
                            )
                            sys_state_pub.write(SystemState.ERROR)
                            ended_with_error = True
                            break
                        in_recovery = False
                        drain_alarms(robot)
                        joint_history.clear()
                        recover_history_snapshot = []
                        state = State.IDLE
                        sys_state_pub.write_for_state(state)
                        print(
                            f"\n🎉 [자동 복구 #{recovery_count} 완료] 홈 대기 전환 (SPACE로 재시작)"
                        )

                # 데이터 로깅
                cmd_tcp = (
                    robot.cmd_tmat[:3, 3] if robot.cmd_tmat is not None else np.zeros(3)
                )
                act_tcp = getattr(robot, "actual_tcp_pos", np.zeros(3))
                if not isinstance(act_tcp, (np.ndarray, list)) or len(act_tcp) < 3:
                    act_tcp = np.zeros(3)

                tgt_pos = target_tmat[:3, 3]
                vel_ready = int(robot.is_tracking_velocity_ready())

                data_log.append(
                    [
                        round(current_time, 4),
                        int(state),
                        place_idx + 1,
                        vel_ready,
                        round(tgt_pos[0], 5),
                        round(tgt_pos[1], 5),
                        round(tgt_pos[2], 5),
                        round(cmd_tcp[0], 5),
                        round(cmd_tcp[1], 5),
                        round(cmd_tcp[2], 5),
                        round(act_tcp[0], 5),
                        round(act_tcp[1], 5),
                        round(act_tcp[2], 5),
                        round(act_q[0], 3),
                        round(act_q[1], 3),
                        round(act_q[2], 3),
                        round(act_q[3], 3),
                        round(act_q[4], 3),
                        round(act_q[5], 3),
                    ]
                )

                # 터미널 상태 모니터링 (100ms 주기)
                if total_ticks % 100 == 0:
                    state_names = [
                        "IDLE",
                        "FOLLOW_CAM",
                        "PICK_SUCTION",
                        "LIFTING",
                        "PLACE_APPR",
                        "PLACE_DROP",
                        "RETRACT_APPR",
                        "RETURNING",
                        "RECOVER_WAIT",
                        "RECOVER_BACK",
                        "RECOVER_HOME",
                    ]
                    cur_tcp = robot.cmd_tmat[:3, 3]
                    tgt_p = target_tmat[:3, 3]
                    detect_str = "DETECT" if is_valid else "BLIND "
                    sys.stdout.write(
                        f"\r[{state_names[int(state)]:12s}|{detect_str}|Slot:{place_idx+1}/{num_place_targets}|Recov:{recovery_count}] "
                        f"Tgt: [{tgt_p[0]:.2f}, {tgt_p[1]:.2f}, {tgt_p[2]:.2f}] | "
                        f"TCP: [{cur_tcp[0]:.2f}, {cur_tcp[1]:.2f}, {cur_tcp[2]:.2f}] | Time: {current_time:.2f}s"
                    )
                    sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\n🛑 [Ctrl+C / 종료 신호] 비상 정지 감지")
    finally:
        if old_term_settings is not None:
            try:
                termios.tcsetattr(sys.stdin, termios.TCSAFLUSH, old_term_settings)
            except Exception:
                pass
        os.system("stty echo 2>/dev/null")

        if data_log and not is_saved:
            save_log_to_csv(data_log)

        print("\n⚙️ 로봇 및 하드웨어 안전 정리 중...")
        if robot_connected:
            set_conveyor_do(robot, False)
            set_suction(robot, False)
            robot.stop()

            if in_recovery:
                print("⚠️ 복구 진행 중 종료 감지 — 안전 설정 ON 강제 복원")
                robot.finish_safety_recovery(resume_rt=False)

            wait_end = time.monotonic() + 0.1
            while time.monotonic() < wait_end:
                pass

            if rt_connected:
                stop_wait_count = 0
                last_stop_q = None
                while stop_wait_count < 60:
                    act_q = robot.actual_angles
                    if act_q is not None and (
                        last_stop_q is None or not np.array_equal(act_q, last_stop_q)
                    ):
                        last_stop_q = act_q.copy()
                        stop_wait_count += 1

        if hasattr(robot, "stop_flange_udp"):
            try:
                robot.stop_flange_udp()
                udp_connected = False
                print("🔗 Flange UDP 스트리밍 중단 완료")
            except Exception as e:
                print(f"⚠️ Flange UDP 해제 예외: {e}")

        if servo_enabled:
            robot.servo_off()
        if rt_connected:
            robot.disconnect_rt()
        if robot_connected:
            robot.close_connection()

        if not ended_with_error:
            sys_state_pub.write(SystemState.IDLE)

        atexit.unregister(_cleanup_udp_only)
        print("🏁 시스템 및 컨베이어 완전 종료 완료")


if __name__ == "__main__":
    main()