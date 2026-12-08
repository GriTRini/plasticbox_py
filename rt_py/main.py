#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import atexit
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
SUCTION_TCP_POS = (0.0, 0.0, 0.285)  # C++ SUC_Z 기준 0.255m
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
TARGET_RX_TIMEOUT_SEC = 0.5  # 이 시간(초) 이내에 새 sequence_id가 수신되어야 타깃 수신 중으로 판단

# 기본 수직 하방(-Z) 회전 행렬 (C++ R_downward 기준)
R_DOWNWARD = np.array(
    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
)

# 충돌 감지 및 자동 복구 설정
COLLISION_SENSITIVITY: Optional[float] = 50.0  # 충돌 민감도 1~100% (1%=200N ~ 100%=20N, None이면 기존 설정 유지)
RECOVERY_DELAY_SEC = 1.00                      # 충돌 정지 후 락 해제 전 안정화 대기 시간 (초)
RECOVER_LIFT_Z_M = 0.600                       # 복구 시 이동할 안전 Z축 높이 (600mm = 0.600m)
RECOVER_LIFT_TIMEOUT_SEC = 5.0                 # 복구 Z축 상승 최대 대기 시간 (초)
RECOVERABLE_GROUPS = {"COLLISION_DETECTED", "SAFETY_VIOLATED"}

# 석션 디지털 출력 포트 번호
SUCTION_PINS = [3, 4, 5, 6]

# 조인트 설정 (단위: degree)
HOME_JOINT_DEG = np.array(
    [52.14, -129.7, -41.91, -121.63, 116.92, -43.49], dtype=np.float64
)

# 피킹 후 경유 포인트 (2번 -> 배치 위치, 복귀 시: 배치 위치 -> 2번 -> 홈)
PLACE_VIA2_DEG = np.array(
    [-77.45, -91.54, -92.29, -86.16, 90.0, -88.24], dtype=np.float64
)

# 6개 배치 엔드포인트 리스트 (1번 ~ 6번 목표)
PLACE_DROP_LIST = [
    np.array(
        [-83.35, -105.62, -131.1, -20.97, 98.34, -89.83], dtype=np.float64
    ),  # 1번 놓는곳
    np.array(
        [-85.38, -104.66, -119.64, -33.89, 98.35, -89.81], dtype=np.float64
    ),  # 2번 놓는곳
    np.array(
        [-84.04, -102.3, -126.66, -31.51, 117.2, -89.81], dtype=np.float64
    ),  # 3번 놓는곳
    np.array(
        [-84.78, -105.04, -117.41, -36.04, 116.67, -89.81], dtype=np.float64
    ),  # 4번 놓는곳
    np.array(
        [-84.14, -101.94, -127.05, -36.02, 131.62, -89.81], dtype=np.float64
    ),  # 5번 놓는곳
    np.array(
        [-86.24, -103.91, -115.79, -39.32, 129.76, -89.81], dtype=np.float64
    ),  # 6번 놓는곳
]

# Z축 리프트 및 제어 파라미터
LIFT_HEIGHT_M = 0.300  # 피킹 후 리프트 상승량 (30cm = 300mm)

CONTROL_DT_SEC = 0.001
CAM_TRACK_KP = 20.0  # 카메라 추종 시 Z축 출렁임 방지용 완화 게인
CAM_MAX_TASK_ACCEL = 1.2
CAM_MAX_ROT_ACCEL = 2.0

TRACK_KP = 40.0  # 석션 하강/상승 시 추종 게인
ATTRJ_KP = 150.0
MAX_LINEAR_SPEED = 0.9  # 컨베이어 속도(0.3m/s) 추격 여유 확보를 위해 0.5 -> 0.9 상향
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
    PICK_WITH_SUCTION = 2   # 2. 석션 전환 후 실시간 추종 하강 & Z 도달 후 1.0초 추종 흡착
    LIFT_AFTER_PICK = 3     # 3. 실시간 추종(trackl) 유지하며 Z축 수직 상승
    PLACE_VIA_2 = 4         # 4. 피킹 후 2번 경유 포인트(PLACE_VIA2_DEG) 이동
    PLACE_DROP = 5          # 5. 현재 순서의 엔드포인트(PLACE_DROP_LIST[idx]) 이동 후 석션 OFF
    RETRACT_VIA_2 = 6       # 6. 배치 후 2번 경유 포인트(PLACE_VIA2_DEG)로 후퇴
    RETURNING_HOME = 7      # 7. 2번 경유 포인트 도달 후 홈 포인트 복귀
    RECOVER_WAIT = 8        # 8. 충돌/안전 위반 감지 후 안정화 대기 -> 락 해제
    RECOVER_LIFT = 9        # 9. 충돌 복구: 안전 Z 높이(600mm = 0.600m)까지 수직 상승
    RECOVER_HOME = 10       # 10. 충돌 복구: 홈 포인트 이동 완료 대기 -> 안전 설정 재활성화


class SystemState(IntEnum):
    IDLE = 0
    SERVOING = 2
    PICKING = 3
    PLACING = 4
    ERROR = 5


# 내부 FSM 상태 -> system_shm 상태 코드 매핑
STATE_TO_SYSTEM_SHM = {
    State.IDLE: SystemState.IDLE,
    State.FOLLOW_WITH_CAMERA: SystemState.SERVOING,
    State.PICK_WITH_SUCTION: SystemState.PICKING,
    State.LIFT_AFTER_PICK: SystemState.PICKING,
    State.PLACE_VIA_2: SystemState.PLACING,
    State.PLACE_DROP: SystemState.PLACING,
    State.RETRACT_VIA_2: SystemState.PLACING,
    State.RETURNING_HOME: SystemState.PLACING,
    State.RECOVER_WAIT: SystemState.ERROR,
    State.RECOVER_LIFT: SystemState.ERROR,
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


def extract_target_rotation(rot_3x3: np.ndarray) -> np.ndarray:
    """
    공유 메모리 4x4 pose의 3x3 회전 행렬을 검증·정규직교화하여
    TCP 수직 하방(-Z) 기준 헤딩 회전이 적용된 3x3 회전 행렬을 반환합니다.
    - 이미 하방(-Z) 기준 회전(R[2,2] < -0.5)이면 그대로 사용
    - 물체 좌표계(+Z 상방, R[2,2] > 0.5)이면 R @ R_DOWNWARD로 하방 정렬 + 헤딩 유지
    - 그 외 비정상/미초기화 행렬은 R_DOWNWARD로 안전 폴백
    """
    R = np.asarray(rot_3x3, dtype=np.float64)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        return R_DOWNWARD.copy()

    det = float(np.linalg.det(R))
    if det < 0.5 or det > 1.5:
        return R_DOWNWARD.copy()
    if float(np.linalg.norm(R.T @ R - np.eye(3))) > 0.25:
        return R_DOWNWARD.copy()

    # SVD로 수치 오차 제거 (정규직교 SO(3) 보정)
    U, _, Vt = np.linalg.svd(R)
    R_clean = U @ Vt
    if np.linalg.det(R_clean) < 0.0:
        U[:, -1] *= -1.0
        R_clean = U @ Vt

    if R_clean[2, 2] < -0.5:
        return R_clean
    if R_clean[2, 2] > 0.5:
        return R_clean @ R_DOWNWARD

    # Z축이 수평에 가까운 특수 자세는 헤딩(Yaw)만 추출해 안전하게 하방 정렬
    yaw = float(np.arctan2(R_clean[1, 0], R_clean[0, 0]))
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ R_DOWNWARD


def parse_track_object(obj):
    """SystemShm.track().read() 결과(ObjectPose)에서 위치(XYZ), 3x3 회전 및 유효성을 확인합니다."""
    if obj is None or not obj.valid:
        return False, None, None, 0.0, -1

    raw_ts = (
        obj.timestamp_image if obj.timestamp_image > 0 else obj.timestamp_detected
    )
    if raw_ts > 1e16:
        ts_sec = raw_ts / 1e9
    elif raw_ts > 1e11:
        ts_sec = raw_ts / 1e6
    elif raw_ts > 1e8:
        ts_sec = raw_ts / 1e3
    else:
        ts_sec = float(raw_ts)

    pose = np.asarray(obj.pose, dtype=np.float64)
    if pose.shape != (4, 4):
        return False, None, None, 0.0, -1

    cand_x = float(pose[0, 3])
    cand_y = float(pose[1, 3])
    cand_z = float(pose[2, 3])

    if not np.isfinite(cand_x) or not np.isfinite(cand_y):
        return False, None, None, 0.0, -1
    if np.hypot(cand_x, cand_y) < 0.15:
        return False, None, None, 0.0, -1

    if not (WORKSPACE_X_LIMITS[0] <= cand_x <= WORKSPACE_X_LIMITS[1]):
        return False, None, None, 0.0, -1
    if not (WORKSPACE_Y_LIMITS[0] <= cand_y <= WORKSPACE_Y_LIMITS[1]):
        return False, None, None, 0.0, -1

    cand_rot = extract_target_rotation(pose[:3, :3])
    return True, (cand_x, cand_y, cand_z), cand_rot, ts_sec, int(obj.sequence_id)


def main():
    # config_rpc.ini의 상대경로(./log, ./kinematics)가 항상 rt_py 기준으로 동작하도록 작업 디렉터리 고정
    os.chdir(_RT_PY_DIR)

    # 1. SystemShm 연결 (실시간 로봇 상태 공유 + 타깃 트랙 수신)
    sys_shm = None
    sys_state_writer = None
    sys_track_reader = None
    try:
        sys_shm = SystemShm(
            shm_name=SYSTEM_SHM_NAME,
            is_owner=False,
            client_name=SYSTEM_SHM_CLIENT_NAME,
            timeout_ms=SYSTEM_SHM_TIMEOUT_MS,
        )
        sys_state_writer = sys_shm.state()
        sys_track_reader = sys_shm.track()
        print(
            f"🔗 [SystemShm 연결 완료] '{SYSTEM_SHM_NAME}' 상태 공유 및 트랙 타깃 수신 활성화."
        )
    except Exception as e:
        print(f"⚠️ [SystemShm 연결 실패 - 상태 공유/트랙 수신 비활성화]: {e}")
    sys_state_pub = SystemStatePublisher(sys_state_writer)

    # 2. 로봇 실시간 연결
    robot = Robot(model_name=MODEL_NAME, update_dt_ms=1)

    # C++(HcrRobot) 생성자가 등록한 SIGINT/SIGTERM 핸들러를 Python 핸들러로 재등록하여
    # Ctrl+C / kill(SIGTERM) / SIGHUP 강제종료 시에도 finally의 stop_flange_udp()가 반드시 실행되도록 보장
    shutting_down = False

    def _handle_termination_signal(signum, _frame):
        nonlocal shutting_down
        sig_name = signal.Signals(signum).name
        if shutting_down:
            # 이미 finally 정리(servo_off / disconnect_rt 등) 중이면 추가 KeyboardInterrupt를 발생시키지 않음
            return
        shutting_down = True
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
        recover_lift_start = 0.0
        recovery_count = 0

        state = State.IDLE
        sys_state_pub.write_for_state(state)
        current_time = 0.0

        r_downward = R_DOWNWARD.copy()

        cam_home_z = float(robot.cmd_tmat[2, 3])
        print(f" -> 홈 도달 완료. 카메라 Z 높이: {cam_home_z:.4f} m")

        target_tmat = np.eye(4, dtype=np.float64)
        target_tmat[:3, :3] = r_downward
        target_tmat[2, 3] = cam_home_z

        tracked_x = float(robot.cmd_tmat[0, 3])
        tracked_y = float(robot.cmd_tmat[1, 3])
        tracked_z = cam_home_z
        tracked_rot = r_downward.copy()
        capture_ts = time.time()
        last_seq_id = -1
        has_detected_ever = False
        last_target_rx_time: Optional[float] = None
        prev_target_receiving = False

        total_ticks = 0
        last_act_q = None

        print("\n" + "=" * 80)
        print("🎮 조작 안내:")
        print(
            f"  [SPACE] : 트래킹 시작 -> 흡착 -> 경유2 -> {num_place_targets}개 엔드포인트 순차 배치 -> 경유2 -> 홈 복귀"
        )
        print("  [R]     : 배치 목표 번호를 1번(1/6)으로 초기화")
        print("  [C]     : 비상 정지 -> 컨베이어/석션 정지 -> 홈 복귀 (CSV 자동 저장)")
        print("  [S]     : 현재 데이터 즉시 CSV 저장")
        print("  [Q]     : 종료 및 CSV 저장 (컨베이어/석션 자동 정지)")
        print("=" * 80 + "\n")

        while True:
            if is_key_pressed():
                key = sys.stdin.read(1)

                if key == " ":
                    # RETURNING_HOME에서 이미 홈 근처에 정지해 있는 경우에도 바로 재시작 가능하도록 보정
                    cur_q_chk = robot.actual_angles
                    near_home = (
                        cur_q_chk is not None
                        and float(np.linalg.norm(cur_q_chk - HOME_JOINT_DEG)) < 2.0
                    )
                    if state == State.IDLE or (
                        state == State.RETURNING_HOME and near_home
                    ):
                        robot.stop()
                        set_camera_tool(robot)
                        set_suction(robot, False)
                        set_conveyor_do(robot, True)

                        cam_home_z = float(robot.cmd_tmat[2, 3])
                        tracked_rot = r_downward.copy()
                        target_tmat[:3, :3] = tracked_rot
                        target_tmat[2, 3] = cam_home_z
                        has_detected_ever = False
                        last_seq_id = -1
                        last_target_rx_time = None
                        prev_target_receiving = False
                        suction_on_time = None
                        drop_off_time = None
                        is_saved = False

                        print(
                            f"\n🚀 [Step 1] 카메라 TCP로 참외 추종 시작 (다음 배치 목표: {place_idx + 1}번/{num_place_targets}번)"
                        )
                        state = State.FOLLOW_WITH_CAMERA
                    else:
                        print(
                            f"\n⚠️ [SPACE 무시] 현재 상태({state.name})가 IDLE이 아닙니다. 취소 후 홈 복귀하려면 [C]를 누르세요."
                        )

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
                    State.RECOVER_LIFT,
                    State.RECOVER_HOME,
                ):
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
                        state = State.RECOVER_WAIT
                        state_entry_tick = total_ticks
                        sys_state_pub.write(SystemState.ERROR)
                        print(
                            f"\n🚨 충돌/안전 정지 감지! 자동 복구 #{recovery_count} 준비 ({RECOVERY_DELAY_SEC:.1f}s 대기 -> Z={RECOVER_LIFT_Z_M:.3f}m 상승 후 홈 복귀)..."
                        )
                        continue

                # 현재 FSM 상태에 맞춰 SystemShm 상태 코드 동기화
                sys_state_pub.write_for_state(state)

                # SystemShm track()에서 실시간 타깃 포즈(위치 + 3x3 회전) 수신 및 수신 여부 판단
                if sys_track_reader is not None:
                    track_obj = sys_track_reader.read()
                    is_valid, xyz_pos, cand_rot, det_ts, seq_id = parse_track_object(
                        track_obj
                    )
                else:
                    is_valid, xyz_pos, cand_rot, det_ts, seq_id = (
                        False,
                        None,
                        None,
                        0.0,
                        last_seq_id,
                    )

                if is_valid and xyz_pos is not None and seq_id != last_seq_id:
                    tracked_x, tracked_y, tracked_z = xyz_pos
                    if cand_rot is not None:
                        tracked_rot = cand_rot.copy()
                    has_detected_ever = True
                    last_seq_id = seq_id
                    capture_ts = det_ts
                    last_target_rx_time = loop_wall_time

                is_target_receiving = (
                    last_target_rx_time is not None
                    and (loop_wall_time - last_target_rx_time) <= TARGET_RX_TIMEOUT_SEC
                )
                if is_target_receiving != prev_target_receiving:
                    prev_target_receiving = is_target_receiving
                    if is_target_receiving:
                        yaw_deg = float(
                            np.rad2deg(np.arctan2(tracked_rot[1, 0], tracked_rot[0, 0]))
                        )
                        print(
                            f"\n📡 [Target 수신 시작] seq={last_seq_id} | "
                            f"XYZ=({tracked_x:.3f}, {tracked_y:.3f}, {tracked_z:.3f}) | "
                            f"Heading={yaw_deg:+.1f}°"
                        )
                    else:
                        print(
                            f"\n⚠️ [Target 미수신] {TARGET_RX_TIMEOUT_SEC:.1f}s 이상 새 타깃 데이터 없음 (마지막 seq={last_seq_id})"
                        )

                # -------------------------------------------------------------
                # 1. 카메라 추종 단계
                # -------------------------------------------------------------
                if state == State.FOLLOW_WITH_CAMERA:
                    target_tmat[:3, :3] = tracked_rot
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
                        and is_target_receiving
                    ):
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
                    target_tmat[:3, :3] = tracked_rot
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
                # 3. 실시간 추종 유지하며 Z축 수직 상승 (trackl) -> 2번 경유 포인트 이동
                # -------------------------------------------------------------
                elif state == State.LIFT_AFTER_PICK:
                    target_tmat[:3, :3] = tracked_rot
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
                        robot.trapj(PLACE_VIA2_DEG.copy())
                        state = State.PLACE_VIA_2
                        state_entry_tick = total_ticks
                        print(
                            "\n⬆️ [Step 4] 상승 완료 -> 2번 경유 포인트(PLACE_VIA2_DEG)로 이동 시작"
                        )

                # -------------------------------------------------------------
                # 4. 2번 경유 포인트 도달 (trapj) -> 현재 순서(place_idx)의 엔드포인트로 이동
                # -------------------------------------------------------------
                elif state == State.PLACE_VIA_2:
                    if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                        q_th=0.5, v_th=0.8
                    ):
                        target_drop_deg = PLACE_DROP_LIST[place_idx].copy()
                        robot.trapj(target_drop_deg)
                        state = State.PLACE_DROP
                        state_entry_tick = total_ticks
                        drop_off_time = None
                        print(
                            f"\n📍 [Step 5] 2번 경유 도달 -> {place_idx + 1}번/{num_place_targets}번 놓는 곳으로 하강 시작"
                        )

                # -------------------------------------------------------------
                # 5. 엔드포인트 도달 -> 석션 OFF -> 2번 경유 포인트로 후퇴
                # -------------------------------------------------------------
                elif state == State.PLACE_DROP:
                    if drop_off_time is None:
                        if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                            q_th=0.5, v_th=0.8
                        ):
                            robot.stop()
                            set_suction(robot, False)
                            drop_off_time = current_time
                    elif (current_time - drop_off_time) >= drop_dwell_sec:
                        completed_slot = place_idx + 1
                        place_idx = (place_idx + 1) % num_place_targets
                        robot.trapj(PLACE_VIA2_DEG.copy())
                        state = State.RETRACT_VIA_2
                        state_entry_tick = total_ticks
                        print(
                            f"\n📥 [Step 6] {completed_slot}번 놓는 곳 배치 완료 (석션 OFF) -> 2번 경유 포인트로 복귀 시작 (다음 목표: {place_idx + 1}번)"
                        )

                # -------------------------------------------------------------
                # 6. 2번 경유 포인트 복귀 완료 (trapj) -> 홈 포인트로 이동
                # -------------------------------------------------------------
                elif state == State.RETRACT_VIA_2:
                    if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                        q_th=0.5, v_th=0.8
                    ):
                        set_camera_tool(robot)
                        robot.trapj(HOME_JOINT_DEG.copy())
                        state = State.RETURNING_HOME
                        state_entry_tick = total_ticks
                        print(
                            "\n🏠 [Step 7] 2번 경유 복귀 완료 -> 홈 포인트로 이동 시작"
                        )

                # -------------------------------------------------------------
                # 7. 홈 포인트 복귀 완료
                # -------------------------------------------------------------
                elif state == State.RETURNING_HOME:
                    if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                        q_th=1.0, v_th=1.0
                    ):
                        robot.stop()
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
                # 9. 충돌 후 안정화 대기 -> 소프트웨어 락 해제 -> 안전 Z 높이(600mm) 상승
                # -------------------------------------------------------------
                elif state == State.RECOVER_WAIT:
                    if (time.monotonic() - recover_wait_start) >= RECOVERY_DELAY_SEC:
                        drain_alarms(robot)
                        print(
                            f"\n🛠️  [자동 복구] 안전 설정 OFF → Servo ON → Z={RECOVER_LIFT_Z_M:.3f}m 상승 확인"
                        )
                        if not robot.begin_safety_recovery(use_direct_teaching=False):
                            print("❌ 소프트웨어 락 해제 실패 — 안전을 위해 종료합니다.")
                            sys_state_pub.write(SystemState.ERROR)
                            ended_with_error = True
                            break
                        in_recovery = True

                        cur_tmat = robot.cmd_tmat.copy()
                        cur_z = float(cur_tmat[2, 3])
                        if cur_z < (RECOVER_LIFT_Z_M - 0.01):
                            lift_tmat = cur_tmat.copy()
                            lift_tmat[2, 3] = RECOVER_LIFT_Z_M
                            print(
                                f"\n⬆️  [자동 복구] 안전 Z높이로 수직 상승 시작: {cur_z:.3f}m -> {RECOVER_LIFT_Z_M:.3f}m"
                            )
                            if not robot.attrl(
                                lift_tmat, kp=40.0, attrj_kp=150.0, target_speed=0.15
                            ):
                                print("❌ 복구 Z축 상승 attrl 명령 전송 실패")
                                sys_state_pub.write(SystemState.ERROR)
                                ended_with_error = True
                                break
                            recover_lift_start = time.monotonic()
                            state = State.RECOVER_LIFT
                            state_entry_tick = total_ticks
                        else:
                            print(
                                f"\n🏠 [자동 복구] 현재 높이({cur_z:.3f}m) 충분 -> 홈포인트로 이동 시작"
                            )
                            if not robot.trapj(HOME_JOINT_DEG.copy()):
                                print("❌ 홈 복귀 TrapJ 명령 전송 실패")
                                sys_state_pub.write(SystemState.ERROR)
                                ended_with_error = True
                                break
                            state = State.RECOVER_HOME
                            state_entry_tick = total_ticks

                # -------------------------------------------------------------
                # 10. 충돌 복구 안전 Z 높이(0.600m) 상승 완료 대기 -> 홈포인트 이동 시작
                # -------------------------------------------------------------
                elif state == State.RECOVER_LIFT:
                    cur_z = float(robot.cmd_tmat[2, 3])
                    lift_done = abs(cur_z - RECOVER_LIFT_Z_M) <= 0.01
                    lift_timeout = (
                        time.monotonic() - recover_lift_start
                    ) >= RECOVER_LIFT_TIMEOUT_SEC
                    if (total_ticks - state_entry_tick) > 15 and (
                        lift_done or lift_timeout
                    ):
                        if lift_timeout and not lift_done:
                            print(
                                f"\n⚠️ [자동 복구] Z축 상승 타임아웃 (현재 Z={cur_z:.3f}m) -> 홈포인트 이동 전환"
                            )
                        else:
                            print(
                                f"\n⬆️  [자동 복구] 안전 Z높이 도달 (Z={cur_z:.3f}m) -> 홈포인트로 이동 시작"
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
                # 11. 충돌 복구 홈포인트 도달 대기 -> 안전 설정 재활성화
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
                        "PLACE_VIA2",
                        "PLACE_DROP",
                        "RETRACT_VIA2",
                        "RETURNING",
                        "RECOVER_WAIT",
                        "RECOVER_LIFT",
                        "RECOVER_HOME",
                    ]
                    cur_tcp = robot.cmd_tmat[:3, 3]
                    tgt_p = target_tmat[:3, 3]
                    detect_str = "TGT:OK  " if is_target_receiving else "TGT:NONE"
                    yaw_deg = float(
                        np.rad2deg(np.arctan2(tracked_rot[1, 0], tracked_rot[0, 0]))
                    )
                    sys.stdout.write(
                        f"\r[{state_names[int(state)]:12s}|{detect_str}|Slot:{place_idx+1}/{num_place_targets}|Recov:{recovery_count}] "
                        f"Tgt: [{tgt_p[0]:.2f}, {tgt_p[1]:.2f}, {tgt_p[2]:.2f}] Yaw:{yaw_deg:+5.1f}° | "
                        f"TCP: [{cur_tcp[0]:.2f}, {cur_tcp[1]:.2f}, {cur_tcp[2]:.2f}] | Time: {current_time:.2f}s"
                    )
                    sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\n🛑 [Ctrl+C / 종료 신호] 비상 정지 감지")
    finally:
        shutting_down = True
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
            try:
                robot.servo_off()
            except Exception as e:
                print(f"⚠️ Servo OFF 예외: {e}")
        if rt_connected:
            try:
                robot.disconnect_rt()
            except Exception as e:
                print(f"⚠️ RT 연결 해제 예외: {e}")
        if robot_connected:
            try:
                robot.close_connection()
            except Exception as e:
                print(f"⚠️ 로봇 연결 해제 예외: {e}")

        if not ended_with_error:
            sys_state_pub.write(SystemState.IDLE)

        atexit.unregister(_cleanup_udp_only)
        print("🏁 시스템 및 컨베이어 완전 종료 완료")


if __name__ == "__main__":
    main()
