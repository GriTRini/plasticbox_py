import numpy as np
import numpy.typing as npt
from typing import Optional, List, Dict, Any, Tuple
import rt_bind as _rtb


def create_robot(model_name: str = "m1013"):
    """
    C++ RobotFactory를 호출하여 모델에 맞는 로봇 인스턴스를 생성합니다.
    """
    return _rtb.create_robot(model_name)


class Robot:
    """
    Doosan(DSR) 및 Hanwha(HCR) 로봇 통합 실시간 제어를 위한 Python 인터페이스.
    하드웨어 센서 실측치(actual)와 궤적 생성 엔진 지령치(Command)를 명확히 분리하여 제공합니다.
    """

    def __init__(self, model_name: str = "m1013", update_dt_ms: int = 1):
        """
        로봇 객체를 초기화하고, 모델명에 맞는 C++ RobotBase 인스턴스를 생성합니다.
        
        Args:
            model_name: 로봇 모델 이름 ("m1013", "hcr14" 등)
            update_dt_ms: 제어 루프 주기 [ms] (기본값: 1ms)
        """
        self.model_name = model_name.lower()
        self._impl = _rtb.create_robot(model_name)

    # ==============================================================
    # 🔌 연결 및 하드웨어 제어 API
    # ==============================================================

    def open_connection(self, ip: str = "192.168.1.30", port: int = 12345) -> bool:
        """로봇 컨트롤러와 TCP/IP 기본 통신을 연결합니다."""
        return self._impl.open_connection(ip, port)
    
    def close_connection(self) -> bool:
        """로봇 컨트롤러와의 TCP/IP 연결을 해제합니다."""
        return self._impl.close_connection()

    def connect_rt(self, ip: str = "192.168.1.30", port: int = 12347) -> bool:
        """고속 실시간 제어를 위한 RT(UDP) 제어 모드를 활성화합니다."""
        return self._impl.connect_rt(ip, port)

    def disconnect_rt(self) -> bool:
        """실시간 제어 RT(UDP) 통신을 중단하고 해제합니다."""
        return self._impl.disconnect_rt()

    def servo_on(self) -> bool:
        """로봇의 서보 모터를 켜고 제어 루프 타이머를 시작합니다."""
        return self._impl.servo_on()

    def servo_off(self) -> bool:
        """제어 루프 타이머를 정지하고 서보 모터를 안전하게 끕니다."""
        return self._impl.servo_off()

    def set_digital_output(self, index: int, value: bool):
        """컨트롤 박스의 디지털 출력(DO) 포트를 제어합니다."""
        self._impl.set_digital_output(index, value)

    def get_digital_input(self, index: int) -> bool:
        """컨트롤 박스의 디지털 입력(DI) 상태를 읽어옵니다."""
        return self._impl.get_digital_input(index)

    # ==============================================================
    # 📡 RTSS UDP 스트리밍 브릿지 제어 API (HCR)
    # ==============================================================

    def conn_flange_udp(
        self,
        rtss_ip: str,
        rtss_port: int = 9000,
        rtss_hz: int = 500,
    ) -> bool:
        """
        로봇 제어기(HCR)가 지정된 IP:포트로 RTSS UDP 패킷을 직접 송신하도록 설정합니다.
        C++ 내부에서는 해당 UDP 포트를 바인딩하지 않으므로, 외부 프로세스(Python 등)가
        해당 포트를 직접 수신하여 플랜지/로봇 상태 데이터를 활용할 수 있습니다.

        Args:
            rtss_ip: RTSS UDP 패킷을 수신할 대상 PC IP (예: "192.168.100.2")
            rtss_port: RTSS UDP 수신 포트 (기본값: 9000)
            rtss_hz: RTSS 송신 주기 Hz (기본값: 500)
        """
        if not rtss_ip or not isinstance(rtss_ip, str):
            raise ValueError("수신 IP(rtss_ip)를 유효한 문자열로 지정해야 합니다.")

        return self._impl.conn_flange_udp(rtss_ip, rtss_port, rtss_hz)

    def stop_flange_udp(self) -> None:
        """
        실행 중인 RTSS UDP 스트리밍을 중단합니다.
        """
        self._impl.stop_flange_udp()

    # ==============================================================
    # 🔧 도구(Tool) 파라미터 및 안전 설정 API
    # ==============================================================
    
    def add_tool(self, name: str, weight: float, cog: List[float], inertia: List[float]) -> bool:
        """새로운 툴(End-Effector) 동역학 스펙을 컨트롤러에 등록합니다."""
        return self._impl.add_tool(name, weight, cog, inertia)

    def set_tool(self, name: str) -> bool:
        """등록된 툴을 활성화하여 동역학(Dynamics) 모델에 적용합니다."""
        return self._impl.set_tool(name)

    def del_tool(self, name: str) -> bool:
        """등록된 툴 정보를 제어기 목록에서 삭제합니다."""
        return self._impl.del_tool(name)

    def change_collision_sensitivity(self, sensitivity: float) -> bool:
        """
        충돌 감지 민감도(Sensitivity)를 1~100(%) 스케일로 변경합니다. (DSR/HCR 공통, 숫자가 클수록 민감)
        HCR의 경우 1~100%를 TCP 합력 임계치 200N~20N으로 선형 변환하여 적용합니다.
        """
        return self._impl.change_collision_sensitivity(sensitivity)

    def set_safety_limit(self, enable: bool) -> bool:
        """
        로봇 안전 설정(Safety Limit)을 활성화/비활성화합니다. (HCR 지원)
        충돌 또는 안전 영역 침범 복구 시에만 임시로 False로 전환하고, 복귀 후 반드시 True로 복원해야 합니다.
        """
        return self._impl.set_safety_limit(enable)

    def set_direct_teaching(self, enable: bool) -> bool:
        """
        로봇 직접교시(Direct Teaching) 모드를 ON/OFF 합니다. (HCR 지원)
        ON 시 실시간 Joint Chaser를 중지하며, OFF 시 Actual-Command 동기화를 자동 수행합니다.
        """
        return self._impl.set_direct_teaching(enable)

    def begin_safety_recovery(self, use_direct_teaching: bool = True) -> bool:
        """
        충돌 정지 또는 안전 영역 침범 시 소프트웨어 락 해제 및 복구 모드로 진입합니다. (HCR 지원)
        (주의: 티치팬던트 물리적 비상정지 버튼이 눌린 경우 버튼을 먼저 해제해야 합니다.)

        수행 순서:
            1) 실시간 Joint Chaser 중지 (활성 상태인 경우)
            2) 안전 설정 OFF (clink_rpc_robot_safety_limit_switch_set)
            3) Servo ON (clink_rpc_robot_servo_switch_set)
            4) use_direct_teaching=True 시 직접교시 ON (clink_rpc_robot_direct_teaching_switch_set)
        """
        return self._impl.begin_safety_recovery(use_direct_teaching)

    def finish_safety_recovery(self, resume_rt: bool = True) -> bool:
        """
        안전 위치 복귀 완료 후 복구 모드를 종료하고 안전 설정을 재활성화합니다. (HCR 지원)

        수행 순서:
            1) 직접교시 OFF (켜져 있는 경우)
            2) 안전 설정 ON (필수)
            3) 현재 위치 기준 Actual-Command 및 궤적 생성기 동기화
            4) resume_rt=True 이고 RT 연결 상태인 경우 Joint Chaser 재개
        """
        return self._impl.finish_safety_recovery(resume_rt)

    # ==============================================================
    # 🚨 모니터링 및 알람 API
    # ==============================================================
    
    def pop_alarm(self) -> Optional[_rtb.RobotAlarm]:
        """수신된 로봇 알람(Error/Warning)을 큐에서 하나 꺼내옵니다. (없으면 None)"""
        return self._impl.pop_alarm()

    def get_actual_flange_state(self, verbose: bool = False) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        하드웨어 센서에서 플랜지 실시간 데이터가 정상 수신 중인지 확인하고 스냅샷을 반환합니다.
        """
        state = self._impl.get_actual_flange_state()
        if state is None:
            if verbose:
                print("❌ [Flange State] 수신 실패 (RT 미연결 또는 패킷 미수신)")
            return False, None

        ts = getattr(state, "timestamp_us", getattr(state, "timestamp", 0))

        data = {
            "timestamp_us": int(ts),
            "pose": [round(val, 4) for val in state.pose.tolist()]
        }
        if verbose:
            print(f"✅ [Flange State] 정상 작동 중 | Time: {data['timestamp_us']} us | Pose: {data['pose']}")

        return True, data

    # ==============================================================
    # 🚀 궤적 제어 API (Movement Commands)
    # ==============================================================

    def set_tcp(self, x: float, y: float, z: float, r: float, p: float, yaw: float):
        """TCP(Tool Center Point) 오프셋을 설정합니다. (단위: m, deg)"""
        self._impl.set_tcp(x, y, z, r, p, yaw)

    def trapj(self, goal_q: npt.NDArray) -> bool:
        """관절 공간 사다리꼴 속도 프로파일 궤적 이동 명령 (Non-blocking)"""
        return self._impl.trapj(goal_q)

    def playj(self, waypoints: List[Dict[str, Any]], 
              peak_vels: Optional[npt.NDArray] = None, 
              peak_accs: Optional[npt.NDArray] = None, 
              p_gain: float = 5.0) -> bool:
        """다중 관절 웨이포인트를 멈춤 없이 유선형으로 연속 이동하는 제어 명령."""
        return self._impl.playj(waypoints, peak_vels, peak_accs, p_gain)

    def playl(self, waypoints: List[Dict[str, Any]], 
              peak_vels: Optional[npt.NDArray] = None, 
              peak_accs: Optional[npt.NDArray] = None, 
              p_gain: float = 10.0) -> bool:
        """Task Space(작업 공간)의 다중 데카르트 포즈를 완벽한 직선으로 연속 이동하는 제어 명령."""
        return self._impl.playl(waypoints, peak_vels, peak_accs, p_gain)

    def attrl(self, goal_tmat: npt.NDArray, kp: float = 50.0, attrj_kp: float = 150.0, target_speed: float = 0.20, auto_vertical: bool = True) -> bool:
        """작업 공간 어트랙터 기반 데카르트 이동 명령"""
        return self._impl.attrl(goal_tmat, kp, attrj_kp, target_speed, auto_vertical)

    # 🌟 [신규 추가] 실시간 타겟 추종 TRACKL 및 블라인드 모드 제어 API
    def trackl(self, 
               capture_timestamp: float, 
               pc_recv_timestamp: float, 
               target_tmat: npt.NDArray,
               external_velocity: Optional[npt.NDArray] = None,
               track_kp: float = 45.0, 
               attrj_kp: float = 150.0, 
               max_linear_speed: float = 1.0,
               task_kd: float = 1.2, 
               max_task_accel: float = 2.5, 
               max_rot_accel: float = 5.0, 
               auto_vertical: bool = False) -> bool:
        """
        타임스탬프 동기화 기반 실시간 타겟 추종 궤적 제어 명령.
        
        Args:
            capture_timestamp: 카메라 센서 프레임 캡처 타임스탬프 (초 단위 부동소수점)
            pc_recv_timestamp: 호스트 PC 수신 타임스탬프 (초 단위 부동소수점)
            target_tmat: 베이스 좌표계 기준 목표물 4x4 변환 행렬
            external_velocity: (옵션) 외부 칼만 필터 또는 컨베이어 엔코더 기반 6D 속도 벡터 [vx, vy, vz, wx, wy, wz]
            track_kp: 작업 공간 위치 추종 비례 게인 (기본값: 45.0)
            attrj_kp: 관절 공간 어트랙터 게인 (기본값: 150.0)
            max_linear_speed: 최대 추종 선속도 [m/s] (기본값: 1.0)
            task_kd: 속도 오차 댐핑 게인 (기본값: 1.2)
            max_task_accel: 작업 공간 최대 가속도 한계 [m/s^2] (기본값: 2.5)
            max_rot_accel: 작업 공간 최대 각가속도 한계 [rad/s^2] (기본값: 5.0)
            auto_vertical: True 설정 시 수신된 회전을 무시하고 수직 하방(-Z)으로 강제 정렬 (기본값: False)
        """
        return self._impl.trackl(
            capture_timestamp, pc_recv_timestamp, target_tmat,
            external_velocity, track_kp, attrj_kp, max_linear_speed,
            task_kd, max_task_accel, max_rot_accel, auto_vertical
        )

    def is_tracking_velocity_ready(self) -> bool:
        """타겟 추종 시 속도 추정 필터가 수렴했거나 외부 속도 주입이 완료되었는지 확인합니다."""
        return self._impl.is_tracking_velocity_ready()

    def set_blind_tracking(self, enable: bool) -> None:
        """
        피킹 하강 진입 시 카메라 오측정/가림을 방지하기 위해 비전 갱신을 차단하고 
        마지막 추정 속도로 등속 외삽을 유지하도록 설정합니다.
        """
        self._impl.set_blind_tracking(enable)

    def add_tracking_target_offset(self, d_pos: npt.NDArray) -> None:
        """
        트래킹 중인 타겟 좌표에 작업 공간 상대 오프셋 [dx, dy, dz]을 가산합니다 (하강 피킹 및 리프트용).
        """
        self._impl.add_tracking_target_offset(d_pos)

    def manual(self,
               throttle: float,
               yaw: float,
               pitch: float,
               roll: float,
               max_linear_speed: float = 0.25,
               max_yaw_speed: float = 0.8,
               heading_frame: bool = False,
               attrj_kp: float = 150.0,
               max_task_accel: float = 1.2,
               max_rot_accel: float = 2.5,
               cmd_timeout: float = 0.25,
               rot_roll: float = 0.0,
               rot_pitch: float = 0.0) -> bool:
        """
        6축(위치 X/Y/Z + 자세 Roll/Pitch/Yaw) 실시간 TCP 직접 조종(Manual) 모드.

        Args:
            throttle: Z축 상하 [-1, +1] (+상승 +Z / -하강 -Z)
            yaw: Z축 헤딩 회전 [-1, +1] (+좌회전 +Rz / -우회전 -Rz)
            pitch: X축 전진/후진 [-1, +1] (+전진 +X / -후진 -X)
            roll: Y축 좌/우 이동 [-1, +1] (+우측 -Y / -좌측 +Y)
            max_linear_speed: 최대 선속도 [m/s] (기본값: 0.25)
            max_yaw_speed: 최대 회전 각속도 [rad/s] (기본값: 0.8)
            heading_frame: False=Base 좌표계 기준, True=현재 TCP Yaw 헤딩 기준
            cmd_timeout: 입력 미수신 시 자동 정지 타임아웃 [s] (기본값: 0.25)
            rot_roll: TCP Roll(Rx) 회전 [-1, +1] (기본값: 0.0)
            rot_pitch: TCP Pitch(Ry) 회전 [-1, +1] (기본값: 0.0)
        """
        return self._impl.manual(
            throttle, yaw, pitch, roll,
            max_linear_speed, max_yaw_speed, heading_frame,
            attrj_kp, max_task_accel, max_rot_accel, cmd_timeout,
            rot_roll, rot_pitch
        )

    def align_to_floor(self, yaw_deg: float = 0.0, kp: float = 100.0) -> bool:
        """현재 위치를 유지하며 TCP 방향을 바닥 수직(-Z) 방향으로 정렬합니다."""
        return self._impl.align_to_floor(yaw_deg, kp)

    def align_to_front(self, kp: float = 100.0) -> bool:
        """현재 위치를 유지하며 TCP 방향을 정면 수평 방향으로 정렬합니다."""
        return self._impl.align_to_front(kp)

    def stop(self):
        """궤적 생성을 중단하고 로봇을 즉시 정지시킵니다."""
        self._impl.stop()

    def solve_forward(self, q: npt.NDArray) -> npt.NDArray[np.float64]:
        """입력한 관절 각도(q)에 대한 순기구학 변환행렬(4x4)을 계산합니다."""
        return self._impl.solve_forward(q)

    def goal_reached(self, 
                     q_th: Optional[float] = 2.0, 
                     p_th: Optional[float] = 0.002, 
                     r_th: Optional[float] = 3.0, 
                     v_th: Optional[float] = None) -> bool:
        """로봇이 목표 지점에 도달하고 물리적으로 완전히 안착(Settling)했는지 확인합니다."""
        return self._impl.goal_reached(q_th, p_th, r_th, v_th)

    # ==============================================================
    # 📊 하드웨어 실측치 모니터링 API (actual Measurements)
    # ==============================================================

    @property
    def actual_angles(self) -> Optional[npt.NDArray[np.float64]]:
        """실제 하드웨어 엔코더 피드백 관절 각도 [deg]"""
        return self._impl.actual_angles

    @property
    def actual_angvels(self) -> Optional[npt.NDArray[np.float64]]:
        """실제 하드웨어 엔코더 피드백 관절 각속도 [deg/s]"""
        return self._impl.actual_angvels

    @property
    def actual_torque(self) -> Optional[npt.NDArray[np.float64]]:
        """실제 하드웨어 관절 토크 피드백 [Nm]"""
        return self._impl.actual_torque

    @property
    def actual_flange_state(self) -> Optional[_rtb.RobotFlangeState]:
        """실제 하드웨어 플랜지 포즈 및 타임스탬프 원본 객체"""
        return self._impl.actual_flange_state

    # ==============================================================
    # 🎯 궤적 생성기 계산 지령치 API (Command / Trajectory Target)
    # ==============================================================

    @property
    def cmd_angles(self) -> npt.NDArray[np.float64]:
        """현재 궤적 생성기(TrajGenerator) 계산 지령 관절 각도 [deg]"""
        return self._impl.cmd_angles

    @property
    def cmd_tmat(self) -> npt.NDArray[np.float64]:
        """현재 궤적 생성기(TrajGenerator) 계산 지령 TCP 포즈 행렬 (4x4)"""
        return self._impl.cmd_tmat

    @property
    def cmd_flange_tmat(self) -> npt.NDArray[np.float64]:
        """현재 궤적 생성기(TrajGenerator) 계산 지령 플랜지 포즈 행렬 (4x4)"""
        return self._impl.cmd_flange_tmat

    @property
    def jmat(self) -> npt.NDArray[np.float64]:
        """현재 지령 자세에서의 기구학적 자코비안 행렬 (6x6)"""
        return self._impl.jmat

    @property
    def task_vel(self) -> npt.NDArray[np.float64]:
        """현재 궤적 지령 작업 공간(Task space) 속도 벡터 (6x1)"""
        return self._impl.task_vel