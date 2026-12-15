import numpy as np
import numpy.typing as npt
from typing import Optional, List, Dict, Any
import rt_bind as _rtb


class RobotModel(_rtb.RobotModel):
    """
    로봇 기구학 모델 정보를 관리하는 클래스 (물리적 연결 없음)
    """
    def __init__(self, model_name: str):
        super().__init__(model_name)


class TrajGenerator(_rtb.TrajGenerator):
    """
    순수 시뮬레이션용 궤적 생성기 인터페이스.
    하드웨어 연결 없이 파이썬에서 update(dt)를 직접 호출하여 실시간 궤적을 연산합니다.
    """
    
    def __init__(self):
        super().__init__()

    def initialize(self, model: RobotModel, q: npt.NDArray, dq: npt.NDArray, ddq: npt.NDArray):
        """궤적 엔진을 특정 상태(각도, 속도, 가속도)로 초기화합니다."""
        super().initialize(model, q, dq, ddq)

    def update(self, dt: float):
        """시간 간격(dt)만큼 궤적 상태를 갱신합니다. (예: 0.001초 간격)"""
        super().update(dt)

    def set_tcp(self, x: float, y: float, z: float, r: float, p: float, yaw: float):
        """오일러각(ZYX) 기반으로 TCP 오프셋을 설정합니다."""
        super().set_tcp(x, y, z, r, p, yaw)

    def set_tcp_tmat(self, tcp_tmat: npt.NDArray):
        """4x4 변환 행렬 형태로 TCP 오프셋을 설정합니다."""
        super().set_tcp_tmat(tcp_tmat)

    def trapj(self, goal_q: npt.NDArray, goal_dq: Optional[npt.NDArray] = None) -> bool:
        """관절 공간 사다리꼴 프로파일 궤적 생성 (시뮬레이션)"""
        return super().trapj(goal_q, goal_dq)

    def playj(self, waypoints: List[Dict[str, Any]], 
              peak_vels: Optional[npt.NDArray] = None, 
              peak_accs: Optional[npt.NDArray] = None, 
              p_gain: float = 5.0) -> bool:
        """
        다중 관절 웨이포인트 스무딩 연속 이동 (시뮬레이션)
        
        Args:
            waypoints: 각도(q)와 블렌딩 반경(attrl)을 담은 딕셔너리 리스트. 
                       예: [{"q": np.array([...]), "attrl": 0.15}, ...]
            peak_vels: 조인트 최대 속도 한계 배열.
            peak_accs: 조인트 최대 가속도 한계 배열.
            p_gain: 궤적 추종 위치 게인. (기본값: 5.0)
        """
        return super().playj(waypoints, peak_vels, peak_accs, p_gain)

    def playl(self, waypoints: List[Dict[str, Any]], 
              peak_vels: Optional[npt.NDArray] = None, 
              peak_accs: Optional[npt.NDArray] = None, 
              p_gain: float = 10.0,
              linear_step_m: float = 0.005) -> bool:
        """
        Task Space(직교 공간) 다중 웨이포인트 스무딩 직선 연속 이동 (시뮬레이션)
        
        Args:
            waypoints: 변환행렬(tmat)과 블렌딩 반경(attrl)을 담은 딕셔너리 리스트. 
                       예: [{"tmat": np.eye(4), "attrl": 0.05}, ...]
            linear_step_m: 직선 보간 세그먼트 단위 [m] (기본값: 0.005 = 5mm)
        """
        return super().playl(waypoints, peak_vels, peak_accs, p_gain, linear_step_m)

    def attrl(self, goal_tmat: npt.NDArray, 
              attrl_kp: float = 50.0, 
              attrj_kp: float = 150.0, 
              target_speed: float = 0.20,
              auto_vertical: bool = True) -> bool:
        """작업 공간 어트랙터 기반 궤적 생성 (시뮬레이션)"""
        return super().attrl(goal_tmat, attrl_kp, attrj_kp, target_speed, auto_vertical)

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
        """타임스탬프 동기화 기반 실시간 타겟 추종 궤적 생성 (시뮬레이션)"""
        return super().trackl(
            capture_timestamp, pc_recv_timestamp, target_tmat,
            external_velocity, track_kp, attrj_kp, max_linear_speed,
            task_kd, max_task_accel, max_rot_accel, auto_vertical
        )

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
        6축(위치 X/Y/Z + 자세 Roll/Pitch/Yaw) 실시간 TCP 직접 조종(Manual, 시뮬레이션).

        Args:
            throttle: Z축 상하 [-1, +1] (+상승 Z / -하강 Z)
            yaw: Z축 헤딩 회전 [-1, +1] (+좌회전 Rz / -우회전 Rz)
            pitch: X축 전진/후진 [-1, +1] (+전진 X / -후진 X)
            roll: Y축 좌/우 이동 [-1, +1] (+우측 -Y / -좌측 +Y)
            heading_frame: False=Base 좌표계 기준, True=현재 TCP Yaw 헤딩 기준
            rot_roll: TCP Roll(Rx) 회전 [-1, +1] (기본값: 0.0)
            rot_pitch: TCP Pitch(Ry) 회전 [-1, +1] (기본값: 0.0)
        """
        return super().manual(
            throttle, yaw, pitch, roll,
            max_linear_speed, max_yaw_speed, heading_frame,
            attrj_kp, max_task_accel, max_rot_accel, cmd_timeout,
            rot_roll, rot_pitch
        )

    def align_to_floor(self, yaw_deg: float = 0.0, kp: float = 100.0) -> bool:
        return super().align_to_floor(yaw_deg, kp)
    
    def align_to_front(self, kp: float = 100.0) -> bool:
        return super().align_to_front(kp)

    def is_tracking_velocity_ready(self) -> bool:
        """실시간 트래킹 시 목표물 속도 추정(또는 외부 주입)이 완료되었는지 확인합니다."""
        return super().is_tracking_velocity_ready()

    def set_blind_tracking(self, enable: bool):
        """피킹 하강 진입 시 비전 업데이트를 차단하고 등속 외삽 모드로 전환합니다."""
        super().set_blind_tracking(enable)

    def add_tracking_target_offset(self, d_pos: npt.NDArray):
        """트래킹 중인 타겟에 상대 작업공간 오프셋(예: 하강 깊이 [dx, dy, dz])을 주입합니다."""
        super().add_tracking_target_offset(d_pos)

    def stop(self):
        super().stop()

    def goal_reached(self, 
                     q_th: Optional[float] = 2.0, 
                     p_th: Optional[float] = 0.002, 
                     r_th: Optional[float] = 3.0, 
                     angvels_th: Optional[float] = 4.0,
                     vel_th: Optional[float] = 0.004, 
                     w_th: Optional[float] = 6.0) -> bool:
        """
        현재 궤적이 목표 지점에 허용 오차 이내로 도달했는지 확인합니다.
        q_th: 관절 오차 임계값 [deg]
        p_th: 작업 공간 위치 오차 임계값 [m]
        r_th: 작업 공간 회전 오차 임계값 [deg]
        """
        # C++ pybind 함수를 positional argument로 직접 전달하여 키워드 이름 충돌 방지
        return super().goal_reached(q_th, p_th, r_th, angvels_th, vel_th, w_th)

    # ==============================================================
    # 📊 가상 상태 모니터링 Properties
    # ==============================================================

    @property
    def angles(self) -> npt.NDArray[np.float64]: 
        """현재 지령 관절 각도 [deg]"""
        return super().angles

    @property
    def angvels(self) -> npt.NDArray[np.float64]:
        """현재 지령 관절 각속도 [deg/s]"""
        return super().angvels

    @property
    def angaccs(self) -> npt.NDArray[np.float64]:
        """현재 지령 관절 각가속도 [deg/s^2]"""
        return super().angaccs

    @property
    def tmat(self) -> npt.NDArray[np.float64]: 
        """현재 지령 TCP 변환 행렬 (4x4)"""
        return super().tmat

    @property
    def flange_tmat(self) -> npt.NDArray[np.float64]:
        """TCP 오프셋이 적용되지 않은 순수 지령 플랜지 변환 행렬 (4x4)"""
        return super().flange_tmat
        
    @property
    def jmat(self) -> npt.NDArray[np.float64]:
        """현재 가상 자세의 자코비안 행렬 (6x6)"""
        return super().jmat

    @property
    def traj_state(self) -> _rtb.TrajState:
        """현재 궤적 생성기 동작 상태 (STOP, TRAPJ, TRACKL 등)"""
        return super().traj_state

    # ==============================================================
    # 🎯 실시간 오차 노름 Properties (목표와 현재 지령값 간 오차)
    # ==============================================================

    @property
    def angles_enorm(self) -> float:
        """목표 관절 각도 오차 [deg] (-1.0: 미적용/없음)"""
        return super().angles_enorm

    @property
    def pos_enorm(self) -> float:
        """목표 위치 오차 [m] (-1.0: 미적용/없음)"""
        return super().pos_enorm

    @property
    def rot_enorm(self) -> float:
        """목표 자세(회전) 오차 [deg] (-1.0: 미적용/없음)"""
        return super().rot_enorm

    @property
    def angvels_enorm(self) -> float:
        """관절 각속도 노름 [deg/s]"""
        return super().angvels_enorm

    @property
    def vel_enorm(self) -> float:
        """작업 공간 선속도 노름 [m/s]"""
        return super().vel_enorm

    @property
    def w_enorm(self) -> float:
        """작업 공간 각속도 노름 [deg/s]"""
        return super().w_enorm