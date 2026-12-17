#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""플라스틱 박스 HCR-14 웹 기반 6축 Manual + 듀얼 스틱 + 경로 Recording 컨트롤러."""

from __future__ import annotations

import argparse
import atexit
from enum import IntEnum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import shutil
import signal
import socket
import sys
import threading
import time
import traceback
from typing import Any, Optional
import webbrowser
import numpy as np

_RT_PY_DIR = os.path.dirname(os.path.abspath(__file__))
if _RT_PY_DIR not in sys.path:
    sys.path.insert(0, _RT_PY_DIR)

from robot import Robot
from system_shm_py import SystemShm

# ==============================================================================
# 1. 하드웨어 및 제어 파라미터 (rt_py/main.py 기준)
# ==============================================================================
ROBOT_IP = "192.168.100.200"
MODEL_NAME = "hcr14"

RTSS_TARGET_IP = "192.168.100.2"
RTSS_TARGET_PORT = 9000
RTSS_TARGET_HZ = 500

SYSTEM_SHM_NAME = "system_shm"
SYSTEM_SHM_CLIENT_NAME = "StateProducer"
SYSTEM_SHM_TIMEOUT_MS = 5000

COLLISION_SENSITIVITY: Optional[float] = 50.0
RECOVERY_DELAY_SEC = 1.00
RECOVER_LIFT_TIMEOUT_SEC = 5.0
RECOVERABLE_GROUPS = {"COLLISION_DETECTED", "SAFETY_VIOLATED"}

TCP_PARAMS = (0.0, 0.0, 0.285, 0.0, 0.0, 0.0)
CONTROL_DT_SEC = 0.001

HOME_JOINT_DEG = np.array(
    [52.14, -129.7, -41.91, -121.63, 116.92, -43.49], dtype=np.float64
)

SPEED_PRESETS = [
    ("초저속", 0.03, 0.25),
    ("저속", 0.06, 0.40),
    ("중속", 0.12, 0.65),
    ("고속", 0.20, 0.90),
]
DEFAULT_SPEED_IDX = 1
MIN_LIN_SPD = 0.02
MAX_LIN_SPD = 0.25
MANUAL_CMD_INTERVAL_SEC = 0.02  # 50Hz
MANUAL_CMD_TIMEOUT_SEC = 0.25
WEB_WATCHDOG_SEC = 0.35
MANUAL_ATTRJ_KP = 150.0
MANUAL_MAX_TASK_ACCEL = 1.2
MANUAL_MAX_ROT_ACCEL = 2.5

# HCR-14 기구학 체인 (PC 3D 뷰어용)
HCR14_JOINTS = [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.207), (1.5708, 0.0, 0.0)),
    ((-0.73, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((-0.5388, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.1847), (1.5708, 0.0, 0.0)),
    ((0.0, 0.1412, 0.1512), (-1.5708, 0.0, 0.0)),
]


def _rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def compute_hcr14_chain(
    q_deg: np.ndarray, tcp_offset: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
) -> tuple[list[list[float]], list[list[float]]]:
    T = np.eye(4, dtype=np.float64)
    pts: list[list[float]] = [[0.0, 0.0, 0.0]]
    for i, (xyz, rpy) in enumerate(HCR14_JOINTS):
        T_o = np.eye(4, dtype=np.float64)
        T_o[:3, 3] = xyz
        if abs(rpy[0]) > 1e-9:
            T_o[:3, :3] = _rot_x(rpy[0])
        T = T @ T_o
        pts.append([round(float(T[0, 3]), 4), round(float(T[1, 3]), 4), round(float(T[2, 3]), 4)])
        T_q = np.eye(4, dtype=np.float64)
        T_q[:3, :3] = _rot_z(np.deg2rad(float(q_deg[i])))
        T = T @ T_q

    tx, ty, tz, tr, tp, tyaw = tcp_offset
    has_tcp_pos = (abs(tx) + abs(ty) + abs(tz)) > 1e-6
    has_tcp_rot = (abs(tr) + abs(tp) + abs(tyaw)) > 1e-6
    if has_tcp_pos or has_tcp_rot:
        T_tcp = np.eye(4, dtype=np.float64)
        T_tcp[:3, 3] = [tx, ty, tz]
        if has_tcp_rot:
            T_tcp[:3, :3] = _rot_z(np.deg2rad(tyaw)) @ _rot_y(np.deg2rad(tp)) @ _rot_x(np.deg2rad(tr))
        T = T @ T_tcp
        if has_tcp_pos:
            pts.append([round(float(T[0, 3]), 4), round(float(T[1, 3]), 4), round(float(T[2, 3]), 4)])

    p0 = T[:3, 3]
    axis_len = 0.16
    axes = [
        [round(float(v), 4) for v in (p0 + T[:3, 0] * axis_len)],
        [round(float(v), 4) for v in (p0 + T[:3, 1] * axis_len)],
        [round(float(v), 4) for v in (p0 + T[:3, 2] * axis_len)],
    ]
    return pts, axes


def rot_error_deg(R_target: np.ndarray, R_curr: np.ndarray) -> float:
    R_err = R_target @ R_curr.T
    tr = float(np.trace(R_err))
    cos_val = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    return float(np.degrees(np.arccos(cos_val)))


def compute_path_length(waypoints: list[dict[str, Any]]) -> float:
    if len(waypoints) < 2:
        return 0.0
    total = 0.0
    for i in range(len(waypoints) - 1):
        p0 = waypoints[i]["tmat"][:3, 3]
        p1 = waypoints[i + 1]["tmat"][:3, 3]
        total += float(np.linalg.norm(p1 - p0))
    return total


def speed_name_for(lin_spd: float) -> tuple[int, str]:
    for idx, (name, v, _) in enumerate(SPEED_PRESETS):
        if abs(lin_spd - v) < 0.005:
            return idx, name
    return -1, "커스텀"


HTML_PAGE = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<title>플라스틱 박스 HCR-14 — 6축 Manual &amp; Dual-Stick</title>
<style>
  :root {
    --bg: #070b12; --panel: rgba(17, 24, 38, 0.90); --card: #162033;
    --border: rgba(148, 163, 184, 0.16); --text: #f1f5f9; --muted: #94a3b8;
    --blue: #38bdf8; --green: #34d399; --orange: #fb923c; --purple: #c084fc; --red: #f87171; --amber: #facc15;
  }
  * { box-sizing: border-box; user-select: none; -webkit-user-select: none; -webkit-touch-callout: none; }
  input, select { user-select: text; -webkit-user-select: text; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100dvh; overflow: hidden;
    background: radial-gradient(circle at 25% 20%, #101b30 0%, var(--bg) 65%);
    color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    overscroll-behavior: none; touch-action: manipulation;
  }
  .app { display: flex; flex-direction: column; width: 100%; height: 100dvh; position: relative; }
  .header {
    height: 50px; flex-shrink: 0; background: rgba(13, 19, 31, 0.94); backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border); padding: 0 14px;
    display: flex; align-items: center; justify-content: space-between; gap: 10px; z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 14px; white-space: nowrap; }
  .dot { width: 9px; height: 9px; border-radius: 50%; background: var(--muted); box-shadow: 0 0 10px currentColor; }
  .dot.ok { background: var(--green); color: var(--green); }
  .dot.err { background: var(--red); color: var(--red); }
  .pills { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .pill { padding: 4px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 600; font-family: monospace; background: rgba(30, 41, 59, 0.8); border: 1px solid var(--border); }
  .pill.blue { border-color: rgba(56, 189, 248, 0.45); color: var(--blue); background: rgba(56, 189, 248, 0.12); }
  .pill.ok { border-color: rgba(52, 211, 153, 0.45); color: var(--green); background: rgba(16, 185, 129, 0.12); }
  .pill.warn { border-color: rgba(251, 146, 60, 0.55); color: var(--orange); background: rgba(251, 146, 60, 0.14); }
  .pill.danger { border-color: rgba(248, 113, 113, 0.65); color: var(--red); background: rgba(248, 113, 113, 0.16); }
  .pill.amber { border-color: rgba(250, 204, 21, 0.55); color: var(--amber); background: rgba(250, 204, 21, 0.14); }

  .hdr-btn {
    padding: 4px 9px; border-radius: 8px; font-size: 11.5px; font-weight: 700; cursor: pointer;
    background: rgba(30, 41, 59, 0.92); color: var(--text); border: 1px solid var(--border);
    display: inline-flex; align-items: center; gap: 4px; white-space: nowrap;
  }
  .hdr-btn.active { background: rgba(56, 189, 248, 0.2); border-color: var(--blue); color: var(--blue); }
  .hdr-btn.amber { border-color: rgba(250, 204, 21, 0.55); color: var(--amber); background: rgba(250, 204, 21, 0.14); }
  .hdr-btn.green { border-color: rgba(52, 211, 153, 0.55); color: var(--green); background: rgba(52, 211, 153, 0.14); }
  .hdr-btn.red { border-color: rgba(248, 113, 113, 0.65); color: #fecaca; background: rgba(239, 68, 68, 0.22); }
  .mobile-only { display: none; }

  .workspace { flex: 1; min-height: 0; display: grid; grid-template-columns: 1.12fr 0.98fr 330px; gap: 10px; padding: 10px; position: relative; }
  .workspace.swap-hands { grid-template-columns: 330px 1.12fr 0.98fr; }
  .workspace.swap-hands .sidebar { order: 1; }
  .workspace.swap-hands .view-stage { order: 2; }
  .workspace.swap-hands .sticks-wrap { order: 3; }

  .view-stage {
    position: relative; width: 100%; height: 100%; min-height: 0;
    background: radial-gradient(circle at 50% 45%, #0e1a2f 0%, #060a11 100%);
    border: 1px solid var(--border); border-radius: 16px; overflow: hidden;
  }
  .view-stage canvas { cursor: grab; touch-action: none; }
  .view-stage canvas:active { cursor: grabbing; }
  .view-overlay-top { position: absolute; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; align-items: center; gap: 6px; pointer-events: none; flex-wrap: wrap; }
  .view-overlay-right { display: flex; align-items: center; gap: 6px; }
  .view-overlay-bottom { position: absolute; bottom: 10px; left: 10px; right: 10px; display: flex; flex-direction: column; gap: 6px; pointer-events: none; }
  .view-hint { align-self: flex-end; background: rgba(10, 16, 28, 0.72); border: 1px solid var(--border); border-radius: 8px; padding: 4px 9px; font-size: 11px; color: var(--muted); }
  .joint-strip { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; width: 100%; background: rgba(10, 16, 28, 0.88); backdrop-filter: blur(8px); border: 1px solid var(--border); border-radius: 12px; padding: 8px 10px; font-family: monospace; }
  .j-cell { background: rgba(22, 32, 51, 0.9); border: 1px solid var(--border); border-radius: 9px; padding: 6px 5px; text-align: center; }
  .j-cell .jl { font-size: 10.5px; font-weight: 700; color: var(--muted); margin-bottom: 1px; }
  .j-cell .jv { font-size: 18px; font-weight: 800; letter-spacing: -0.3px; color: var(--text); line-height: 1.15; }
  .j-cell.warn { border-color: rgba(251, 146, 60, 0.65); background: rgba(251, 146, 60, 0.12); }
  .j-cell.warn .jv { color: var(--orange); }
  .j-cell.stop { border-color: rgba(248, 113, 113, 0.75); background: rgba(248, 113, 113, 0.16); }
  .j-cell.stop .jv { color: var(--red); }

  .sticks-wrap { display: grid; grid-template-columns: 1fr; gap: 8px; min-height: 0; height: 100%; }
  .pad-stage {
    position: relative; width: 100%; height: 100%; min-height: 0;
    background: radial-gradient(circle at center, #0d1626 0%, #070b12 100%);
    border: 1px solid var(--border); border-radius: 16px; overflow: hidden;
    box-shadow: inset 0 0 60px rgba(0, 0, 0, 0.55);
  }
  .pad-stage.pad-right { display: none; }
  canvas { display: block; width: 100%; height: 100%; cursor: crosshair; touch-action: none; }
  .overlay-top { position: absolute; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; align-items: center; gap: 6px; pointer-events: none; flex-wrap: wrap; }
  .seg-group { display: inline-flex; gap: 3px; padding: 3px; border-radius: 10px; background: rgba(15, 23, 42, 0.86); backdrop-filter: blur(10px); border: 1px solid var(--border); pointer-events: auto; }
  .seg-btn { border: none; background: transparent; color: var(--muted); padding: 6px 10px; border-radius: 7px; font-size: 11.5px; font-weight: 700; cursor: pointer; }
  .seg-btn.xy.active { background: rgba(52, 211, 153, 0.18); color: var(--green); box-shadow: inset 0 0 0 1px rgba(52, 211, 153, 0.45); }
  .seg-btn.zy.active { background: rgba(192, 132, 252, 0.18); color: var(--purple); box-shadow: inset 0 0 0 1px rgba(192, 132, 252, 0.45); }
  .seg-btn.rp.active { background: rgba(251, 146, 60, 0.18); color: var(--orange); box-shadow: inset 0 0 0 1px rgba(251, 146, 60, 0.45); }
  .seg-btn.yaw.active { background: rgba(192, 132, 252, 0.18); color: var(--purple); box-shadow: inset 0 0 0 1px rgba(192, 132, 252, 0.45); }
  .mode-banner { padding: 5px 10px; border-radius: 9px; font-size: 11.5px; font-weight: 700; background: rgba(15, 23, 42, 0.78); border: 1px solid var(--border); color: var(--blue); }
  .stick-tag { padding: 4px 8px; border-radius: 8px; font-size: 11px; font-weight: 800; background: rgba(15, 23, 42, 0.85); border: 1px solid var(--border); color: var(--muted); }

  .overlay-bottom { position: absolute; bottom: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; align-items: flex-end; gap: 8px; pointer-events: none; flex-wrap: wrap; }
  .axis-strip { display: flex; gap: 7px; flex-wrap: wrap; background: rgba(15, 23, 42, 0.82); border: 1px solid var(--border); border-radius: 9px; padding: 6px 10px; font-family: monospace; font-size: 11px; color: var(--muted); }
  .axis-strip b { color: var(--text); }
  .hint-chip { background: rgba(15, 23, 42, 0.74); border: 1px solid var(--border); border-radius: 9px; padding: 5px 9px; font-size: 10.5px; color: var(--muted); }

  .sidebar { display: flex; flex-direction: column; gap: 8px; min-height: 0; overflow-y: auto; padding-right: 2px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 13px; padding: 10px; display: flex; flex-direction: column; gap: 7px; }
  .card-title { font-size: 11px; font-weight: 700; letter-spacing: 0.5px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  .tele-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .tele-sub { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .tele-item { background: var(--card); border: 1px solid var(--border); border-radius: 9px; padding: 6px 5px; text-align: center; }
  .tele-label { font-size: 10px; color: var(--muted); margin-bottom: 1px; }
  .tele-val { font-family: monospace; font-size: 12.5px; font-weight: 700; }

  .hold-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .btn { background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 9px; padding: 8px 7px; font-size: 11.5px; font-weight: 700; cursor: pointer; touch-action: none; display: flex; align-items: center; justify-content: center; gap: 5px; transition: background 0.12s, border-color 0.12s; }
  .btn:disabled { opacity: 0.42; cursor: not-allowed; }
  .btn.active { background: rgba(56, 189, 248, 0.16); border-color: var(--blue); color: var(--blue); }
  .btn.rec-on { background: rgba(248, 113, 113, 0.22); border-color: var(--red); color: #fecaca; box-shadow: 0 0 12px rgba(248, 113, 113, 0.25); }
  .btn.add-pt { background: rgba(250, 204, 21, 0.16); border-color: rgba(250, 204, 21, 0.55); color: var(--amber); }
  .btn.finish-rec { background: rgba(56, 189, 248, 0.16); border-color: rgba(56, 189, 248, 0.55); color: var(--blue); }
  .btn.play-btn { background: rgba(52, 211, 153, 0.18); border-color: rgba(52, 211, 153, 0.55); color: var(--green); }
  .btn.play-btn.playing { background: rgba(248, 113, 113, 0.22); border-color: var(--red); color: #fecaca; }
  .btn.align-btn { background: rgba(192, 132, 252, 0.16); border-color: rgba(192, 132, 252, 0.5); color: var(--purple); }
  .btn.hold { flex-direction: column; padding: 9px 5px; gap: 2px; font-size: 11px; }
  .btn.hold .icon { font-size: 14px; line-height: 1; }
  .btn.hold.hold-on { background: rgba(56, 189, 248, 0.28); border-color: var(--blue); color: #fff; box-shadow: 0 0 18px rgba(56, 189, 248, 0.3); }

  .speed-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; }
  .speed-btn { background: var(--card); color: var(--muted); border: 1px solid var(--border); border-radius: 8px; padding: 6px 4px; font-size: 11px; font-weight: 700; cursor: pointer; }
  .speed-btn.active { background: rgba(56, 189, 248, 0.18); border-color: var(--blue); color: var(--blue); }
  .speed-slider-row { display: flex; align-items: center; gap: 8px; background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 5px 9px; }
  .speed-slider-row input[type=range] { flex: 1; accent-color: var(--blue); cursor: pointer; }
  .speed-slider-val { font-family: monospace; font-size: 11.5px; font-weight: 700; color: var(--blue); min-width: 62px; text-align: right; }

  .action-row { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .action-row-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 5px; }
  .btn.suction.active { background: rgba(52, 211, 153, 0.18); border-color: var(--green); color: var(--green); }
  .btn.stop-btn { width: 100%; padding: 8px; font-size: 12px; background: rgba(239, 68, 68, 0.16); border-color: rgba(248, 113, 113, 0.55); color: #fecaca; }

  .map-row { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .map-row label { font-size: 11px; color: var(--muted); white-space: nowrap; font-weight: 600; }
  .map-select {
    flex: 1; background: #0c1424; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 7px; font-size: 11px; font-weight: 600; outline: none; cursor: pointer;
  }
  .map-select:focus { border-color: var(--blue); }

  .tcp-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
  .tcp-field { display: flex; flex-direction: column; gap: 2px; }
  .tcp-field label { font-size: 10px; color: var(--muted); font-family: monospace; }
  .tcp-field input {
    width: 100%; background: #0c1424; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 5px 6px; font-family: monospace; font-size: 11.5px; font-weight: 600; outline: none;
  }
  .tcp-field input:focus { border-color: var(--blue); }

  .wp-list {
    max-height: 116px; overflow-y: auto; display: flex; flex-direction: column; gap: 4px;
    background: rgba(9, 14, 24, 0.72); border: 1px solid var(--border); border-radius: 8px; padding: 5px;
  }
  .wp-empty { text-align: center; font-size: 11px; color: var(--muted); padding: 8px 4px; }
  .wp-item {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    background: var(--card); border: 1px solid var(--border); border-radius: 7px; padding: 4px 7px;
    font-family: monospace; font-size: 10.5px;
  }
  .wp-item.active-wp { border-color: var(--amber); background: rgba(250, 204, 21, 0.14); color: #fef08a; }
  .wp-item.done-wp { border-color: rgba(52, 211, 153, 0.45); color: var(--green); }
  .wp-num { font-weight: 800; color: var(--blue); min-width: 22px; }
  .wp-item.active-wp .wp-num { color: var(--amber); }
  .wp-coords { flex: 1; color: var(--text); font-size: 10px; }
  .wp-del { border: none; background: rgba(248, 113, 113, 0.14); color: var(--red); border-radius: 5px; padding: 2px 6px; font-size: 11px; font-weight: 700; cursor: pointer; }

  .drawer-backdrop { display: none; position: fixed; inset: 0; background: rgba(3, 7, 15, 0.62); z-index: 25; }
  .drawer-backdrop.open { display: block; }

  @media (max-width: 1080px) {
    .workspace { grid-template-columns: 1fr 1fr; grid-template-rows: 1fr auto; }
    .sidebar { grid-column: 1 / -1; flex-direction: row; flex-wrap: wrap; max-height: 44dvh; }
    .sidebar .card { flex: 1 1 250px; }
  }
  @media (max-width: 860px) and (orientation: portrait) {
    .header { height: 44px; padding: 0 8px; }
    .brand { font-size: 12px; }
    #frameBadge, #sucBadge, #btnToggle3D { display: none !important; }
    .view-stage { display: none !important; }
    .workspace { grid-template-columns: 1fr; grid-template-rows: 1fr auto; gap: 6px; padding: 6px; }
    .sticks-wrap { grid-template-columns: 1fr 1fr; gap: 6px; }
    .pad-stage.pad-right { display: block; }
    .workspace.swap-hands .pad-left { order: 2; }
    .workspace.swap-hands .pad-right { order: 1; }
    .mode-banner, .hint-chip, .card.tele-card, .view-hint { display: none; }
    .overlay-top { top: 6px; left: 6px; right: 6px; }
    .overlay-bottom { bottom: 6px; left: 6px; right: 6px; }
    .seg-btn { padding: 4px 7px; font-size: 10.5px; }
    .axis-strip { font-size: 9.5px; padding: 4px 6px; width: 100%; justify-content: space-between; }
    .hold-grid { grid-template-columns: repeat(4, 1fr); gap: 5px; }
    .card { padding: 7px; gap: 5px; }
  }
  @media (max-height: 560px) and (orientation: landscape) {
    .header { height: 38px; padding: 0 8px; gap: 5px; }
    .brand { font-size: 11.5px; gap: 5px; }
    .pills { gap: 4px; flex-wrap: nowrap; }
    .pill { padding: 2px 6px; font-size: 10px; }
    #frameBadge, #sucBadge, #stateBadge, #btnToggle3D { display: none !important; }
    .mobile-only { display: inline-flex; }
    .view-stage { display: none !important; }
    .workspace {
      grid-template-columns: 1fr !important; grid-template-rows: 1fr;
      gap: 6px; padding: 6px;
    }
    .sticks-wrap { grid-template-columns: 1fr 1fr; gap: 8px; height: 100%; }
    .pad-stage { border-radius: 12px; }
    .pad-stage.pad-right { display: block; }
    .workspace.swap-hands .pad-left { order: 2; }
    .workspace.swap-hands .pad-right { order: 1; }
    .sidebar {
      position: fixed; top: 38px; right: 0; bottom: 0; width: min(340px, 84vw);
      background: rgba(9, 14, 25, 0.97); border-left: 1px solid var(--border);
      padding: 8px; z-index: 30; transform: translateX(105%); transition: transform 0.2s ease;
      flex-direction: column; flex-wrap: nowrap; max-height: none; height: auto;
    }
    .sidebar.drawer-open { transform: translateX(0); }
    .sidebar .card { flex: 0 0 auto; padding: 8px; gap: 6px; }
    .mode-banner, .hint-chip, .card.tele-card, .view-hint { display: none; }
    .overlay-top { top: 6px; left: 6px; right: 6px; }
    .overlay-bottom { bottom: 6px; left: 6px; right: 6px; }
    .seg-group { padding: 2px; gap: 2px; }
    .seg-btn { padding: 5px 8px; font-size: 11px; }
    .axis-strip { font-size: 10px; padding: 4px 7px; width: 100%; justify-content: space-between; }
    .joint-strip { grid-template-columns: repeat(6, 1fr); gap: 4px; padding: 5px 6px; }
    .j-cell { padding: 4px 2px; border-radius: 6px; }
    .j-cell .jl { font-size: 9px; }
    .j-cell .jv { font-size: 12px; }
  }
</style>
</head>
<body>
<div class="app">
  <header class="header">
    <div class="brand"><span id="connDot" class="dot"></span><span>PLASTICBOX · 6-DOF</span></div>
    <div class="pills">
      <button class="hdr-btn amber mobile-only" onclick="sendAction('rec_add')">📍 찍기</button>
      <button id="btnQuickPlay" class="hdr-btn green mobile-only" onclick="togglePlay()">▶ 시작</button>
      <button class="hdr-btn mobile-only" onclick="sendAction('align_floor')">⬇ 수직</button>
      <button id="btnSwapHands" class="hdr-btn" onclick="toggleSwapHands()" title="좌/우 반전">⇄ 좌/우</button>
      <button id="btnToggle3D" class="hdr-btn mobile-only" onclick="toggleLandscape3D()">🧊 3D</button>
      <button id="btnDrawer" class="hdr-btn mobile-only" onclick="toggleDrawer()">⚙ 메뉴</button>
      <button class="hdr-btn red mobile-only" onclick="emergencyStop()">⏹</button>
      <span id="stateBadge" class="pill blue">MANUAL</span>
      <span id="recBadge" class="pill">REC 대기</span>
      <span id="frameBadge" class="pill">BASE</span>
      <span id="speedBadge" class="pill">저속 0.06m/s</span>
      <span id="sucBadge" class="pill">버큠 OFF · 진공 0</span>
    </div>
  </header>
  <div id="drawerBackdrop" class="drawer-backdrop" onclick="toggleDrawer(false)"></div>
  <main id="workspace" class="workspace">
    <section class="view-stage">
      <canvas id="robot3d"></canvas>
      <div class="view-overlay-top">
        <div class="seg-group">
          <button id="camIso" class="seg-btn xy active" onclick="setCam('iso')">3D 등각</button>
          <button id="camSide" class="seg-btn rp" onclick="setCam('side')">측면 (XZ)</button>
          <button id="camTop" class="seg-btn yaw" onclick="setCam('top')">상단 (XY)</button>
        </div>
        <div class="view-overlay-right">
          <span id="pathInfoBadge" class="pill amber" style="display:none;">경로 0 pts</span>
          <span id="guardBadge" class="pill ok">특이점 안전</span>
        </div>
      </div>
      <div class="view-overlay-bottom">
        <div class="view-hint">3D 드래그: 시점 회전 · 휠: 줌 · 더블클릭: 리셋</div>
        <div class="joint-strip">
          <div id="jc0" class="j-cell"><div class="jl">J1</div><div id="jv0" class="jv">52.1°</div></div>
          <div id="jc1" class="j-cell"><div class="jl">J2</div><div id="jv1" class="jv">-129.7°</div></div>
          <div id="jc2" class="j-cell"><div class="jl">J3</div><div id="jv2" class="jv">-41.9°</div></div>
          <div id="jc3" class="j-cell"><div class="jl">J4</div><div id="jv3" class="jv">-121.6°</div></div>
          <div id="jc4" class="j-cell"><div class="jl">J5</div><div id="jv4" class="jv">116.9°</div></div>
          <div id="jc5" class="j-cell"><div class="jl">J6</div><div id="jv5" class="jv">-43.5°</div></div>
        </div>
      </div>
    </section>

    <div class="sticks-wrap">
      <section class="pad-stage pad-left">
        <canvas id="padL"></canvas>
        <div class="overlay-top">
          <div class="seg-group">
            <button id="lXY" class="seg-btn xy active" onclick="setStickRole('L','xy')">X/Y</button>
            <button id="lZY" class="seg-btn zy" onclick="setStickRole('L','zy')">Z/Yaw</button>
            <button id="lRP" class="seg-btn rp" onclick="setStickRole('L','rp')">Roll/Pitch</button>
          </div>
          <div id="modeBanner" class="mode-banner">MANUAL 대기</div>
        </div>
        <div class="overlay-bottom">
          <div class="axis-strip">
            <span>X <b id="vX">+0.00</b></span><span>Y <b id="vY">+0.00</b></span><span>Z <b id="vZ">+0.00</b></span>
            <span>R <b id="vR">+0.00</b></span><span>P <b id="vP">+0.00</b></span><span>Yw <b id="vYw">+0.00</b></span>
          </div>
          <div id="hintChip" class="hint-chip">WASD+QE 동시 조종 · 마우스 좌/우 드래그 · [G] 수직정렬 · [R] 찍기 · [P] 시작 · [SPACE] 정지</div>
        </div>
      </section>

      <section class="pad-stage pad-right">
        <canvas id="padR"></canvas>
        <div class="overlay-top">
          <div class="seg-group">
            <button id="rXY" class="seg-btn xy" onclick="setStickRole('R','xy')">X/Y</button>
            <button id="rZY" class="seg-btn zy active" onclick="setStickRole('R','zy')">Z/Yaw</button>
            <button id="rRP" class="seg-btn rp" onclick="setStickRole('R','rp')">Roll/Pitch</button>
          </div>
          <span class="stick-tag">오른손 스틱</span>
        </div>
      </section>
    </div>

    <aside id="sidebar" class="sidebar">
      <div class="card">
        <div class="card-title"><span>경로 녹화 &amp; 재생 (Recording)</span><span id="recCardStatus">대기</span></div>
        <div class="action-row">
          <button id="btnRecStart" class="btn" onclick="sendAction('rec_start')">🔴 녹화 시작</button>
          <button id="btnRecAdd" class="btn add-pt" onclick="sendAction('rec_add')">📍 포인트 찍기 (R)</button>
        </div>
        <div class="action-row">
          <button id="btnRecFinish" class="btn finish-rec" onclick="sendAction('rec_finish')">✅ 경로 완료</button>
          <button id="btnRecPlay" class="btn play-btn" onclick="togglePlay()">▶ 시작 (P)</button>
        </div>
        <div class="action-row-3">
          <button id="btnRecUndo" class="btn" onclick="sendAction('rec_undo')">↩ 취소</button>
          <button id="btnRecClear" class="btn" onclick="sendAction('rec_clear')">🗑 초기화</button>
          <button id="btnRecLoop" class="btn" onclick="sendAction('rec_toggle_loop')">🔁 반복 OFF</button>
        </div>
        <div id="wpList" class="wp-list">
          <div class="wp-empty">로봇을 이동 후 [포인트 찍기]로 1, 2, 3, 4... 등록</div>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>속도 동기화 · 자세 · 제어</span><span>Manual + 재생 공용</span></div>
        <div class="speed-grid">
          <button id="sp0" class="speed-btn" onclick="sendAction('speed_0')">초저속</button>
          <button id="sp1" class="speed-btn active" onclick="sendAction('speed_1')">저속</button>
          <button id="sp2" class="speed-btn" onclick="sendAction('speed_2')">중속</button>
          <button id="sp3" class="speed-btn" onclick="sendAction('speed_3')">고속</button>
        </div>
        <div class="speed-slider-row">
          <input id="speedSlider" type="range" min="0.02" max="0.25" step="0.01" value="0.06" oninput="onSpeedSlider(this.value)" />
          <span id="speedSliderVal" class="speed-slider-val">0.06 m/s</span>
        </div>
        <div class="action-row">
          <button id="btnFrame" class="btn" onclick="sendAction('toggle_frame')">좌표계: BASE (F)</button>
          <button id="btnSuc" class="btn suction" onclick="sendAction('toggle_suction')">💨 버큠 OFF (V)</button>
        </div>
        <div class="action-row-3">
          <button class="btn align-btn" onclick="sendAction('align_floor')">⬇ 수직정렬 (G)</button>
          <button class="btn" onclick="sendAction('home')">🏠 홈 (H)</button>
          <button class="btn stop-btn" onclick="emergencyStop()">⏹ 정지</button>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>PC 키보드 / 마우스 동시 매핑</span><span>양손 동시 입력</span></div>
        <div class="map-row">
          <label>키보드</label>
          <select id="kbMapSelect" class="map-select" onchange="setKbMap(this.value)">
            <option value="wasd_xy_qe_z">WASD: X/Y · Q/E: Z · ←→: Yaw</option>
            <option value="wasd_xy_qe_yaw">WASD: X/Y · Q/E: Yaw · ↑↓: Z</option>
            <option value="drone_mode2">WASD: Z/Yaw · 방향키: X/Y</option>
          </select>
        </div>
        <div class="map-row">
          <label>마우스</label>
          <select id="mouseMapSelect" class="map-select" onchange="setMouseMap(this.value)">
            <option value="l_xy_r_rp">좌: X/Y · 우: Roll/Pitch · 좌+우: Yaw</option>
            <option value="l_rp_r_zy">좌: Roll/Pitch · 우: Z/Yaw</option>
            <option value="l_zy_r_rp">좌: Z/Yaw · 우: Roll/Pitch</option>
          </select>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>TCP 오프셋 설정</span><span id="tcpSummary">0, 0, 0 mm</span></div>
        <div class="tcp-grid">
          <div class="tcp-field"><label>X (mm)</label><input id="tcpX" type="number" step="1" value="0" /></div>
          <div class="tcp-field"><label>Y (mm)</label><input id="tcpY" type="number" step="1" value="0" /></div>
          <div class="tcp-field"><label>Z (mm)</label><input id="tcpZ" type="number" step="1" value="0" /></div>
          <div class="tcp-field"><label>Roll (°)</label><input id="tcpR" type="number" step="1" value="0" /></div>
          <div class="tcp-field"><label>Pitch (°)</label><input id="tcpP" type="number" step="1" value="0" /></div>
          <div class="tcp-field"><label>Yaw (°)</label><input id="tcpYaw" type="number" step="1" value="0" /></div>
        </div>
        <div class="action-row">
          <button class="btn active" onclick="applyTcp()">TCP 적용</button>
          <button class="btn" onclick="resetTcp()">TCP 초기화</button>
        </div>
      </div>

      <div class="card">
        <div class="card-title"><span>Z축 &amp; Yaw 홀드 조종</span><span>보조 버튼</span></div>
        <div class="hold-grid">
          <button id="btnZUp" class="btn hold"><span class="icon">▲</span><span>+Z 상승</span></button>
          <button id="btnZDown" class="btn hold"><span class="icon">▼</span><span>-Z 하강</span></button>
          <button id="btnYawL" class="btn hold"><span class="icon">↺</span><span>Yaw 좌</span></button>
          <button id="btnYawR" class="btn hold"><span class="icon">↻</span><span>Yaw 우</span></button>
        </div>
      </div>

      <div class="card tele-card">
        <div class="card-title"><span>TCP 텔레메트리</span><span id="connText">연결 중...</span></div>
        <div class="tele-grid">
          <div class="tele-item"><div class="tele-label">X (m)</div><div id="tX" class="tele-val">+0.000</div></div>
          <div class="tele-item"><div class="tele-label">Y (m)</div><div id="tY" class="tele-val">+0.000</div></div>
          <div class="tele-item"><div class="tele-label">Z (m)</div><div id="tZ" class="tele-val">+0.000</div></div>
        </div>
        <div class="tele-sub">
          <div class="tele-item"><div class="tele-label">Reach (m)</div><div id="tR" class="tele-val">0.000</div></div>
          <div class="tele-item"><div class="tele-label">Yaw (°)</div><div id="tYaw" class="tele-val">+0.0°</div></div>
        </div>
      </div>
    </aside>
  </main>
</div>
<script>
const DEADZONE = 10.0, WHEEL_HOLD_MS = 160;
const canvasL = document.getElementById("padL"), ctxL = canvasL.getContext("2d");
const canvasR = document.getElementById("padR"), ctxR = canvasR.getContext("2d");
const rCanvas = document.getElementById("robot3d"), rCtx = rCanvas.getContext("2d");
const wsEl = document.getElementById("workspace");
const sidebarEl = document.getElementById("sidebar");
const backdropEl = document.getElementById("drawerBackdrop");

const ROLE_META = {
  xy:  { label: "X / Y 평행이동", color: "#34d399", hint: "상하: ±X · 좌우: ±Y" },
  zy:  { label: "Z 상하 / YAW 회전", color: "#c084fc", hint: "상하: ±Z · 좌우: Yaw" },
  rp:  { label: "ROLL / PITCH 회전", color: "#fb923c", hint: "상하: Pitch · 좌우: Roll" },
  yaw: { label: "YAW 헤딩 회전", color: "#c084fc", hint: "좌우: Yaw 회전" },
};

function loadPref(k, def) { try { return localStorage.getItem(k) || def; } catch (_) { return def; } }
function savePref(k, v) { try { localStorage.setItem(k, v); } catch (_) {} }

let swapHands = loadPref("uon_swap_hands", "0") === "1";
let show3DLandscape = false;
let kbMap = loadPref("uon_kb_map", "wasd_xy_qe_z");
let mouseMap = loadPref("uon_mouse_map", "l_xy_r_rp");
let stickRole = { L: loadPref("uon_role_L", "xy"), R: loadPref("uon_role_R", "zy") };

if (swapHands) {
  wsEl.classList.add("swap-hands");
  document.getElementById("btnSwapHands").classList.add("active");
}
document.getElementById("kbMapSelect").value = kbMap;
document.getElementById("mouseMapSelect").value = mouseMap;

function setKbMap(v) { kbMap = v; savePref("uon_kb_map", v); }
function setMouseMap(v) { mouseMap = v; savePref("uon_mouse_map", v); }

function setStickRole(side, role) {
  stickRole[side] = role;
  savePref("uon_role_" + side, role);
  const p = side === "L" ? "l" : "r";
  document.getElementById(p + "XY").className = "seg-btn xy" + (role === "xy" ? " active" : "");
  document.getElementById(p + "ZY").className = "seg-btn zy" + (role === "zy" ? " active" : "");
  document.getElementById(p + "RP").className = "seg-btn rp" + (role === "rp" ? " active" : "");
}
setStickRole("L", stickRole.L);
setStickRole("R", stickRole.R);

function toggleSwapHands() {
  swapHands = !swapHands;
  wsEl.classList.toggle("swap-hands", swapHands);
  document.getElementById("btnSwapHands").classList.toggle("active", swapHands);
  savePref("uon_swap_hands", swapHands ? "1" : "0");
  setTimeout(resize, 30);
}
function toggleLandscape3D() {
  show3DLandscape = !show3DLandscape;
  wsEl.classList.toggle("show-3d", show3DLandscape);
  const b = document.getElementById("btnToggle3D");
  b.classList.toggle("active", show3DLandscape);
  b.textContent = show3DLandscape ? "🕹 스틱" : "🧊 3D";
  clearInputs();
  setTimeout(resize, 30);
}
function toggleDrawer(force) {
  const open = (typeof force === "boolean") ? force : !sidebarEl.classList.contains("drawer-open");
  sidebarEl.classList.toggle("drawer-open", open);
  backdropEl.classList.toggle("open", open);
  document.getElementById("btnDrawer").classList.toggle("active", open);
  if (open) clearInputs();
}

let camMode = "iso", camAz = -0.68, camEl = 0.42, camZoom = 1.0;
let rDragPid = null, rDragLast = null, trail = [];
let wheelVal = 0, wheelTs = 0, holdZ = 0, holdYaw = 0, lastState = null, inFlight = false;
let tcpInitialized = false, lastWpHash = "", sliderDragging = false;
const pressedKeys = new Set();

function makeStickState(canvas, ctx, side) {
  return {
    canvas, ctx, side, maxRadius: 130.0,
    pid: null, ptype: "mouse", lmb: false, rmb: false,
    activeRole: null, origin: null, cursor: { x: 0, y: 0 },
  };
}
const sticks = {
  L: makeStickState(canvasL, ctxL, "L"),
  R: makeStickState(canvasR, ctxR, "R"),
};

function resolveMouseRole(lmb, rmb) {
  if (mouseMap === "l_rp_r_zy") {
    if (lmb && rmb) return "yaw";
    if (lmb) return "rp";
    if (rmb) return "zy";
    return null;
  }
  if (mouseMap === "l_zy_r_rp") {
    if (lmb && rmb) return "yaw";
    if (lmb) return "zy";
    if (rmb) return "rp";
    return null;
  }
  if (lmb && rmb) return "yaw";
  if (lmb) return "xy";
  if (rmb) return "rp";
  return null;
}

function getCanvasPos(c, e) { const r = c.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; }
function updateStickMouse(st, mask, pos) {
  const nL = (mask & 1) !== 0, nR = (mask & 2) !== 0;
  st.cursor = pos;
  if (nL !== st.lmb || nR !== st.rmb) {
    st.lmb = nL; st.rmb = nR;
    st.activeRole = resolveMouseRole(st.lmb, st.rmb);
    st.origin = st.activeRole ? { x: pos.x, y: pos.y } : null;
  }
}

function bindStickCanvas(st) {
  const c = st.canvas;
  c.addEventListener("contextmenu", e => e.preventDefault());
  c.addEventListener("pointerdown", e => {
    e.preventDefault();
    const pos = getCanvasPos(c, e);
    if (e.pointerType === "mouse") {
      st.pid = e.pointerId; st.ptype = "mouse";
      try { c.setPointerCapture(e.pointerId); } catch (_) {}
      updateStickMouse(st, e.buttons, pos);
    } else {
      if (st.pid !== null && st.pid !== e.pointerId) return;
      st.pid = e.pointerId; st.ptype = e.pointerType;
      try { c.setPointerCapture(e.pointerId); } catch (_) {}
      st.cursor = pos; st.origin = { x: pos.x, y: pos.y };
      st.activeRole = stickRole[st.side];
    }
  });
  c.addEventListener("pointermove", e => {
    if (e.pointerId !== st.pid) return;
    e.preventDefault();
    const pos = getCanvasPos(c, e);
    if (st.ptype === "mouse") updateStickMouse(st, e.buttons, pos);
    else st.cursor = pos;
  });
  function endS(e) {
    if (e.pointerId !== st.pid) return;
    e.preventDefault();
    if (st.ptype === "mouse") {
      updateStickMouse(st, e.buttons, getCanvasPos(c, e));
      if (!st.activeRole) { st.pid = null; try { c.releasePointerCapture(e.pointerId); } catch (_) {} }
    } else {
      st.pid = null; st.activeRole = null; st.origin = null;
      try { c.releasePointerCapture(e.pointerId); } catch (_) {}
    }
  }
  c.addEventListener("pointerup", endS);
  c.addEventListener("pointercancel", endS);
  c.addEventListener("wheel", e => {
    e.preventDefault();
    if (e.deltaY < 0) { wheelVal = 1; wheelTs = performance.now(); }
    else if (e.deltaY > 0) { wheelVal = -1; wheelTs = performance.now(); }
  }, { passive: false });
}
bindStickCanvas(sticks.L);
bindStickCanvas(sticks.R);

function setCam(m) {
  camMode = m;
  if (m === "iso") { camAz = -0.68; camEl = 0.42; camZoom = 1.0; }
  else if (m === "side") { camAz = 0.0; camEl = 0.0; camZoom = 1.0; }
  else if (m === "top") { camAz = -Math.PI / 2; camEl = Math.PI / 2 - 0.001; camZoom = 1.0; }
  document.getElementById("camIso").className = "seg-btn xy" + (m === "iso" ? " active" : "");
  document.getElementById("camSide").className = "seg-btn rp" + (m === "side" ? " active" : "");
  document.getElementById("camTop").className = "seg-btn yaw" + (m === "top" ? " active" : "");
}
rCanvas.addEventListener("contextmenu", e => e.preventDefault());
rCanvas.addEventListener("dblclick", () => setCam("iso"));
rCanvas.addEventListener("pointerdown", e => {
  e.preventDefault(); rDragPid = e.pointerId; rDragLast = { x: e.clientX, y: e.clientY };
  try { rCanvas.setPointerCapture(e.pointerId); } catch (_) {}
});
rCanvas.addEventListener("pointermove", e => {
  if (e.pointerId !== rDragPid || !rDragLast) return;
  e.preventDefault();
  const dx = e.clientX - rDragLast.x, dy = e.clientY - rDragLast.y;
  rDragLast = { x: e.clientX, y: e.clientY };
  camAz += dx * 0.01;
  camEl = Math.max(-1.45, Math.min(1.56, camEl + dy * 0.01));
  camMode = "free";
  ["camIso", "camSide", "camTop"].forEach(id => { const el = document.getElementById(id); if (el) el.classList.remove("active"); });
});
function endRDrag(e) {
  if (e.pointerId !== rDragPid) return;
  rDragPid = null; rDragLast = null;
  try { rCanvas.releasePointerCapture(e.pointerId); } catch (_) {}
}
rCanvas.addEventListener("pointerup", endRDrag);
rCanvas.addEventListener("pointercancel", endRDrag);
rCanvas.addEventListener("wheel", e => {
  e.preventDefault();
  camZoom = Math.max(0.45, Math.min(2.6, camZoom * (e.deltaY < 0 ? 1.1 : 0.91)));
}, { passive: false });

function project3D(p, w, h) {
  const [x, y, z] = p;
  const scale = Math.min(w, h) * 0.34 * camZoom;
  const ca = Math.cos(camAz), sa = Math.sin(camAz), ce = Math.cos(camEl), se = Math.sin(camEl);
  const rx = x * ca - y * sa;
  const ry = x * sa + y * ca;
  const zc = z - 0.45;
  return [w * 0.5 + rx * scale, h * 0.46 - (ry * se + zc * ce) * scale, ry * ce - zc * se];
}

function drawArrowHead(c, x1, y1, x2, y2, color) {
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const mx = (x1 + x2) * 0.5, my = (y1 + y2) * 0.5, len = 8;
  c.save(); c.fillStyle = color; c.beginPath();
  c.moveTo(mx + Math.cos(ang) * len * 0.6, my + Math.sin(ang) * len * 0.6);
  c.lineTo(mx - Math.cos(ang - 0.55) * len, my - Math.sin(ang - 0.55) * len);
  c.lineTo(mx - Math.cos(ang + 0.55) * len, my - Math.sin(ang + 0.55) * len);
  c.closePath(); c.fill(); c.restore();
}

function drawRecordedPath3D(s, w, h) {
  const wps = s && s.waypoints ? s.waypoints : [];
  if (wps.length === 0) return;
  const isPlaying = s.state === "PLAYBACK";
  const isReady = s.rec_state === "READY" || isPlaying;
  const playIdx = s.play_idx || 0;
  const pts2d = wps.map(wp => project3D(wp.pos, w, h));

  if (pts2d.length >= 2) {
    for (let i = 0; i < pts2d.length - 1; i++) {
      const a = pts2d[i], b = pts2d[i + 1];
      rCtx.save();
      let segCol = "#fbbf24", lineW = 2.6;
      if (!isReady) { rCtx.setLineDash([6, 5]); segCol = "rgba(250, 204, 21, 0.85)"; }
      else if (isPlaying) {
        if (i + 1 < playIdx) { segCol = "#34d399"; lineW = 3.5; }
        else if (i + 1 === playIdx) { segCol = "#facc15"; lineW = 4.2; rCtx.shadowColor = "#facc15"; rCtx.shadowBlur = 10; }
        else { segCol = "#38bdf8"; lineW = 3.2; rCtx.shadowColor = "#38bdf8"; rCtx.shadowBlur = 6; }
      } else { segCol = "#38bdf8"; lineW = 3.4; rCtx.shadowColor = "#38bdf8"; rCtx.shadowBlur = 8; }
      rCtx.strokeStyle = segCol; rCtx.lineWidth = lineW; rCtx.lineCap = "round";
      rCtx.beginPath(); rCtx.moveTo(a[0], a[1]); rCtx.lineTo(b[0], b[1]); rCtx.stroke(); rCtx.restore();
      if (isReady && Math.hypot(b[0] - a[0], b[1] - a[1]) > 22) drawArrowHead(rCtx, a[0], a[1], b[0], b[1], segCol);
    }
  }
  if (isPlaying && s.links && s.links.length > 0 && playIdx < pts2d.length) {
    const tip2d = project3D(s.links[s.links.length - 1], w, h), tgt2d = pts2d[playIdx];
    rCtx.save(); rCtx.setLineDash([4, 4]); rCtx.strokeStyle = "rgba(250, 204, 21, 0.7)"; rCtx.lineWidth = 2;
    rCtx.beginPath(); rCtx.moveTo(tip2d[0], tip2d[1]); rCtx.lineTo(tgt2d[0], tgt2d[1]); rCtx.stroke(); rCtx.restore();
  }
  const pulse = 0.5 + 0.5 * Math.sin(performance.now() * 0.008);
  pts2d.forEach((pt, idx) => {
    const isTarget = isPlaying && idx === playIdx, isDone = isPlaying && idx < playIdx;
    const bg = isTarget ? "#facc15" : (isDone ? "#34d399" : (isReady ? "#38bdf8" : "#fb923c"));
    const rad = isTarget ? 12 : 10;
    if (isTarget) {
      rCtx.save(); rCtx.strokeStyle = "rgba(250, 204, 21, 0.65)"; rCtx.lineWidth = 2.5;
      rCtx.beginPath(); rCtx.arc(pt[0], pt[1], rad + 4 + pulse * 5, 0, Math.PI * 2); rCtx.stroke(); rCtx.restore();
    }
    rCtx.save(); rCtx.fillStyle = bg; rCtx.strokeStyle = "#070b12"; rCtx.lineWidth = 2;
    rCtx.beginPath(); rCtx.arc(pt[0], pt[1], rad, 0, Math.PI * 2); rCtx.fill(); rCtx.stroke();
    rCtx.fillStyle = "#070b12"; rCtx.font = "800 11px monospace"; rCtx.textAlign = "center"; rCtx.textBaseline = "middle";
    rCtx.fillText(String(idx + 1), pt[0], pt[1] + 0.5); rCtx.restore();
  });
}

function drawRobot3D(s) {
  const r = rCanvas.getBoundingClientRect();
  if (r.width < 10 || r.height < 10) return;
  const w = r.width, h = r.height;
  rCtx.clearRect(0, 0, w, h);
  rCtx.strokeStyle = "rgba(148, 163, 184, 0.08)"; rCtx.lineWidth = 1;
  for (let g = -1.2; g <= 1.21; g += 0.3) {
    const a = project3D([g, -1.2, 0], w, h), b = project3D([g, 1.2, 0], w, h);
    rCtx.beginPath(); rCtx.moveTo(a[0], a[1]); rCtx.lineTo(b[0], b[1]); rCtx.stroke();
    const c = project3D([-1.2, g, 0], w, h), d = project3D([1.2, g, 0], w, h);
    rCtx.beginPath(); rCtx.moveTo(c[0], c[1]); rCtx.lineTo(d[0], d[1]); rCtx.stroke();
  }
  const guideR = (s && s.max_reach > 0.1) ? (s.max_reach - 0.02) : 1.28;
  rCtx.save(); rCtx.setLineDash([4, 5]); rCtx.strokeStyle = "rgba(56, 189, 248, 0.25)"; rCtx.lineWidth = 1.2;
  rCtx.beginPath();
  for (let k = 0; k <= 48; k++) {
    const th = (k / 48) * Math.PI * 2;
    const pt = project3D([guideR * Math.cos(th), guideR * Math.sin(th), 0], w, h);
    if (k === 0) rCtx.moveTo(pt[0], pt[1]); else rCtx.lineTo(pt[0], pt[1]);
  }
  rCtx.stroke(); rCtx.restore();
  const o0 = project3D([0, 0, 0], w, h);
  [[[0.25, 0, 0], "#f87171", "X"], [[0, 0.25, 0], "#34d399", "Y"], [[0, 0, 0.25], "#38bdf8", "Z"]].forEach(([v, col, lb]) => {
    const p1 = project3D(v, w, h);
    rCtx.strokeStyle = col; rCtx.lineWidth = 1.6;
    rCtx.beginPath(); rCtx.moveTo(o0[0], o0[1]); rCtx.lineTo(p1[0], p1[1]); rCtx.stroke();
    rCtx.fillStyle = col; rCtx.font = "700 10px monospace"; rCtx.fillText(lb, p1[0] + 3, p1[1] - 3);
  });
  if (!s || !s.links || s.links.length < 2) return;
  const tip = s.links[s.links.length - 1];
  if (trail.length === 0 || Math.hypot(tip[0]-trail[trail.length-1][0], tip[1]-trail[trail.length-1][1], tip[2]-trail[trail.length-1][2]) > 0.004) {
    trail.push(tip); if (trail.length > 140) trail.shift();
  }
  if (trail.length > 1) {
    rCtx.strokeStyle = "rgba(52, 211, 153, 0.42)"; rCtx.lineWidth = 1.8; rCtx.beginPath();
    trail.forEach((tp, idx) => { const pt = project3D(tp, w, h); if (idx === 0) rCtx.moveTo(pt[0], pt[1]); else rCtx.lineTo(pt[0], pt[1]); });
    rCtx.stroke();
  }
  const proj = s.links.map(p => project3D(p, w, h));
  for (let i = 0; i < proj.length - 1; i++) {
    const isTcpSeg = (i === proj.length - 2 && s.links.length > 7);
    rCtx.strokeStyle = isTcpSeg ? "#22d3ee" : (i <= 2 ? "#60a5fa" : "#93c5fd");
    rCtx.lineWidth = isTcpSeg ? 4 : Math.max(3, 9 - i); rCtx.lineCap = "round";
    rCtx.beginPath(); rCtx.moveTo(proj[i][0], proj[i][1]); rCtx.lineTo(proj[i+1][0], proj[i+1][1]); rCtx.stroke();
  }
  const q = s.angles || [0,0,0,0,0,0];
  proj.forEach((pt, idx) => {
    let col = "#e2e8f0", rad = 4.5;
    if (idx === 3) {
      if (q[2] > -8.5) { col = "#f87171"; rad = 6.5; }
      else if (q[2] > -16.5) { col = "#fb923c"; rad = 5.5; }
    } else if (idx === 5) {
      const s5 = Math.abs(Math.sin(q[4] * Math.PI / 180));
      if (s5 < 0.13) { col = "#f87171"; rad = 6.5; }
      else if (s5 < 0.25) { col = "#fb923c"; rad = 5.5; }
    } else if (idx === proj.length - 1) { col = "#34d399"; rad = 5.5; }
    rCtx.fillStyle = col; rCtx.beginPath(); rCtx.arc(pt[0], pt[1], rad, 0, Math.PI * 2); rCtx.fill();
  });
  if (s.axes && s.axes.length === 3) {
    const pt0 = proj[proj.length - 1];
    ["#f87171", "#34d399", "#38bdf8"].forEach((col, i) => {
      const p1 = project3D(s.axes[i], w, h);
      rCtx.strokeStyle = col; rCtx.lineWidth = 2.2;
      rCtx.beginPath(); rCtx.moveTo(pt0[0], pt0[1]); rCtx.lineTo(p1[0], p1[1]); rCtx.stroke();
    });
  }
  drawRecordedPath3D(s, w, h);
}

function resize() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  [[canvasL, ctxL, sticks.L], [canvasR, ctxR, sticks.R], [rCanvas, rCtx, null]].forEach(([c, x, st]) => {
    const r = c.getBoundingClientRect();
    if (r.width < 10 || r.height < 10) return;
    c.width = Math.max(160, Math.floor(r.width * dpr)); c.height = Math.max(140, Math.floor(r.height * dpr));
    x.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (st) st.maxRadius = Math.min(145.0, Math.max(62.0, Math.min(r.width, r.height) * 0.35));
  });
}
window.addEventListener("resize", resize);
window.addEventListener("orientationchange", () => setTimeout(resize, 120));
setTimeout(resize, 50);

function clearInputs() {
  [sticks.L, sticks.R].forEach(st => {
    st.pid = null; st.activeRole = null; st.lmb = false; st.rmb = false; st.origin = null;
  });
  pressedKeys.clear();
  wheelVal = 0; wheelTs = 0; holdZ = 0; holdYaw = 0;
  ["btnZUp", "btnZDown", "btnYawL", "btnYawR"].forEach(id => document.getElementById(id).classList.remove("hold-on"));
}

function bindHold(id, fn) {
  const b = document.getElementById(id); let pid = null;
  const s = e => { e.preventDefault(); pid = e.pointerId; try { b.setPointerCapture(e.pointerId); } catch (_) {} b.classList.add("hold-on"); fn(true); };
  const t = e => { if (pid !== null && e.pointerId !== pid) return; pid = null; b.classList.remove("hold-on"); fn(false); };
  b.addEventListener("pointerdown", s); b.addEventListener("pointerup", t);
  b.addEventListener("pointercancel", t); b.addEventListener("lostpointercapture", t);
  b.addEventListener("contextmenu", e => e.preventDefault());
}
bindHold("btnZUp", on => holdZ = on ? 1 : 0);
bindHold("btnZDown", on => holdZ = on ? -1 : 0);
bindHold("btnYawL", on => holdYaw = on ? 1 : 0);
bindHold("btnYawR", on => holdYaw = on ? -1 : 0);

const speedSliderEl = document.getElementById("speedSlider");
speedSliderEl.addEventListener("pointerdown", () => { sliderDragging = true; });
speedSliderEl.addEventListener("pointerup", () => { sliderDragging = false; });
speedSliderEl.addEventListener("change", () => { sliderDragging = false; });
function onSpeedSlider(val) {
  const v = parseFloat(val);
  document.getElementById("speedSliderVal").textContent = v.toFixed(2) + " m/s";
  sendAction("set_speed", { value: v });
}

function applyTcp() {
  const x = (parseFloat(document.getElementById("tcpX").value) || 0) / 1000.0;
  const y = (parseFloat(document.getElementById("tcpY").value) || 0) / 1000.0;
  const z = (parseFloat(document.getElementById("tcpZ").value) || 0) / 1000.0;
  const r = parseFloat(document.getElementById("tcpR").value) || 0;
  const p = parseFloat(document.getElementById("tcpP").value) || 0;
  const yaw = parseFloat(document.getElementById("tcpYaw").value) || 0;
  sendAction("set_tcp", { x, y, z, r, p, yaw });
}
function resetTcp() {
  ["tcpX","tcpY","tcpZ","tcpR","tcpP","tcpYaw"].forEach(id => document.getElementById(id).value = "0");
  sendAction("set_tcp", { x: 0, y: 0, z: 0, r: 0, p: 0, yaw: 0 });
}
function togglePlay() {
  if (lastState && lastState.state === "PLAYBACK") sendAction("stop");
  else sendAction("rec_play");
}
function deleteWp(idx) { sendAction("rec_delete", { index: idx }); }

window.addEventListener("blur", clearInputs);
window.addEventListener("pagehide", clearInputs);
document.addEventListener("visibilitychange", () => { if (document.hidden) clearInputs(); });

const MOVE_KEYS = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]);
window.addEventListener("keydown", e => {
  const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  if (MOVE_KEYS.has(e.code)) { e.preventDefault(); pressedKeys.add(e.code); return; }
  if (e.code === "Space") { e.preventDefault(); emergencyStop(); }
  else if (e.key === "[") sendAction("speed_down");
  else if (e.key === "]") sendAction("speed_up");
  else if (e.key === "f" || e.key === "F") sendAction("toggle_frame");
  else if (e.key === "v" || e.key === "V") sendAction("toggle_suction");
  else if (e.key === "h" || e.key === "H") sendAction("home");
  else if (e.key === "g" || e.key === "G") sendAction("align_floor");
  else if (e.key === "r" || e.key === "R") sendAction("rec_add");
  else if (e.key === "p" || e.key === "P") togglePlay();
});
window.addEventListener("keyup", e => { pressedKeys.delete(e.code); });

function clamp1(v) { return Math.max(-1, Math.min(1, v)); }
function computeStickVec(st) {
  if (!st.origin || !st.activeRole) return [0, 0, 0];
  const dx = st.cursor.x - st.origin.x, dy = -(st.cursor.y - st.origin.y);
  const r = Math.hypot(dx, dy);
  if (r <= DEADZONE) return [0, 0, 0];
  const m = Math.min(1, (r - DEADZONE) / (st.maxRadius - DEADZONE));
  return [(dx / r) * m, (dy / r) * m, m];
}
function applyRoleToCmd(cmd, role, nx, ny) {
  if (role === "xy") { cmd.pitch += ny; cmd.roll += nx; }
  else if (role === "zy") { cmd.throttle += ny; cmd.yaw += -nx; }
  else if (role === "rp") { cmd.rot_pitch += ny; cmd.rot_roll += nx; }
  else if (role === "yaw") { cmd.yaw += -nx; }
}
function applyKeyboardToCmd(cmd) {
  const k = c => pressedKeys.has(c) ? 1 : 0;
  const ws = k("KeyW") - k("KeyS");
  const ad = k("KeyD") - k("KeyA");
  const qe = k("KeyE") - k("KeyQ");
  const ud = k("ArrowUp") - k("ArrowDown");
  const lr = k("ArrowRight") - k("ArrowLeft");
  if (kbMap === "wasd_xy_qe_z") {
    cmd.pitch += ws; cmd.roll += ad; cmd.throttle += qe; cmd.yaw += -lr;
  } else if (kbMap === "wasd_xy_qe_yaw") {
    cmd.pitch += ws; cmd.roll += ad; cmd.yaw += -qe; cmd.throttle += ud;
  } else if (kbMap === "drone_mode2") {
    cmd.throttle += ws; cmd.yaw += -ad; cmd.pitch += ud; cmd.roll += lr;
  }
}

function computeCmd() {
  const cmd = { throttle: 0, yaw: 0, pitch: 0, roll: 0, rot_roll: 0, rot_pitch: 0 };
  if (holdZ !== 0) cmd.throttle += holdZ;
  else if (performance.now() - wheelTs <= WHEEL_HOLD_MS) cmd.throttle += wheelVal;
  if (holdYaw !== 0) cmd.yaw += holdYaw;

  applyKeyboardToCmd(cmd);

  const labels = [];
  let mainColor = "#38bdf8";
  const stickResults = {};
  ["L", "R"].forEach(side => {
    const st = sticks[side];
    const [nx, ny, mag] = computeStickVec(st);
    stickResults[side] = { nx, ny, mag };
    if (st.origin && st.activeRole) {
      applyRoleToCmd(cmd, st.activeRole, nx, ny);
      const meta = ROLE_META[st.activeRole] || ROLE_META.xy;
      labels.push(meta.label);
      mainColor = meta.color;
    }
  });
  if (pressedKeys.size > 0) labels.push("키보드 동시 입력");

  for (const key in cmd) cmd[key] = clamp1(cmd[key]);
  const label = labels.length > 0 ? labels.join(" + ") : "MANUAL 대기";
  return { cmd, label, color: mainColor, stickResults };
}

async function sendAction(action, extra = {}) {
  if (action === "stop" || action === "home" || action === "rec_play" || action === "align_floor") clearInputs();
  try {
    await fetch("/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, ...extra }),
    });
  } catch (_) {}
}
function emergencyStop() { clearInputs(); sendAction("stop"); }
function fmt(v, d = 2) { return (v >= 0 ? "+" : "") + v.toFixed(d); }

function drawStick(st, mag) {
  const c = st.canvas, x = st.ctx;
  const r = c.getBoundingClientRect();
  if (r.width < 10 || r.height < 10) return;
  const w = r.width, h = r.height, mx = w / 2, my = h / 2;
  x.clearRect(0, 0, w, h);
  x.strokeStyle = "rgba(148, 163, 184, 0.06)"; x.lineWidth = 1;
  for (let gx = (w / 2) % 44; gx < w; gx += 44) { x.beginPath(); x.moveTo(gx, 0); x.lineTo(gx, h); x.stroke(); }
  for (let gy = (h / 2) % 44; gy < h; gy += 44) { x.beginPath(); x.moveTo(0, gy); x.lineTo(w, gy); x.stroke(); }
  x.strokeStyle = "rgba(148, 163, 184, 0.12)";
  const arm = Math.min(w, h) * 0.38;
  x.beginPath(); x.moveTo(mx - arm, my); x.lineTo(mx + arm, my); x.stroke();
  x.beginPath(); x.moveTo(mx, my - arm); x.lineTo(mx, my + arm); x.stroke();
  [st.maxRadius * 0.48, st.maxRadius].forEach(rad => { x.beginPath(); x.arc(mx, my, rad, 0, Math.PI * 2); x.stroke(); });

  if (lastState && lastState.state === "PLAYBACK" && st.side === "L") {
    const n = (lastState.waypoints || []).length, idx = (lastState.play_idx || 0) + 1;
    x.fillStyle = "rgba(250, 204, 21, 0.92)"; x.font = "700 14px sans-serif"; x.textAlign = "center";
    x.fillText(`▶ 경로 자동 재생 중 (${idx} / ${n})`, mx, my - 8);
    x.font = "500 11.5px sans-serif"; x.fillStyle = "rgba(148, 163, 184, 0.75)";
    x.fillText(`속도: ${lastState.lin_spd.toFixed(2)} m/s · [SPACE] 정지`, mx, my + 14);
    return;
  }

  const role = st.activeRole || stickRole[st.side];
  const meta = ROLE_META[role] || ROLE_META.xy;
  if (st.origin && st.activeRole) {
    const ox = st.origin.x, oy = st.origin.y;
    let cx = st.cursor.x, cy = st.cursor.y;
    const d = Math.hypot(cx - ox, cy - oy);
    if (d > st.maxRadius) { cx = ox + ((cx - ox) / d) * st.maxRadius; cy = oy + ((cy - oy) / d) * st.maxRadius; }
    if (st.activeRole === "yaw") cy = oy;
    x.save(); x.fillStyle = meta.color + "14"; x.beginPath(); x.arc(ox, oy, st.maxRadius, 0, Math.PI * 2); x.fill();
    x.setLineDash([6, 6]); x.strokeStyle = meta.color + "88"; x.lineWidth = 2; x.beginPath(); x.arc(ox, oy, st.maxRadius, 0, Math.PI * 2); x.stroke(); x.restore();
    x.save(); x.shadowColor = meta.color; x.shadowBlur = 14; x.strokeStyle = meta.color; x.lineWidth = 4;
    x.beginPath(); x.moveTo(ox, oy); x.lineTo(cx, cy); x.stroke();
    x.fillStyle = meta.color; x.beginPath(); x.arc(cx, cy, 13, 0, Math.PI * 2); x.fill();
    x.fillStyle = "#070b12"; x.beginPath(); x.arc(cx, cy, 4.5, 0, Math.PI * 2); x.fill(); x.restore();
    x.fillStyle = "#f1f5f9"; x.beginPath(); x.arc(ox, oy, 4, 0, Math.PI * 2); x.fill();
    x.fillStyle = meta.color; x.font = "700 11.5px monospace"; x.textAlign = "center"; x.fillText(`${Math.round(mag * 100)}%`, cx, cy - 20);
  } else {
    x.fillStyle = meta.color + "aa"; x.font = "700 13px sans-serif"; x.textAlign = "center";
    x.fillText(meta.label, mx, my - 6);
    x.font = "500 11px sans-serif"; x.fillStyle = "rgba(148, 163, 184, 0.45)";
    x.fillText(meta.hint, mx, my + 14);
  }
}

function updateRecordingUI(s) {
  const wps = s.waypoints || [], n = wps.length;
  const isPlaying = s.state === "PLAYBACK", isRec = s.rec_state === "RECORDING", isReady = s.rec_state === "READY";
  const playIdx = s.play_idx || 0;

  const rb = document.getElementById("recBadge"), rcs = document.getElementById("recCardStatus");
  if (isPlaying) {
    rb.textContent = `▶ ${playIdx + 1}/${n}`; rb.className = "pill amber";
    rcs.textContent = `▶ 재생 중 (${playIdx + 1}/${n})`; rcs.style.color = "#facc15";
  } else if (isRec) {
    rb.textContent = `🔴 REC (${n})`; rb.className = "pill danger";
    rcs.textContent = `🔴 녹화 중 (${n} pts)`; rcs.style.color = "#f87171";
  } else if (isReady && n > 0) {
    rb.textContent = `✅ 완료 (${n})`; rb.className = "pill ok";
    rcs.textContent = `✅ 완료 (${n} pts · ${s.path_len_m.toFixed(2)}m)`; rcs.style.color = "#34d399";
  } else {
    rb.textContent = "REC 대기"; rb.className = "pill";
    rcs.textContent = "대기"; rcs.style.color = "#94a3b8";
  }

  const pib = document.getElementById("pathInfoBadge");
  if (n > 0) {
    pib.style.display = "inline-block";
    pib.textContent = `경로 ${n} pts · ${s.path_len_m.toFixed(2)}m`;
    pib.className = isPlaying ? "pill amber" : (isReady ? "pill blue" : "pill warn");
  } else pib.style.display = "none";

  const bStart = document.getElementById("btnRecStart");
  bStart.className = isRec ? "btn rec-on" : "btn";
  bStart.textContent = isRec ? "🔴 녹화 중..." : "🔴 녹화 시작";
  bStart.disabled = isPlaying;

  document.getElementById("btnRecAdd").disabled = isPlaying;
  document.getElementById("btnRecFinish").disabled = isPlaying || n < 2 || isReady;
  document.getElementById("btnRecUndo").disabled = isPlaying || n === 0;
  document.getElementById("btnRecClear").disabled = isPlaying || n === 0;

  const bPlay = document.getElementById("btnRecPlay");
  bPlay.className = isPlaying ? "btn play-btn playing" : "btn play-btn";
  bPlay.textContent = isPlaying ? "⏹ 재생 정지 (P)" : "▶ 시작 (P)";
  bPlay.disabled = !isPlaying && n < 1;

  const bQP = document.getElementById("btnQuickPlay");
  bQP.className = isPlaying ? "hdr-btn red mobile-only" : "hdr-btn green mobile-only";
  bQP.textContent = isPlaying ? "⏹ 정지" : "▶ 시작";

  const bLoop = document.getElementById("btnRecLoop");
  bLoop.className = s.loop_play ? "btn active" : "btn";
  bLoop.textContent = s.loop_play ? "🔁 반복 ON" : "🔁 반복 OFF";

  const wpHash = JSON.stringify([wps, isPlaying, playIdx]);
  if (wpHash !== lastWpHash) {
    lastWpHash = wpHash;
    const listEl = document.getElementById("wpList");
    if (n === 0) {
      listEl.innerHTML = '<div class="wp-empty">로봇을 이동 후 [포인트 찍기]로 1, 2, 3, 4... 등록</div>';
    } else {
      listEl.innerHTML = wps.map((wp, idx) => {
        const cls = isPlaying ? (idx === playIdx ? "wp-item active-wp" : (idx < playIdx ? "wp-item done-wp" : "wp-item")) : "wp-item";
        const [px, py, pz] = wp.pos;
        const delBtn = isPlaying ? "" : `<button class="wp-del" onclick="deleteWp(${idx})">×</button>`;
        return `<div class="${cls}"><span class="wp-num">#${idx + 1}</span><span class="wp-coords">(${fmt(px,3)}, ${fmt(py,3)}, ${fmt(pz,3)})</span>${delBtn}</div>`;
      }).join("");
      listEl.scrollTop = listEl.scrollHeight;
    }
  }
}

setInterval(async () => {
  const { cmd, label, color, stickResults } = computeCmd();
  drawStick(sticks.L, stickResults.L.mag);
  drawStick(sticks.R, stickResults.R.mag);
  drawRobot3D(lastState);

  const b = document.getElementById("modeBanner");
  if (lastState && lastState.state === "PLAYBACK") { b.textContent = "경로 자동 재생 중"; b.style.color = "#facc15"; }
  else if (lastState && lastState.state === "ALIGN_FLOOR") { b.textContent = "바닥 수직 정렬 중..."; b.style.color = "#c084fc"; }
  else { b.textContent = label; b.style.color = color; }

  document.getElementById("vX").textContent = fmt(cmd.pitch);
  document.getElementById("vY").textContent = fmt(-cmd.roll);
  document.getElementById("vZ").textContent = fmt(cmd.throttle);
  document.getElementById("vR").textContent = fmt(cmd.rot_roll);
  document.getElementById("vP").textContent = fmt(cmd.rot_pitch);
  document.getElementById("vYw").textContent = fmt(cmd.yaw);

  if (lastState) {
    const s = lastState;
    document.getElementById("connDot").className = "dot ok";
    document.getElementById("connText").textContent = "LIVE 50Hz";
    const fr = s.heading_frame ? "HEADING" : "BASE";
    const sbState = document.getElementById("stateBadge");
    sbState.textContent = s.state;
    sbState.className = s.state === "PLAYBACK" ? "pill amber" : (s.state === "MOVE_HOME" || s.state === "ALIGN_FLOOR" ? "pill ok" : "pill blue");
    document.getElementById("frameBadge").textContent = fr;
    document.getElementById("speedBadge").textContent = `${s.speed_name} ${s.lin_spd.toFixed(2)}m/s`;
    if (!sliderDragging) {
      speedSliderEl.value = s.lin_spd.toFixed(2);
      document.getElementById("speedSliderVal").textContent = s.lin_spd.toFixed(2) + " m/s";
    }
    const sb = document.getElementById("sucBadge"); sb.textContent = `버큠 ${s.suction_on ? "ON" : "OFF"} · 진공 ${s.vac_in}`; sb.className = s.suction_on ? "pill ok" : "pill";
    const bf = document.getElementById("btnFrame"); bf.textContent = `좌표계: ${fr} (F)`; bf.className = s.heading_frame ? "btn active" : "btn";
    const bs = document.getElementById("btnSuc"); bs.textContent = s.suction_on ? "💨 버큠 ON (V)" : "💨 버큠 OFF (V)"; bs.className = s.suction_on ? "btn suction active" : "btn suction";
    for (let i = 0; i < 4; i++) { const el = document.getElementById("sp" + i); if (el) el.className = (s.speed_idx === i) ? "speed-btn active" : "speed-btn"; }
    if (s.tcp_offset) {
      const [ox, oy, oz, or_, op, oyaw] = s.tcp_offset;
      document.getElementById("tcpSummary").textContent = `${Math.round(ox*1000)}, ${Math.round(oy*1000)}, ${Math.round(oz*1000)} mm`;
      if (!tcpInitialized) {
        tcpInitialized = true;
        document.getElementById("tcpX").value = Math.round(ox * 1000);
        document.getElementById("tcpY").value = Math.round(oy * 1000);
        document.getElementById("tcpZ").value = Math.round(oz * 1000);
        document.getElementById("tcpR").value = Math.round(or_);
        document.getElementById("tcpP").value = Math.round(op);
        document.getElementById("tcpYaw").value = Math.round(oyaw);
      }
    }
    const [x, y, z] = s.tcp;
    document.getElementById("tX").textContent = fmt(x, 3); document.getElementById("tY").textContent = fmt(y, 3); document.getElementById("tZ").textContent = fmt(z, 3);
    document.getElementById("tR").textContent = s.reach.toFixed(3); document.getElementById("tYaw").textContent = fmt(s.yaw_deg, 1) + "°";
    if (s.angles && s.angles.length === 6) {
      let guardTxt = "특이점 안전", guardCls = "pill ok";
      for (let i = 0; i < 6; i++) {
        document.getElementById("jv" + i).textContent = s.angles[i].toFixed(1) + "°";
        let cls = "j-cell";
        if (i === 2) {
          if (s.angles[2] > -8.5) { cls = "j-cell stop"; guardTxt = "J3 팔꿈치 벽 정지"; guardCls = "pill danger"; }
          else if (s.angles[2] > -16.5) { cls = "j-cell warn"; guardTxt = "J3 팔꿈치 감속 구간"; guardCls = "pill warn"; }
        }
        if (i === 4) {
          const s5 = Math.abs(Math.sin(s.angles[4] * Math.PI / 180));
          if (s5 < 0.13) { cls = "j-cell stop"; guardTxt = "J5 손목 특이점 벽"; guardCls = "pill danger"; }
          else if (s5 < 0.25 && guardCls === "pill ok") { cls = "j-cell warn"; guardTxt = "J5 손목 감속 구간"; guardCls = "pill warn"; }
        }
        document.getElementById("jc" + i).className = cls;
      }
      const gb = document.getElementById("guardBadge"); gb.textContent = guardTxt; gb.className = guardCls;
    }
    updateRecordingUI(s);
  }
  if (!inFlight) {
    inFlight = true;
    try {
      const res = await fetch("/api/cmd", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cmd) });
      if (res.ok) lastState = await res.json();
    } catch (_) {
      document.getElementById("connDot").className = "dot err";
      document.getElementById("connText").textContent = "연결 끊김";
    } finally { inFlight = false; }
  }
}, 20);
</script>
</body>
</html>
"""


class ManualState(IntEnum):
    MANUAL = 0
    MOVE_HOME = 1
    RECOVER_WAIT = 2
    RECOVER_LIFT = 3
    RECOVER_HOME = 4
    PLAYBACK = 5
    ALIGN_FLOOR = 6


class SystemState(IntEnum):
    IDLE = 0
    SERVOING = 2
    PICKING = 3
    PLACING = 4
    ERROR = 5


class SystemStatePublisher:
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


def get_lan_ips() -> list[str]:
    ips: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            ips.append(ip)
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips


class SharedWebState:
    def __init__(self, initial_tcp: tuple[float, float, float, float, float, float]):
        self.lock = threading.Lock()
        self.cmd = {
            "throttle": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "rot_roll": 0.0,
            "rot_pitch": 0.0,
        }
        self.last_cmd_mono = 0.0
        self.pending_actions: list[dict[str, Any]] = []
        self.snapshot: dict[str, Any] = {
            "state": "MANUAL",
            "heading_frame": False,
            "speed_idx": DEFAULT_SPEED_IDX,
            "speed_name": SPEED_PRESETS[DEFAULT_SPEED_IDX][0],
            "lin_spd": SPEED_PRESETS[DEFAULT_SPEED_IDX][1],
            "suction_on": False,
            "vac_in": 0,
            "tcp": [0.0, 0.0, 0.0],
            "tcp_offset": list(initial_tcp),
            "reach": 0.0,
            "max_reach": 1.3,
            "yaw_deg": 0.0,
            "angles": HOME_JOINT_DEG.tolist(),
            "links": [],
            "axes": [],
            "rec_state": "IDLE",
            "waypoints": [],
            "play_idx": 0,
            "loop_play": False,
            "path_len_m": 0.0,
        }

    def set_cmd(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            for k in self.cmd:
                val = float(payload.get(k, 0.0))
                self.cmd[k] = max(-1.0, min(1.0, val))
            self.last_cmd_mono = time.monotonic()
            return dict(self.snapshot)

    def push_action(self, payload: dict[str, Any]) -> None:
        act = str(payload.get("action", ""))
        with self.lock:
            if act:
                self.pending_actions.append(payload)
            if act in ("stop", "home", "rec_play", "align_floor"):
                for k in self.cmd:
                    self.cmd[k] = 0.0

    def pop_actions(self) -> list[dict[str, Any]]:
        with self.lock:
            acts = list(self.pending_actions)
            self.pending_actions.clear()
            return acts

    def get_cmd(self, now_mono: float) -> dict[str, float]:
        with self.lock:
            if (now_mono - self.last_cmd_mono) > WEB_WATCHDOG_SEC:
                return {k: 0.0 for k in self.cmd}
            return dict(self.cmd)

    def update_snapshot(self, **kwargs) -> None:
        with self.lock:
            self.snapshot.update(kwargs)


def make_handler(shared: SharedWebState):
    html_bytes = HTML_PAGE.encode("utf-8")

    class ManualHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            pass

        def _send(self, code: int, content_type: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", html_bytes)
            elif self.path == "/api/state":
                with shared.lock:
                    body = json.dumps(shared.snapshot).encode("utf-8")
                self._send(200, "application/json", body)
            else:
                self._send(404, "text/plain", b"Not Found")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception:
                self._send(400, "application/json", b'{"error":"invalid json"}')
                return

            if self.path == "/api/cmd":
                snap = shared.set_cmd(payload)
                self._send(200, "application/json", json.dumps(snap).encode("utf-8"))
            elif self.path == "/api/action":
                shared.push_action(payload)
                self._send(200, "application/json", b'{"ok":true}')
            else:
                self._send(404, "application/json", b'{"error":"not found"}')

    return ManualHTTPHandler


def drain_alarms(robot: Robot) -> None:
    while robot.pop_alarm() is not None:
        pass


def check_robot_alarm(robot: Robot) -> str:
    while (alarm := robot.pop_alarm()) is not None:
        grp_name, detail, extra = alarm.param
        ts_str = alarm.time.strftime("%H:%M:%S.%f")[:-3]
        print(f"\n[{ts_str}] [LV{alarm.level}] {grp_name} | {detail} | {extra}")

        if detail == "EMG_PUSHED":
            return "ESTOP"
        if grp_name in RECOVERABLE_GROUPS or alarm.level >= 3:
            return "COLLISION"
    return "NONE"


SUCTION_PINS = [3, 4, 5, 6]
RECOVER_LIFT_Z_M = 0.600


def set_suction(robot: Robot, enable: bool) -> None:
    try:
        for pin in SUCTION_PINS:
            robot.set_digital_output(pin, enable)
        status = "ON (흡착 시작)" if enable else "OFF (흡착 해제)"
        print(f"\n💨 [석션 제어] 포트 {SUCTION_PINS} -> {status}")
    except Exception as e:
        print(f"\n⚠️ [석션 DO 제어 에러]: {e}")


def move_to_home_sync(
    robot: Robot,
    tcp_offset: tuple[float, float, float, float, float, float],
    sys_state_pub: Optional[SystemStatePublisher] = None,
) -> bool:
    print("\n🏠 [TrapJ] 초기 홈 포인트로 이동 시작...")
    robot.set_tcp(*tcp_offset)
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

                if not in_recovery:
                    alarm_status = check_robot_alarm(robot)
                    if alarm_status == "ESTOP":
                        robot.stop()
                        set_suction(robot, False)
                        if sys_state_pub is not None:
                            sys_state_pub.write(SystemState.ERROR)
                        print("\n🛑 [초기 홈 이동] 비상정지 버튼 눌림 — SW 복구 불가 (종료)")
                        return False
                    elif alarm_status == "COLLISION":
                        robot.stop()
                        set_suction(robot, False)
                        if sys_state_pub is not None:
                            sys_state_pub.write(SystemState.ERROR)
                        print(
                            f"\n🚨 [초기 홈 이동 중 충돌 감지] {RECOVERY_DELAY_SEC:.1f}s 대기 후 복구 및 홈 재이동..."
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


def main():
    parser = argparse.ArgumentParser(description="플라스틱 박스 HCR-14 웹 기반 6축 Manual + 듀얼 스틱 + 경로 Recording 컨트롤러.")
    parser.add_argument("--host", default="0.0.0.0", help="웹 서버 바인드 주소 (기본: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="웹 서버 포트 (기본: 8080)")
    parser.add_argument("--open", action="store_true", help="실행 시 기본 브라우저 자동 열기")
    args = parser.parse_args()

    os.chdir(_RT_PY_DIR)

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

    robot = Robot(model_name=MODEL_NAME, update_dt_ms=int(CONTROL_DT_SEC * 1000))
    tcp_offset: tuple[float, float, float, float, float, float] = TCP_PARAMS

    shutting_down = False

    def _handle_termination_signal(signum, _frame):
        nonlocal shutting_down
        sig_name = signal.Signals(signum).name
        if shutting_down:
            return
        shutting_down = True
        print(f"\n\n🛑 [{sig_name}] 종료 신호 감지 -> 웹 서버/UDP/로봇 안전 정리 시작")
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
    in_recovery = False
    ended_with_error = False
    httpd: Optional[ThreadingHTTPServer] = None

    def _cleanup_udp_only():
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

        robot.set_tcp(*tcp_offset)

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

        try:
            if robot.conn_flange_udp(RTSS_TARGET_IP, RTSS_TARGET_PORT, RTSS_TARGET_HZ):
                udp_connected = True
                print(
                    f"🔗 [Flange UDP 브릿지 완료] {RTSS_TARGET_IP}:{RTSS_TARGET_PORT} ({RTSS_TARGET_HZ}Hz) 스트리밍 시작."
                )
        except Exception as e:
            print(f"⚠️ [Flange UDP 브릿지 예외]: {e}")

        set_suction(robot, False)
        if not move_to_home_sync(robot, tcp_offset, sys_state_pub):
            print("❌ 초기 홈 포인트 이동 실패 — 안전 종료합니다.")
            ended_with_error = True
            return
        drain_alarms(robot)

        home_z = float(robot.cmd_tmat[2, 3])
        print(f" -> 초기 홈 도달 완료. 기준 홈 Z 높이: {home_z:.4f} m")

        shared = SharedWebState(tcp_offset)
        ThreadingHTTPServer.allow_reuse_address = True
        httpd = ThreadingHTTPServer((args.host, args.port), make_handler(shared))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        url = f"http://localhost:{args.port}"
        lan_ips = get_lan_ips()
        print("\n" + "=" * 72)
        print("🌐 [웹 6축 Manual + Dual-Stick + Path Recording 서버 실행 중]")
        print(f"   로컬 PC 접속      : {url}")
        if lan_ips:
            for ip in lan_ips:
                print(f"   핸드폰/외부 접속  : http://{ip}:{args.port}")
        else:
            print(f"   핸드폰/외부 접속  : http://<이_PC의_IP>:{args.port}")
        print("   종료              : 터미널에서 Ctrl+C")
        print("=" * 72 + "\n", flush=True)

        if args.open:
            if any(shutil.which(b) for b in ("google-chrome", "chromium", "chromium-browser", "firefox", "microsoft-edge", "brave-browser")):
                webbrowser.open(url)

        state = ManualState.MANUAL
        lin_spd = SPEED_PRESETS[DEFAULT_SPEED_IDX][1]
        yaw_spd = SPEED_PRESETS[DEFAULT_SPEED_IDX][2]
        heading_frame = False
        suction_on = False
        total_ticks = 0
        state_entry_tick = 0
        last_act_q = None
        last_cmd_send = 0.0
        recover_wait_start = 0.0
        recover_lift_start = 0.0
        align_entry_mono = 0.0
        recovery_count = 0

        rec_state = "IDLE"
        recorded_waypoints: list[dict[str, Any]] = []
        play_idx = 0
        loop_play = False

        sys_state_pub.write(SystemState.IDLE)

        while True:
            act_q = robot.actual_angles
            if act_q is not None and (
                last_act_q is None or not np.array_equal(act_q, last_act_q)
            ):
                last_act_q = act_q.copy()
                total_ticks += 1
                now_mono = time.monotonic()

                for payload in shared.pop_actions():
                    action = str(payload.get("action", ""))
                    if action == "speed_down":
                        cur_idx, _ = speed_name_for(lin_spd)
                        next_idx = max(0, (cur_idx - 1) if cur_idx >= 0 else 0)
                        _, lin_spd, yaw_spd = SPEED_PRESETS[next_idx]
                    elif action == "speed_up":
                        cur_idx, _ = speed_name_for(lin_spd)
                        next_idx = min(len(SPEED_PRESETS) - 1, (cur_idx + 1) if cur_idx >= 0 else len(SPEED_PRESETS) - 1)
                        _, lin_spd, yaw_spd = SPEED_PRESETS[next_idx]
                    elif action.startswith("speed_"):
                        try:
                            idx = int(action.split("_", 1)[1])
                            if 0 <= idx < len(SPEED_PRESETS):
                                _, lin_spd, yaw_spd = SPEED_PRESETS[idx]
                        except ValueError:
                            pass
                    elif action == "set_speed":
                        try:
                            val = float(payload.get("value", lin_spd))
                            lin_spd = max(MIN_LIN_SPD, min(MAX_LIN_SPD, val))
                            yaw_spd = max(0.15, min(1.0, lin_spd * 4.5))
                        except (TypeError, ValueError):
                            pass
                    elif action == "set_tcp":
                        try:
                            tx = max(-0.5, min(0.5, float(payload.get("x", 0.0))))
                            ty = max(-0.5, min(0.5, float(payload.get("y", 0.0))))
                            tz = max(-0.5, min(0.6, float(payload.get("z", 0.0))))
                            tr = max(-180.0, min(180.0, float(payload.get("r", 0.0))))
                            tp = max(-180.0, min(180.0, float(payload.get("p", 0.0))))
                            tyaw = max(-180.0, min(180.0, float(payload.get("yaw", 0.0))))
                            tcp_offset = (tx, ty, tz, tr, tp, tyaw)
                            if state in (ManualState.PLAYBACK, ManualState.ALIGN_FLOOR):
                                robot.stop()
                                state = ManualState.MANUAL
                            robot.set_tcp(*tcp_offset)
                        except (TypeError, ValueError):
                            pass
                    elif action == "toggle_frame":
                        heading_frame = not heading_frame
                    elif action == "toggle_suction":
                        suction_on = not suction_on
                        set_suction(robot, suction_on)
                    elif action == "stop":
                        if state in (ManualState.MOVE_HOME, ManualState.PLAYBACK, ManualState.ALIGN_FLOOR):
                            robot.stop()
                            state = ManualState.MANUAL
                    elif action == "home" and state == ManualState.MANUAL:
                        robot.stop()
                        print("\n🏠 [웹 요청] 홈 포인트로 복귀합니다...")
                        robot.trapj(HOME_JOINT_DEG.copy())
                        state = ManualState.MOVE_HOME
                        state_entry_tick = total_ticks
                    elif action == "align_floor" and state == ManualState.MANUAL:
                        cur_tf = np.array(robot.cmd_tmat, dtype=np.float64)
                        cur_yaw_deg = float(np.degrees(np.arctan2(cur_tf[1, 0], cur_tf[0, 0])))
                        robot.stop()
                        if robot.align_to_floor(yaw_deg=cur_yaw_deg, kp=80.0):
                            state = ManualState.ALIGN_FLOOR
                            state_entry_tick = total_ticks
                            align_entry_mono = now_mono
                    elif action == "rec_start" and state == ManualState.MANUAL:
                        rec_state = "RECORDING"
                    elif action == "rec_add" and state == ManualState.MANUAL:
                        if rec_state != "RECORDING":
                            rec_state = "RECORDING"
                        cur_tf = np.array(robot.cmd_tmat, dtype=np.float64).copy()
                        recorded_waypoints.append({
                            "tmat": cur_tf,
                            "pos": [round(float(v), 4) for v in cur_tf[:3, 3]],
                        })
                    elif action == "rec_finish" and state == ManualState.MANUAL:
                        if len(recorded_waypoints) >= 2:
                            rec_state = "READY"
                    elif action == "rec_undo" and state == ManualState.MANUAL:
                        if recorded_waypoints:
                            recorded_waypoints.pop()
                        if len(recorded_waypoints) < 2 and rec_state == "READY":
                            rec_state = "RECORDING" if recorded_waypoints else "IDLE"
                    elif action == "rec_clear" and state == ManualState.MANUAL:
                        recorded_waypoints.clear()
                        rec_state = "IDLE"
                        play_idx = 0
                    elif action == "rec_delete" and state == ManualState.MANUAL:
                        try:
                            idx = int(payload.get("index", -1))
                            if 0 <= idx < len(recorded_waypoints):
                                recorded_waypoints.pop(idx)
                            if not recorded_waypoints:
                                rec_state = "IDLE"
                            elif len(recorded_waypoints) < 2 and rec_state == "READY":
                                rec_state = "RECORDING"
                        except (TypeError, ValueError):
                            pass
                    elif action == "rec_toggle_loop":
                        loop_play = not loop_play
                    elif action == "rec_play" and state == ManualState.MANUAL:
                        if len(recorded_waypoints) >= 1:
                            if len(recorded_waypoints) >= 2:
                                rec_state = "READY"
                            robot.stop()
                            play_idx = 0
                            state = ManualState.PLAYBACK
                            state_entry_tick = total_ticks

                if state not in (
                    ManualState.RECOVER_WAIT,
                    ManualState.RECOVER_LIFT,
                    ManualState.RECOVER_HOME,
                ):
                    alarm_status = check_robot_alarm(robot)
                    if alarm_status == "ESTOP":
                        robot.stop()
                        suction_on = False
                        set_suction(robot, False)
                        sys_state_pub.write(SystemState.ERROR)
                        ended_with_error = True
                        print("\n🛑 티치팬던트 비상정지 버튼 눌림 — SW 복구 불가 (종료)")
                        break
                    elif alarm_status == "COLLISION":
                        robot.stop()
                        suction_on = False
                        set_suction(robot, False)
                        recovery_count += 1
                        recover_wait_start = now_mono
                        state = ManualState.RECOVER_WAIT
                        state_entry_tick = total_ticks
                        sys_state_pub.write(SystemState.ERROR)
                        print(
                            f"\n🚨 충돌/안전 정지 감지! 자동 복구 #{recovery_count} 준비..."
                        )
                        continue

                if state == ManualState.MANUAL:
                    if (now_mono - last_cmd_send) >= MANUAL_CMD_INTERVAL_SEC:
                        last_cmd_send = now_mono
                        cmd = shared.get_cmd(now_mono)
                        any_active = any(abs(v) > 1e-4 for v in cmd.values())
                        sys_state_pub.write(
                            SystemState.SERVOING if any_active else SystemState.IDLE
                        )
                        robot.manual(
                            throttle=cmd["throttle"],
                            yaw=cmd["yaw"],
                            pitch=cmd["pitch"],
                            roll=cmd["roll"],
                            max_linear_speed=lin_spd,
                            max_yaw_speed=yaw_spd,
                            heading_frame=heading_frame,
                            attrj_kp=MANUAL_ATTRJ_KP,
                            max_task_accel=MANUAL_MAX_TASK_ACCEL,
                            max_rot_accel=MANUAL_MAX_ROT_ACCEL,
                            cmd_timeout=MANUAL_CMD_TIMEOUT_SEC,
                            rot_roll=cmd["rot_roll"],
                            rot_pitch=cmd["rot_pitch"],
                        )

                elif state == ManualState.MOVE_HOME:
                    sys_state_pub.write(SystemState.IDLE)
                    if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                        q_th=0.5, v_th=1.0
                    ):
                        robot.stop()
                        state = ManualState.MANUAL
                        print("\n✅ 홈 포인트 복귀 완료 -> Manual 준비 상태")

                elif state == ManualState.ALIGN_FLOOR:
                    sys_state_pub.write(SystemState.SERVOING)
                    if (now_mono - align_entry_mono) > 0.2 and (
                        robot.goal_reached(p_th=0.005, r_th=2.0, v_th=1.0)
                        or (now_mono - align_entry_mono) > 4.0
                    ):
                        robot.stop()
                        state = ManualState.MANUAL

                elif state == ManualState.PLAYBACK:
                    sys_state_pub.write(SystemState.SERVOING)
                    if (now_mono - last_cmd_send) >= MANUAL_CMD_INTERVAL_SEC:
                        last_cmd_send = now_mono
                        if not recorded_waypoints or play_idx >= len(recorded_waypoints):
                            robot.stop()
                            state = ManualState.MANUAL
                        else:
                            target_tf = recorded_waypoints[play_idx]["tmat"]
                            ok = robot.attrl(
                                target_tf,
                                kp=50.0,
                                attrj_kp=150.0,
                                target_speed=lin_spd,
                                auto_vertical=False,
                            )
                            if not ok:
                                robot.stop()
                                state = ManualState.MANUAL
                            else:
                                cur_tf = np.array(robot.cmd_tmat, dtype=np.float64)
                                pos_err = float(np.linalg.norm(target_tf[:3, 3] - cur_tf[:3, 3]))
                                r_err = rot_error_deg(target_tf[:3, :3], cur_tf[:3, :3])
                                is_last = (play_idx == len(recorded_waypoints) - 1)
                                if not is_last:
                                    blend_pos = max(0.015, lin_spd * 0.12)
                                    if pos_err <= blend_pos and r_err <= 8.0:
                                        play_idx += 1
                                else:
                                    if pos_err <= 0.004 and r_err <= 2.5:
                                        if loop_play and len(recorded_waypoints) >= 2:
                                            play_idx = 0
                                        else:
                                            robot.stop()
                                            state = ManualState.MANUAL

                elif state == ManualState.RECOVER_WAIT:
                    if (now_mono - recover_wait_start) >= RECOVERY_DELAY_SEC:
                        drain_alarms(robot)
                        if not robot.begin_safety_recovery(use_direct_teaching=False):
                            print("❌ 소프트웨어 락 해제 실패 — 안전을 위해 종료합니다.")
                            sys_state_pub.write(SystemState.ERROR)
                            ended_with_error = True
                            break
                        in_recovery = True

                        cur_tmat = robot.cmd_tmat.copy()
                        cur_z = float(cur_tmat[2, 3])
                        safe_lift_z = RECOVER_LIFT_Z_M
                        if cur_z < (safe_lift_z - 0.01):
                            lift_tmat = cur_tmat.copy()
                            lift_tmat[2, 3] = safe_lift_z
                            if not robot.attrl(
                                lift_tmat, kp=40.0, attrj_kp=150.0, target_speed=0.15
                            ):
                                sys_state_pub.write(SystemState.ERROR)
                                ended_with_error = True
                                break
                            recover_lift_start = now_mono
                            state = ManualState.RECOVER_LIFT
                            state_entry_tick = total_ticks
                        else:
                            if not robot.trapj(HOME_JOINT_DEG.copy()):
                                sys_state_pub.write(SystemState.ERROR)
                                ended_with_error = True
                                break
                            state = ManualState.RECOVER_HOME
                            state_entry_tick = total_ticks

                elif state == ManualState.RECOVER_LIFT:
                    cur_z = float(robot.cmd_tmat[2, 3])
                    safe_lift_z = RECOVER_LIFT_Z_M
                    lift_done = abs(cur_z - safe_lift_z) <= 0.01
                    lift_timeout = (now_mono - recover_lift_start) >= RECOVER_LIFT_TIMEOUT_SEC
                    if (total_ticks - state_entry_tick) > 15 and (lift_done or lift_timeout):
                        robot.stop()
                        if not robot.trapj(HOME_JOINT_DEG.copy()):
                            sys_state_pub.write(SystemState.ERROR)
                            ended_with_error = True
                            break
                        state = ManualState.RECOVER_HOME
                        state_entry_tick = total_ticks

                elif state == ManualState.RECOVER_HOME:
                    if (total_ticks - state_entry_tick) > 15 and robot.goal_reached(
                        q_th=0.5, v_th=1.0
                    ):
                        if not robot.finish_safety_recovery(resume_rt=True):
                            sys_state_pub.write(SystemState.ERROR)
                            ended_with_error = True
                            break
                        in_recovery = False
                        drain_alarms(robot)
                        state = ManualState.MANUAL
                        sys_state_pub.write(SystemState.IDLE)
                        print(f"\n🎉 [자동 복구 #{recovery_count} 완료] Manual 재개 가능")

                if total_ticks % 20 == 0:
                    tmat = robot.cmd_tmat
                    pos = tmat[:3, 3]
                    q_now = np.array(robot.cmd_angles, dtype=np.float64)
                    links_3d, axes_3d = compute_hcr14_chain(q_now, tcp_offset=tcp_offset)
                    speed_idx, preset_name = speed_name_for(lin_spd)
                    vac_in = 0
                    try:
                        vac_in = int(suction_on)
                    except Exception:
                        pass
                    shared.update_snapshot(
                        state=state.name,
                        heading_frame=heading_frame,
                        speed_idx=speed_idx,
                        speed_name=preset_name,
                        lin_spd=round(float(lin_spd), 3),
                        suction_on=suction_on,
                        vac_in=vac_in,
                        tcp=[float(pos[0]), float(pos[1]), float(pos[2])],
                        tcp_offset=[round(float(v), 5) for v in tcp_offset],
                        reach=float(np.linalg.norm(pos)),
                        max_reach=1.3,
                        yaw_deg=float(np.degrees(np.arctan2(tmat[1, 0], tmat[0, 0]))),
                        angles=[round(float(v), 2) for v in q_now],
                        links=links_3d,
                        axes=axes_3d,
                        rec_state=rec_state,
                        waypoints=[{"pos": wp["pos"]} for wp in recorded_waypoints],
                        play_idx=play_idx,
                        loop_play=loop_play,
                        path_len_m=round(compute_path_length(recorded_waypoints), 3),
                    )

    except KeyboardInterrupt:
        print("\n\n🛑 [Ctrl+C / 종료 신호] 비상 정지 감지")
    except Exception as e:
        print(f"\n❌ [에러 발생]: {e}")
        traceback.print_exc()
    finally:
        shutting_down = True
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:
                pass

        print("\n⚙️ 로봇 및 하드웨어 안전 정리 중...")
        if robot_connected:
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
        print("🏁 시스템 안전 종료 완료")


if __name__ == "__main__":
    main()
