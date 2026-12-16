#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"
REQ_FILE="${SCRIPT_DIR}/requirements.txt"
APT_FILE="${SCRIPT_DIR}/apt-requirements.txt"

echo "============================================================"
echo "  plasticbox_py 시스템(APT) / Python 가상환경(.venv) 설치"
echo "============================================================"

if [ "${1:-}" = "--with-apt" ] || [ "${1:-}" = "--apt" ]; then
    if [ -f "${APT_FILE}" ]; then
        echo "▶ 시스템 APT 패키지 설치 중 (${APT_FILE})..."
        mapfile -t APT_PKGS < <(grep -vE '^\s*(#|$)' "${APT_FILE}")
        sudo apt-get update
        sudo apt-get install -y "${APT_PKGS[@]}"
    fi
fi

if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "/usr/bin/python3" ]; then
        PYTHON_BIN="/usr/bin/python3"
    else
        PYTHON_BIN="python3"
    fi
fi
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "❌ ${PYTHON_BIN}을 찾을 수 없습니다. Python 3.12를 설치해 주세요."
    exit 1
fi

PY_VER="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "▶ Python 버전: ${PY_VER} ($(command -v "${PYTHON_BIN}"))"
if [ "${PY_VER}" != "3.12" ]; then
    echo "⚠️  주의: rt_bind.so는 Python 3.12 기준으로 빌드되었습니다 (현재: ${PY_VER})."
fi

if [ ! -d "${VENV_DIR}" ]; then
    echo "▶ 가상환경 생성 중: ${VENV_DIR}"
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
else
    echo "▶ 기존 가상환경 사용: ${VENV_DIR}"
fi

echo "▶ pip 업그레이드 및 requirements.txt 설치 중..."
"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/python" -m pip install -r "${REQ_FILE}"

echo "▶ rt_bind.so 및 핵심 라이브러리 로드 검증 중..."
"${VENV_DIR}/bin/python" -c "
import sys, numpy
sys.path.insert(0, '${SCRIPT_DIR}/rt_py')
import rt_bind, robot, trajectory
m = trajectory.RobotModel('hcr14')
print('✅ 검증 완료! numpy:', numpy.__version__, '| model:', m.get_model_name())
"

echo "============================================================"
echo "✅ 설치 완료!"
echo "  활성화: source ${VENV_DIR}/bin/activate"
echo "  예시 실행: ${VENV_DIR}/bin/python ${SCRIPT_DIR}/rt_py/main.py"
echo "============================================================"
