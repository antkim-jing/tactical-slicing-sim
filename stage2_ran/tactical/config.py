"""전술 시나리오 설정값 (논문 표 1·표 2, 4.2절 몬테카를로와 연결).

여기 값만 바꾸면 시나리오 생성기·채널·정책이 모두 같은 값을 쓰도록 한곳에 모았다.
"""
import numpy as np

SCENARIO = "tactical"
NUM_STEPS = 1000            # 1 step = 1 ms (원저자 시뮬레이터 단위)
MAX_UES = 25                # 원저자 코드 상한 (관측공간·채널 크기)
MAX_SLICES = 5              # 원저자 코드 상한, 우리는 0~3번 4개만 사용
NUM_RBS = 135
RBS_PER_RBG = 5             # 27 RBG
BANDWIDTH_HZ = 100e6

# ---------------------------------------------------------------- 슬라이스
# 요구조건: 논문 표 1. 우선순위 1=High, 0=Normal.
# buffer_latency(이 시간보다 오래 기다린 패킷은 폐기)는 원저자 방식대로 요구 지연의 2배.
# message_size·buffer_size 는 성격이 비슷한 원저자 슬라이스 값을 그대로 가져옴.
SLICES = {
    "C2": {
        "priority": 1,
        "intents": [("latency", 30, "ms", "at_most")],
        "buffer_latency": 60, "buffer_size": 1024 * 10, "message_size": 1 * 1024 * 8,  # control_case_2
        "mobility": 0,       # km/h, 전술지휘소 정지 운용 가정
    },
    "UxV_Control": {
        "priority": 1,
        "intents": [("latency", 40, "ms", "at_most")],
        "buffer_latency": 80, "buffer_size": 1024 * 10, "message_size": 8192 * 8,     # uav_control_non_vlos
        "mobility": 30,      # 원저자 uav_control_non_vlos 와 동일
    },
    "ISR_Video": {
        "priority": 0,
        "intents": [("throughput", 12, "Mbps", "at_least")],
        "buffer_latency": 100, "buffer_size": 1024 * 10, "message_size": 8192 * 8,    # monitoring_case_1
        "mobility": 30,      # 정찰 UAV·차량
    },
    "AIoT_Sensor": {
        "priority": 0,
        "intents": [("throughput", 5, "Mbps", "at_least")],
        "buffer_latency": 200, "buffer_size": 1024 * 10, "message_size": 1000 * 8,    # medical_monitoring
        "mobility": 0,       # 고정 센서 게이트웨이
    },
}
SLICE_NAMES = list(SLICES)
HIGH_PRIORITY = np.array([SLICES[s]["priority"] == 1 for s in SLICE_NAMES])

# ---------------------------------------------------------------- 부하 조건
# 슬라이스별 총 트래픽(Mbps)은 몬테카를로(4.2절)와 같게 두고, UE 25대 상한 안에서 노드 수를 정함.
#   몬테카를로 총량: 정상 C2 8x0.7, UxV 8x0.9, ISR 4x12, AIoT 40x0.15
#                    고부하 C2 16x0.7, UxV 16x0.9, ISR 12x12, AIoT 120x0.15
# ISR 노드당 12 Mbps, AIoT 게이트웨이당 6 Mbps(센서 40개)로 두면 표 1 처리량 요구(12, 5)와 맞음.
# TRAFFIC_SCALE 은 셀 용량 보정 배율 (3-4 단계에서 결정, 1.0 = 몬테카를로와 같은 절대값).
LOADS = {
    "normal": {"ues": {"C2": 4, "UxV_Control": 4, "ISR_Video": 4, "AIoT_Sensor": 1},
               "total_mbps": {"C2": 5.6, "UxV_Control": 7.2, "ISR_Video": 48.0, "AIoT_Sensor": 6.0}},
    "high":   {"ues": {"C2": 5, "UxV_Control": 5, "ISR_Video": 12, "AIoT_Sensor": 3},
               "total_mbps": {"C2": 11.2, "UxV_Control": 14.4, "ISR_Video": 144.0, "AIoT_Sensor": 18.0}},
}
TRAFFIC_SCALE = 2.08  # 셀 반경 500 m 채널 용량(약 326 Mbps) / 몬테카를로 용량(156.6 Mbps), 3-4 단계 측정값

# ---------------------------------------------------------------- 에피소드 배정
# 0~99 학습(정상·고부하 무작위 반반), 100~109 학습 중 평가, 110~129 시험(정상), 130~149 시험(고부하)
def episode_plan(seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    plan = {}
    train_loads = rng.permutation(["normal"] * 50 + ["high"] * 50)
    for ep in range(100):
        plan[ep] = ("train", str(train_loads[ep]))
    for i, ep in enumerate(range(100, 110)):
        plan[ep] = ("eval", "normal" if i % 2 == 0 else "high")
    for ep in range(110, 130):
        plan[ep] = ("test", "normal")
    for ep in range(130, 150):
        plan[ep] = ("test", "high")
    return plan


NUM_EPISODES = 150

# ---------------------------------------------------------------- 스펙트럼 효율 매핑
# 절단 섀넌 (3GPP TR 36.942 Annex A, Table A.1 DL): 0 (SINR < -10 dB),
# alpha*log2(1+SINR), 최대 ThrMAX. ThrMAX 는 NR 256QAM 최고 MCS (TS 38.214 Table 5.1.3.1-2, 7.4063).
TS_ALPHA = 0.6
TS_SINR_MIN_DB = -10.0
TS_THR_MAX = 7.4063


def truncated_shannon(sinr_linear: np.ndarray) -> np.ndarray:
    se = np.minimum(TS_ALPHA * np.log2(1.0 + sinr_linear), TS_THR_MAX)
    return np.where(10 * np.log10(np.maximum(sinr_linear, 1e-30)) < TS_SINR_MIN_DB, 0.0, se)
