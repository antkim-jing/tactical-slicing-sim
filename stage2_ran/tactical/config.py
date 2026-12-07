"""전술 시나리오 설정값 (논문 표 1·표 2, 4.2절 몬테카를로와 연결).

여기 값만 바꾸면 시나리오 생성기·채널·정책이 모두 같은 값을 쓰도록 한곳에 모았다.
"""
import numpy as np

SCENARIO = "tactical"
NUM_STEPS = 1000            # 1 step = 1 ms (원저자 시뮬레이터 단위)
MAX_UES = 25                # 원저자 코드 상한 (관측공간·채널 크기)
MAX_SLICES = 5              # 원저자 코드 상한, 우리는 0~3번 4개만 사용
# 반송파 대역폭 80 MHz (NR n79 표준 채널 대역폭, 이음5G 10 MHz 블록 8개). RB 하나는 원저자와 같은 약 0.74 MHz.
#   108 RB 를 4 RB 씩 묶어 RBG 27개 -> 몬테카를로·정적 분할 A·B·E 를 그대로 쓴다.
#   상향 시간 비율 40%(UL_TIME_FRACTION)와 함께 부하율이 몬테카를로와 맞음 (docs/02 6.9절, 2026-11-30)
NUM_RBS = 108
RBS_PER_RBG = 4             # 27 RBG
BANDWIDTH_HZ = 80e6

# ---------------------------------------------------------------- 슬라이스
# 요구조건: 논문 표 1. 우선순위 1=High, 0=Normal.
# 신뢰성(패킷 손실) 의도 (2026-12-02 추가, docs/05 4-11절): C2·UxV 의 원본 원저자 슬라이스
#   (control_case_2: 99.999999%, uav_control_non_vlos: 99.99%)에 있던 의도를 되살림. 평가 지표는 원래
#   폐기를 지연 위반으로 세고 있어 바뀌지 않고, PPO 의 관측·보상만 평가 기준과 맞춰진다.
#   C2 99.9999% = 3GPP TS 23.501 5QI 69·70(Mission Critical) 패킷 오류율 1e-6, UxV 99.99% = 원저자 값(1e-4).
#   첫 번째 의도가 논문 표 1 의 대표 요구조건이다 (뷰어 등에서 intents[0] 을 표시).
# buffer_latency(이 시간보다 오래 기다린 패킷은 폐기)는 원저자 방식대로 요구 지연의 2배.
# message_size·buffer_size 는 성격이 비슷한 원저자 슬라이스 값을 그대로 가져옴.
SLICES = {
    "C2": {
        "priority": 1,
        "intents": [("latency", 30, "ms", "at_most"), ("reliability", 99.9999, "rate", "at_least")],
        "buffer_latency": 60, "buffer_size": 1024 * 10, "message_size": 1 * 1024 * 8,  # control_case_2
        "mobility": 0,       # km/h, 전술지휘소 정지 운용 가정
    },
    "UxV_Control": {
        "priority": 1,
        "intents": [("latency", 40, "ms", "at_most"), ("reliability", 99.99, "rate", "at_least")],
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

# ---------------------------------------------------------------- 반송파 주파수
# 4.77 GHz = 국내 5G 특화망(이음5G) 4.7 GHz 대역(4.72~4.82 GHz, NR n79, TDD)의 중심.
#   군 특화망(해군 스마트 군항, 합참 등)이 이 대역을 쓴다 (docs/05 2절, 2026-11-30 결정).
#   원저자·제출 논문 표 2 의 2.6 GHz 는 국내에서 LTE(FDD) 대역이라 군용망 실험에는 맞지 않아 변경.
CARRIER_FREQ_HZ = 4.77e9

# ---------------------------------------------------------------- 기지국 높이·채널 모델
# 차량 탑재 이동기지국: TICN 마스트 제원은 비공개라, 3GPP 저고도 기지국 기준(UMi 기본 10 m)과
#   상용 차량 접이식 마스트 범위(약 6~17 m)를 근거로 10 m (2026-11-30 결정).
#   원저자는 QuaDRiGa 기본 배치 높이 25 m(UMa).
BS_HEIGHT_M = 10
# 채널 모델: '3GPP_38.901_RMa'(야지, 10~150 m 적용 가능) 또는 '3GPP_38.901_UMi'(도심, 기본 10 m).
#   본 실험 후보 RMa(돌파 작전 = 개활지), UMi 는 시험 40개만 보조 실험 (제안, 결정 대기)
CHANNEL_SCENARIO = "3GPP_38.901_RMa"

# ---------------------------------------------------------------- 셀 반경
# 250 m = 원저자 값. 상향(단말 0.2 W)에서 500 m 는 셀 가장자리 단말 약 16% 가 RB 를 다 줘도
# 자기 트래픽을 못 보내 정책 차이가 흐려져 250 m 로 정함 (docs/02 6.6절, 2026-11-30 결정).
CELL_RADIUS_M = 250
MIN_DIST_M = 35          # 기지국-단말 최소 거리 (원저자 값)

# ---------------------------------------------------------------- 링크 방향·전력
# 전술 트래픽은 상향(단말 -> 기지국) 위주라 상향링크로 모의한다 (docs/02 3.3절).
# 2.6 GHz NR n41 은 TDD 라 상·하향 채널이 같아 QuaDRiGa 채널 파일을 그대로 쓴다.
LINK = "uplink"          # "downlink" 로 바꾸면 원저자 하향 모델(기지국 100 W)
UE_TX_POWER_W = 0.2      # 23 dBm, 3GPP 단말 전력등급 3 (TS 38.101-1)
# TDD 상향 시간 비율: 이음5G 전용 장비는 상향 비중을 일반 통신망(약 20%)의 2배인 약 40%로 설정
#   (삼성전자 이음5G 장비 발표, 2022.5). 상향 슬롯에서만 보낼 수 있으므로 전송 효율에 곱한다.
#   (슬롯 구조에 따른 수 ms 대기는 반영하지 않는 근사)
UL_TIME_FRACTION = 0.4
# RB당 잡음전력 = kTB x 기지국 잡음지수 5 dB (ITU-R M.2412 평가 가정의 기지국 NF)
#   k = 1.38e-23, T = 290 K, B = 100 MHz / 135 RB = 0.74 MHz  ->  약 9.4e-15 W (-110.3 dBm)
#   (원저자 하향 모델의 1e-13 W 는 근거가 밝혀져 있지 않아, 상향은 물리식으로 계산)
NOISE_FIGURE_DB = 5.0
NOISE_W = 1.380649e-23 * 290 * (BANDWIDTH_HZ / NUM_RBS) * 10 ** (NOISE_FIGURE_DB / 10)
# 기지국 수신 안테나 이득. 채널 파일은 원저자 설정대로 무지향(0 dBi) 안테나로 만들었으므로 링크 버짓에서 더한다.
#   8 dBi = 3GPP TR 38.901 Table 7.3-1 안테나 소자 최대 이득(G_E,max). 단말은 0 dBi.
BS_RX_GAIN_DBI = 8.0
BS_RX_GAIN = 10 ** (BS_RX_GAIN_DBI / 10)
UL_REF_RBS = 10          # 리셋 직후 배정 정보가 없을 때 관측용 SE 계산에 쓰는 RB 수 (135 RB / 단말 13대)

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
    # 중간 부하 (2026-12-04 추가, docs/05 4-16절): 정상→고부하 총 트래픽을 비율 f 로 보간 (f=0.5, 0.75)
    #   ISR 은 노드당 12 Mbps 그대로 노드 수로, C2·UxV 는 총량 보간 후 노드 수로 나눔
    #   AIoT 는 게이트웨이당 6 Mbps 를 지키려고 두 단계 모두 2대(12 Mbps). f=0.75 보간값 15 Mbps 와 3 Mbps 차이
    "mid1":   {"ues": {"C2": 4, "UxV_Control": 4, "ISR_Video": 8, "AIoT_Sensor": 2},
               "total_mbps": {"C2": 8.4, "UxV_Control": 10.8, "ISR_Video": 96.0, "AIoT_Sensor": 12.0}},
    "mid2":   {"ues": {"C2": 5, "UxV_Control": 5, "ISR_Video": 10, "AIoT_Sensor": 2},
               "total_mbps": {"C2": 9.8, "UxV_Control": 12.6, "ISR_Video": 120.0, "AIoT_Sensor": 12.0}},
}
# 노드 수 고정 부하 (2026-12-07 추가, docs/05 1절 "A. 노드 고정, 노드당 요구량 증가"):
#   단말 수는 정상(13대: 4/4/4/1) 그대로 두고, 슬라이스별 총 트래픽만 중간1·중간2·고부하와 같게 맞춘다.
#   -> 노드 수 증가형(mid1·mid2·high)과 총 요구량이 같아 "같은 부하, 다른 구성"을 비교할 수 있다.
#   처리량 요구(ISR 12, AIoT 5 Mbps)는 단말당 트래픽과 같은 배율로 올린다 (영상 화질 향상 = 요구 처리량 증가).
#   올리지 않으면 ISR 단말이 24~36 Mbps 를 보내도 12 Mbps 만 넘으면 충족으로 판정된다.
for _src, _dst in (("mid1", "fix_mid1"), ("mid2", "fix_mid2"), ("high", "fix_high")):
    _ues = dict(LOADS["normal"]["ues"])
    _tot = dict(LOADS[_src]["total_mbps"])
    LOADS[_dst] = {"ues": _ues, "total_mbps": _tot,
                   "req_scale": {n: (_tot[n] / _ues[n]) / (LOADS["normal"]["total_mbps"][n] / _ues[n])
                                 for n in ("ISR_Video", "AIoT_Sensor")}}
# 트래픽 배율. 1.0 = 논문 4.2절 값 그대로. (하향·100 MHz·500 m 때 2.08, 상향·100 MHz·250 m 면 약 2.82 필요)
# 1.0 이 아니면 처리량 요구값에도 같은 배율이 곱해진다 (association.py).
TRAFFIC_SCALE = 1.0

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
    # 독립 시험 세트 (2026-12-03 추가, docs/05 4-14절): 환경 보정에 한 번도 쓰지 않은 새 에피소드
    for ep in range(150, 170):
        plan[ep] = ("test2", "normal")
    for ep in range(170, 190):
        plan[ep] = ("test2", "high")
    # 중간 부하 시험 (2026-12-04 추가, docs/05 4-16절): 학습·검증에 쓰지 않은 부하 단계
    for ep in range(190, 200):
        plan[ep] = ("test3", "mid1")
    for ep in range(200, 210):
        plan[ep] = ("test3", "mid2")
    # 노드 수 고정 시험 (2026-12-07 추가): 정상 시험 에피소드 110~129 와 같은 단말 배치·채널을 쓰고 트래픽만 키움
    #   210~229 fix_mid1, 230~249 fix_mid2, 250~269 fix_high (각각 110~129 에 1:1 대응)
    for ep, (load, src) in FIX_EPISODES.items():
        plan[ep] = ("test4", load)
    return plan


FIX_EPISODES = {210 + 20 * i + k: (load, 110 + k)
                for i, load in enumerate(("fix_mid1", "fix_mid2", "fix_high")) for k in range(20)}


def source_episode(ep: int) -> int:
    """채널·단말 배치를 빌려 올 에피소드 번호 (노드 고정 에피소드는 같은 배치의 정상 에피소드, 나머지는 자기 자신)."""
    return FIX_EPISODES[ep][1] if ep in FIX_EPISODES else ep


# 원저자 연관 모듈은 episode % NUM_EPISODES 로 시나리오를 고르므로 새 에피소드를 쓰려면 함께 늘려야 함
# (기존 에피소드 번호보다 크기만 하면 나머지가 그대로라 기존 실험에 영향 없음)
NUM_EPISODES = 270

# ---------------------------------------------------------------- 스펙트럼 효율 매핑
# 절단 섀넌 (3GPP TR 36.942 Annex A): 0 (SINR < -10 dB), alpha*log2(1+SINR), 최대 ThrMAX.
#   alpha 는 링크 방향에 따라 Table A.1(DL) 0.6, Table A.2(UL) 0.4.
#   ThrMAX 는 NR 256QAM 최고 MCS 효율 7.4063 (TS 38.214 Table 5.1.3.1-2, NR 상향도 256QAM 지원).
#   (TR 36.942 UL 표의 ThrMAX 4.4 는 LTE 상향 기준이라 NR 값으로 바꿈)
TS_ALPHA = 0.6 if LINK == "downlink" else 0.4
TS_SINR_MIN_DB = -10.0
TS_THR_MAX = 7.4063


def truncated_shannon(sinr_linear: np.ndarray) -> np.ndarray:
    se = np.minimum(TS_ALPHA * np.log2(1.0 + sinr_linear), TS_THR_MAX)
    return np.where(10 * np.log10(np.maximum(sinr_linear, 1e-30)) < TS_SINR_MIN_DB, 0.0, se)
