"""학습이 없는 비교 정책 (논문 3.1절, 설계 문서 3.6절).

모든 정책은 매 step(1 ms) 슬라이스별 RB 수를 정한 뒤, 슬라이스 안에서는 원저자 round_robin
(버퍼에 데이터가 있는 UE에게 RB를 고르게 배분)을 그대로 쓴다. 차이는 슬라이스 간 배분뿐이다.

- NonSlicing     : 슬라이스 구분 없이 전체 UE에 RR
- Static         : RBG 고정 비율 (A [2,4,17,4], B [3,4,16,4], E [4,5,16,2])
- EqualSplit     : 활성 슬라이스에 똑같이 (원저자 MARR 과 같은 규칙, 참고용)
- PriorityDynamic: 매 step 버퍼 기반 요구 RBG x 가중치(2,2,1,1) 비례, 요구량 상한, 남는 자원 재분배
                   (몬테카를로 4.2절과 같은 규칙)

추가 비교정책 (docs/05 4절 4·6번, 2026-12-02 결정) — 기준선 6종(all_baselines)은 바꾸지 않는다
- DemandProportional  : 우선순위 없이 요구 RBG 에 비례 배분 (= PriorityDynamic 가중치 1,1,1,1).
                        몬테카를로 비슬라이싱(요구량 비례)과 RAN 실험을 잇는 별도 비교정책.
                        비슬라이싱 기준선(RR)은 그대로 유지
- 규칙 가중치 후보     : 고우선(C2·UxV) 가중치 w ∈ {1, 1.5, 2, 3, 4}, 일반 1. 검증 에피소드 100~109 로만 고름
"""
from collections import deque

import numpy as np
from agents.common import round_robin

from . import config as C

RBG = C.RBS_PER_RBG
N_RBG = C.NUM_RBS // RBG
RB_BW = C.BANDWIDTH_HZ / C.NUM_RBS


def _largest_remainder(x, total):
    base = np.floor(x).astype(int)
    rest = int(total - base.sum())
    if rest > 0:
        base[np.argsort(-(x - base))[:rest]] += 1
    return base


class Policy:
    name = "policy"

    def __init__(self):
        self.last = deque(maxlen=2)

    # 원저자 환경 인터페이스 --------------------------------------------
    def obs_space_format(self, obs):
        self.last.appendleft(obs)
        return obs

    def action_format(self, action):
        return action

    def calculate_reward(self, obs):
        return 0.0

    # ------------------------------------------------------------------
    def slice_rbgs(self, obs) -> np.ndarray:
        """슬라이스 0~3 의 RBG 수 (합 27)."""
        raise NotImplementedError

    def step(self, obs):
        ues = C.MAX_UES
        alloc = np.zeros((1, ues, C.NUM_RBS))
        rbgs = self.slice_rbgs(obs)
        rbs_per_slice = np.zeros(C.MAX_SLICES, dtype=int)
        rbs_per_slice[: len(rbgs)] = rbgs * RBG
        for s in range(len(rbgs)):
            slice_ues = obs["slice_ue_assoc"][s].nonzero()[0]
            if rbs_per_slice[s] == 0 or len(slice_ues) == 0:
                continue
            alloc = round_robin(alloc, s, rbs_per_slice, slice_ues, self.last)
        return alloc


class NonSlicing(Policy):
    name = "non_slicing"

    def step(self, obs):
        alloc = np.zeros((1, C.MAX_UES, C.NUM_RBS))
        active = obs["basestation_ue_assoc"][0].nonzero()[0]
        rbs = np.array([C.NUM_RBS, 0, 0, 0, 0])
        return round_robin(alloc, 0, rbs, active, self.last)


class Static(Policy):
    def __init__(self, split, label):
        super().__init__()
        self.split = np.array(split)
        assert self.split.sum() == N_RBG
        self.name = f"static_{label}"

    def slice_rbgs(self, obs):
        return self.split


class EqualSplit(Policy):
    name = "equal_split"

    def slice_rbgs(self, obs):
        n = len(C.SLICE_NAMES)
        return _largest_remainder(np.full(n, N_RBG / n), N_RBG)


class PriorityDynamic(Policy):
    name = "priority_dynamic"
    weights = np.array([2, 2, 1, 1])

    def __init__(self, weights=None, name=None):
        super().__init__()
        if weights is not None:
            self.weights = np.asarray(weights, float)
        if name is not None:
            self.name = name

    def demand_rbgs(self, obs):
        """슬라이스별 요구 RBG = 직전 step 도착 트래픽 / UE별 RB당 전송량 (올림).

        몬테카를로(4.2절)의 '요구 RBG = 트래픽 / RBG당 처리용량' 을 그대로 옮긴 것이다.
        버퍼에 쌓인 양(backlog)은 넣지 않는다. 넣으면 과부하로 쌓인 ISR 영상 데이터가
        요구량을 수십 배로 부풀려 가중치 2배로도 C2·UxV 를 보호하지 못한다 (시험에서 확인).

        원저자 시뮬레이터는 1 step 마다 도착량·전송량을 '초당 전송률' 단위로 계산한다
        (도착 패킷 = 트래픽[bps] / 메시지 크기, 전송 패킷 = SE x RB 대역폭 x RB 수 / 메시지 크기).
        그래서 RB 1개가 1 step 에 보내는 양은 SE x RB 대역폭[bit] 이다.
        """
        req = obs["slice_req"]
        se = obs["spectral_efficiencies"][0]                       # (UE, RB)
        need = np.zeros(len(C.SLICE_NAMES))
        for s in range(len(C.SLICE_NAMES)):
            r = req[f"slice_{s}"]
            ues = obs["slice_ue_assoc"][s].nonzero()[0]
            if not r or len(ues) == 0:
                continue
            arrival = obs["pkt_incoming"][ues] * r["ues"]["message_size"]
            bits_per_rb = np.maximum(se[ues].mean(axis=1), 0.1) * RB_BW
            need[s] = np.sum(arrival / bits_per_rb)
        return np.ceil(need / RBG).astype(int)

    def slice_rbgs(self, obs):
        d = self.demand_rbgs(obs)
        alloc = np.zeros(len(d), int)
        active = d > 0
        while alloc.sum() < N_RBG and active.any():
            left = N_RBG - alloc.sum()
            share = self.weights * d * active
            add = np.minimum(_largest_remainder(share / share.sum() * left, left), d - alloc)
            if add.sum() == 0:
                break
            alloc += add
            active = alloc < d
        # 요구량이 다 채워지고 남은 RBG 는 가중치대로 나눠 줌 (자원을 놀리지 않음)
        left = N_RBG - alloc.sum()
        if left > 0:
            alloc += _largest_remainder(self.weights / self.weights.sum() * left, left)
        return alloc


class DemandProportional(PriorityDynamic):
    """우선순위 없이 요구량에 비례 (과부하면 모든 슬라이스를 같은 비율로 줄임)."""
    name = "demand_prop"
    weights = np.array([1, 1, 1, 1])


RULE_WEIGHTS = [1, 1.5, 2, 3, 4]


def rule_weight_name(w):
    return f"priority_dynamic_w{w:g}"


def rule_weight_candidates():
    return [PriorityDynamic([w, w, 1, 1], rule_weight_name(w)) for w in RULE_WEIGHTS]


def extra_policies():
    """기준선 외 추가 비교정책 (이름으로 골라 실행)."""
    return [DemandProportional()] + rule_weight_candidates()


def all_baselines():
    return [NonSlicing(), Static([2, 4, 17, 4], "A"), Static([3, 4, 16, 4], "B"),
            Static([4, 5, 16, 2], "E"), EqualSplit(), PriorityDynamic()]
