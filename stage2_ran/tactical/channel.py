"""전술 시나리오 채널: 원저자 QuadrigaChannel 을 상향링크(단말 -> 기지국) + 절단 섀넌으로 바꾼 것.

바꾼 점 두 가지
1) 상향링크 전력 모델
   원저자는 하향링크(기지국 100 W 를 전 RB 에 균등 분배)다. 전술 트래픽(드론 영상, 센서 등)은
   상향 위주이므로(박성재 외, 인터넷정보학회논문지 26(3), 2025) 단말 송신전력 0.2 W(23 dBm,
   3GPP 단말 전력등급 3)를 그 단말이 이번 스텝에 배정받은 RB 수로 나눠 쓴다.
     RB당 SINR = (P_UE / k_u) x 이득 x 기지국 수신이득 / 잡음
     k_u = 배정받은 RB 중 실제로 쓰는 RB 수 (전송률이 최대가 되도록 고름, best_prb_count)
   RB 를 많이 받을수록 RB당 전력이 줄어드는, 전력 제한형 상향링크의 특성이 그대로 반영된다.
   배정받지 않은 RB 의 값(관측용)은 이번 스텝 배정 단말들의 평균 RB 수 n_ref 로 나눈 값으로 채운다.
   2.6 GHz(NR n41)는 TDD 라 상·하향 채널이 같다(채널 상호성). 그래서 채널 파일은 그대로 쓴다.
2) 절단 섀넌 (3GPP TR 36.942 Annex A, 상향 Table A.2 의 alpha 0.4) 으로 SINR -> 스펙트럼 효율 변환.
3) TDD 상향 시간 비율(config.UL_TIME_FRACTION, 40%)을 곱해 평균 전송 효율로 쓴다.

잡음전력은 kTB x 기지국 잡음지수 5 dB 로 계산한다 (config.NOISE_W, 약 9.4e-15 W/RB).
"""
import h5py
import numpy as np
from channels.quadriga import QuadrigaChannel

from . import config as C


def _rx_snr(gain, power_per_rb):
    return power_per_rb * gain * C.BS_RX_GAIN / C.NOISE_W


def best_prb_count(gain_rbs: np.ndarray) -> int:
    """배정받은 RB 들의 이득으로, 단말 전송률이 최대가 되는 사용 RB 수 k 를 고른다.

    상향은 전력이 고정(0.2 W)이라 RB 를 늘리면 RB당 SINR 이 떨어진다. 셀 가장자리 단말에 RB 를
    많이 주면 SINR 이 -10 dB 아래로 떨어져 오히려 전송률이 0 이 될 수 있다. 실제 기지국은 단말의
    전력 여유(PHR)를 보고 PRB 수를 줄이므로, 이득이 좋은 RB 부터 k 개만 쓰는 것으로 모의한다.
    """
    g = np.sort(gain_rbs)[::-1]
    k = np.arange(1, len(g) + 1)
    se = C.truncated_shannon(_rx_snr(g[None, :], C.UE_TX_POWER_W / k[:, None]))  # (k, RB)
    rate = np.where(np.arange(len(g))[None, :] < k[:, None], se, 0.0).sum(axis=1)
    return int(k[np.argmax(rate)]) if rate.max() > 0 else 1


def uplink_se(gain_ue_rb: np.ndarray, alloc_ue_rb: np.ndarray, n_ref: float) -> np.ndarray:
    """gain_ue_rb: (UE, RB) 경로이득, alloc_ue_rb: (UE, RB) 0/1 배정 -> (UE, RB) 스펙트럼 효율.

    배정받은 단말: 그중 best_prb_count 개 RB 에만 전력을 나눠 싣고, 나머지 배정 RB 는 0 (낭비).
    배정 없는 단말·RB: 관측용으로 P/n_ref 기준 값을 채운다 (실제 전송에는 쓰이지 않음).
    """
    se = C.truncated_shannon(_rx_snr(gain_ue_rb, C.UE_TX_POWER_W / n_ref))
    for u in np.nonzero(alloc_ue_rb.sum(axis=1))[0]:
        rbs = np.nonzero(alloc_ue_rb[u])[0]
        k = best_prb_count(gain_ue_rb[u, rbs])
        used = rbs[np.argsort(gain_ue_rb[u, rbs])[::-1][:k]]
        se[u, rbs] = 0.0
        se[u, used] = C.truncated_shannon(_rx_snr(gain_ue_rb[u, used], C.UE_TX_POWER_W / k))
    return se


class TacticalQuadrigaChannel(QuadrigaChannel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scenario_name = C.SCENARIO
        self.channels_path = (f"{self.root_path}/mult_slice_channel_generation/results/"
                              f"{C.SCENARIO}/freq_channel/")

    def step(self, step_number, episode_number, mobilities, sched_decision=None):
        assoc, ep, changed = self.choose_episode(episode_number, self.current_episode_number)
        if changed:
            self.current_episode_number = episode_number
            if self.file is not None:
                self.file.close()
            assoc = C.source_episode(assoc)   # 노드 고정 에피소드는 같은 배치의 정상 에피소드 채널을 씀
            self.file = h5py.File(f"{self.channels_path}assoc_{assoc}/ep_{ep}/target_cell_power.mat", "r")
        gain = np.array(self.file["target_cell_power"][step_number, :, :, :, :])
        gain = np.squeeze(gain.transpose())[:, :C.NUM_RBS]         # (UE, RB), 채널 파일은 135 RB

        if C.LINK == "downlink":                                   # 원저자 방식 (비교용)
            sinr = (self.transmission_power / self.num_available_rbs[0]) * gain / self.thermal_noise_power
            self.spectral_efficiencies = C.truncated_shannon(sinr)
            return np.array([self.spectral_efficiencies])

        if sched_decision is not None and np.any(sched_decision):
            alloc = np.asarray(sched_decision)[0]                  # (UE, RB)
            per_ue = alloc.sum(axis=1)
            n_ref = per_ue[per_ue > 0].mean()
        else:                                                      # 리셋 직후: 배정 정보 없음
            alloc = np.zeros_like(gain)
            n_ref = C.UL_REF_RBS
        self.spectral_efficiencies = uplink_se(gain, alloc, n_ref) * C.UL_TIME_FRACTION  # TDD 상향 시간 비율
        return np.array([self.spectral_efficiencies])
