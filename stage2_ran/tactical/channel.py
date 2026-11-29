"""전술 시나리오 채널: 원저자 QuadrigaChannel 에 절단 섀넌 매핑을 적용.

원저자는 SINR 을 섀넌 공식 log2(1+SINR) 로 바로 스펙트럼 효율로 바꾼다. 이 경우 변조 방식의
한계가 반영되지 않아 효율이 15 bit/s/Hz 이상까지 나온다. 여기서는 3GPP TR 36.942 Annex A 의
절단 섀넌 방식으로 바꾼다. SINR 계산(송신전력, 잡음)은 원저자 값을 그대로 쓴다.
"""
import h5py
import numpy as np
from channels.quadriga import QuadrigaChannel

from . import config as C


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
            self.file = h5py.File(f"{self.channels_path}assoc_{assoc}/ep_{ep}/target_cell_power.mat", "r")
        gain = np.array(self.file["target_cell_power"][step_number, :, :, :, :])
        sinr = (self.transmission_power / self.num_available_rbs[0]) * gain / self.thermal_noise_power
        self.spectral_efficiencies = np.squeeze(C.truncated_shannon(sinr).transpose())
        return np.array([self.spectral_efficiencies])
