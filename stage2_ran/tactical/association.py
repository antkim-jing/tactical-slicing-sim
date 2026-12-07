"""전술 시나리오: 4개 슬라이스(C2, UxV, ISR, AIoT)를 항상 활성화하는 연결 클래스.

원저자 MultSliceAssociation 을 상속해서 '슬라이스 종류·개수·UE 수를 정하는 부분'만 바꿨다.
에피소드 데이터를 읽는 부분(학습·시험 때)은 원저자 코드를 그대로 쓴다.
"""
import numpy as np
from associations.mult_slice import MultSliceAssociation

from . import config as C


class TacticalAssociation(MultSliceAssociation):
    def __init__(self, ues, max_number_ues, max_number_basestations, max_number_slices,
                 rng=np.random.default_rng(), root_path=".", generator_mode=False,
                 slice_req_changed=True, scenario_name=C.SCENARIO, load=None):
        super().__init__(ues, max_number_ues, max_number_basestations, max_number_slices,
                         rng, root_path, generator_mode, slice_req_changed, scenario_name)
        self.scenario_name = C.SCENARIO
        self.maximum_number_scenarios = C.NUM_EPISODES
        self.slice_types = C.SLICE_NAMES
        self.load = load  # 생성 모드에서만 사용 ("normal" / "high")
        self.slice_type_model = {name: self._model(name) for name in C.SLICE_NAMES}

    def _model(self, name):
        s = C.SLICES[name]
        # 처리량 요구값은 트래픽과 같은 배율을 곱한다. 트래픽만 키우면 ISR 처럼 요구값=제공량인 슬라이스가
        # 패킷을 27% 잃어도 '요구 12 Mbps 이상 전송'으로 충족 판정되는 문제가 생긴다 (docs/02 6.7절).
        # 지연 요구값은 그대로 둔다.
        params = {
            f"par{i + 1}": {"name": p, "value": v * C.TRAFFIC_SCALE if p == "throughput" else v,
                            "unit": u, "operator": self.expectation_params[op]}
            for i, (p, v, u, op) in enumerate(s["intents"])
        }
        model = {
            "name": name,
            "priority": s["priority"],
            "parameters": params,
            "ues": {
                "buffer_size": s["buffer_size"],
                "buffer_latency": s["buffer_latency"],
                "message_size": s["message_size"],
                "mobility": s["mobility"],
                "traffic": 0.0,  # 아래에서 부하별 UE당 트래픽으로 채움
                "min_number_ues": 0,
                "max_number_ues": 0,
            },
        }
        if self.load is not None:
            L = C.LOADS[self.load]
            n = L["ues"][name]
            model["ues"]["traffic"] = L["total_mbps"][name] / n * C.TRAFFIC_SCALE
            model["ues"]["min_number_ues"] = model["ues"]["max_number_ues"] = n
            scale = L.get("req_scale", {}).get(name, 1.0)   # 노드 고정 부하: 처리량 요구도 단말당 트래픽만큼 올림
            for par in params.values():
                if par["name"] == "throughput":
                    par["value"] *= scale
        return model

    def step(self, basestation_ue_assoc, basestation_slice_assoc, slice_ue_assoc, slice_req,
             step_number, episode_number):
        if not self.generator_mode:
            return super().step(basestation_ue_assoc, basestation_slice_assoc, slice_ue_assoc,
                                slice_req, step_number, episode_number)
        if step_number == 0:
            # 슬롯 0~3 에 C2, UxV, ISR, AIoT 를 고정 배치 (슬롯 4 는 비움)
            self.slices_to_use = np.arange(len(C.SLICE_NAMES))
            basestation_slice_assoc[0, :] = 0
            basestation_slice_assoc[0, self.slices_to_use] = 1
            slice_req = {f"slice_{i}": {} for i in range(self.max_number_slices)}
            for i, name in enumerate(C.SLICE_NAMES):
                slice_req[f"slice_{i}"] = self.slice_type_model[name]
            counts = [C.LOADS[self.load]["ues"][n] for n in C.SLICE_NAMES]
            ue_ids = self.rng.choice(self.max_number_ues, int(np.sum(counts)), replace=False)
            slice_ue_assoc[:] = 0
            start = 0
            for i, n in enumerate(counts):
                slice_ue_assoc[i, ue_ids[start:start + n]] = 1
                start += n
            basestation_ue_assoc = np.array([np.sum(slice_ue_assoc, axis=0)])
            self.update_ues(slice_ue_assoc, self.slices_to_use, slice_req)
        return basestation_ue_assoc, basestation_slice_assoc, slice_ue_assoc, slice_req
