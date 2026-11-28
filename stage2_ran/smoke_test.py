"""2단계 스모크 테스트: 원저자 코드가 내 PC에서 제대로 도는지 확인.

1) 원저자 네트워크 시나리오 생성기로 에피소드 3개를 만들고
2) 원저자 기준 스케줄러 MARR(활성 슬라이스 균등분할 + 슬라이스 내 RR)를
   MATLAB 없이 쓰는 대체 채널(MimicQuadriga)로 1 에피소드(1,000 step) 실행한 뒤
3) 기록 파일에서 처리량·지연·패킷손실 값을 읽어 출력한다.

사용법 (저장소 최상위에서): python stage2_ran/smoke_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAHUM = os.path.join(HERE, "external", "nahum")
if not os.path.isdir(os.path.join(NAHUM, "sixg_radio_mgmt", "sixg_radio_mgmt")):
    sys.exit("원저자 코드가 없습니다. 먼저 'bash stage2_ran/setup_nahum.sh' 를 실행하세요.")
os.chdir(NAHUM)
sys.path.insert(0, NAHUM)

import numpy as np  # noqa: E402

# 1) 시나리오 생성 (원저자 스크립트를 에피소드 3개, MATLAB용 파일 생성 끔으로 실행)
# 원저자 코드는 associations/data/mult_slice/ 에서 시나리오를 읽음 (이미 있으면 그대로 사용)
assoc_dir = os.path.join(NAHUM, "associations", "data", "mult_slice")
if not os.path.exists(os.path.join(assoc_dir, "ep_2.npz")):
    src = open("gen_assoc_mult_slice.py", encoding="utf-8").read()
    src = (src.replace("number_episodes = 200", "number_episodes = 3")
              .replace("generate_quadriga = True", "generate_quadriga = False"))
    print("[1/3] 네트워크 시나리오 3개 생성 중...")
    exec(compile(src, "gen_assoc_mult_slice.py", "exec"), {"__name__": "__gen__"})

from tqdm import tqdm  # noqa: E402

from agents.marr import MARR  # noqa: E402
from associations.mult_slice import MultSliceAssociation  # noqa: E402
from channels.mimic_quadriga import MimicQuadriga  # noqa: E402
from mobilities.simple import SimpleMobility  # noqa: E402
from sixg_radio_mgmt import MARLCommEnv  # noqa: E402
from traffics.mult_slice import MultSliceTraffic  # noqa: E402

# 2) 1 에피소드 실행 (시나리오 폴더 이름 = simu_name)
print("[2/3] MARR 스케줄러 1 에피소드 실행 중...")
env = MARLCommEnv(MimicQuadriga, MultSliceTraffic, SimpleMobility, MultSliceAssociation,
                  "mult_slice", "marr_smoke", 10, root_path=NAHUM,
                  initial_episode_number=0, simu_name="smoke", save_hist=True,
                  max_episode_number=1, enable_random_episodes=False)
agent = MARR(env, env.comm_env.max_number_ues, env.comm_env.max_number_slices,
             env.comm_env.max_number_basestations, env.comm_env.num_available_rbs, seed=10)
env.set_agent_functions(agent.obs_space_format, agent.action_format, agent.calculate_reward,
                        agent.get_obs_space(), agent.get_action_space())
obs, _ = env.reset(seed=15, options={"initial_episode": 0})
for _ in tqdm(range(env.comm_env.max_number_steps)):
    obs, reward, term, trunc, info = env.step(agent.step(obs))
    if (term["__all__"] if isinstance(term, dict) else term):
        break

# 3) 결과 확인
hist = np.load(os.path.join(NAHUM, "hist", "smoke", "marr_smoke", "ep_0.npz"), allow_pickle=True)
active = hist["basestation_ue_assoc"][:, 0, :] > 0
inc, thr, drop = hist["pkt_incoming"], hist["pkt_throughputs"], hist["dropped_pkts"]
names = [v["name"] for v in hist["slice_req"][0].values() if v]
print("[3/3] 결과")
print("  활성 슬라이스      :", names)
print("  활성 UE 수         :", int(active[0].sum()))
print(f"  평균 버퍼 지연      : {hist['buffer_latencies'][active].mean():.2f} (step 단위)")
print(f"  패킷 손실률         : {100 * drop[active].sum() / max(inc[active].sum(), 1):.2f} %")
print("\n스모크 테스트 성공: 원저자 시뮬레이터가 정상 동작합니다.")
