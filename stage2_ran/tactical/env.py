"""전술 시나리오 환경 생성 도우미. 원저자 MARLCommEnv 에 전술 클래스를 끼워 넣는다."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAHUM = os.path.abspath(os.path.join(HERE, "..", "external", "nahum"))
if NAHUM not in sys.path:
    sys.path.insert(0, NAHUM)

from mobilities.simple import SimpleMobility  # noqa: E402
from sixg_radio_mgmt import MARLCommEnv  # noqa: E402
from traffics.mult_slice import MultSliceTraffic  # noqa: E402

from . import config as C  # noqa: E402
from .association import TacticalAssociation  # noqa: E402
from .channel import TacticalQuadrigaChannel  # noqa: E402


def install_env_config():
    """환경 설정 파일을 원저자 폴더에 넣는다. 기록(hist)은 실행 위치와 상관없이 원저자 폴더 아래에 저장."""
    os.makedirs(os.path.join(NAHUM, "env_config"), exist_ok=True)
    text = open(os.path.join(HERE, "env_config", "tactical.yml"), encoding="utf-8").read()
    text = text.replace("hist_root_path: ./", f"hist_root_path: {NAHUM}/")
    text = text.replace("bandwidths: [100000000.0]", f"bandwidths: [{C.BANDWIDTH_HZ}]")
    text = text.replace("num_available_rbs: [135]", f"num_available_rbs: [{C.NUM_RBS}]")
    text = text.replace("carrier_frequencies: [2600000000.0]", f"carrier_frequencies: [{C.CARRIER_FREQ_HZ}]")
    with open(os.path.join(NAHUM, "env_config", "tactical.yml"), "w", encoding="utf-8") as f:
        f.write(text)


def make_env(agent_name: str, seed: int = 10, initial_episode: int = 0, max_episode=None,
             save_hist: bool = True, simu_name: str = "tactical", channel_class=TacticalQuadrigaChannel):
    install_env_config()
    return MARLCommEnv(channel_class, MultSliceTraffic, SimpleMobility, TacticalAssociation,
                       "tactical", agent_name, seed, root_path=NAHUM,
                       initial_episode_number=initial_episode, simu_name=simu_name, save_hist=save_hist,
                       max_episode_number=max_episode, enable_random_episodes=False)
