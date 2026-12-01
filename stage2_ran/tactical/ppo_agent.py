"""AI 동적 슬라이싱(PPO): 원저자 Intent-Based RRS 를 전술 시나리오에 맞게 고친 것.

원저자 코드에는 두 가지 학습 방식이 있다.
  - IBSched + Ray: 슬라이스 간 에이전트 1개 + 슬라이스 안 에이전트(공유) 여러 개 (MARL)
  - IBSchedSB3: 슬라이스 간 에이전트 1개만 학습하고 슬라이스 안은 라운드로빈으로 고정 (단일 에이전트)
우리는 논문 설계대로 "슬라이스 간 배분만 AI, 슬라이스 안은 라운드로빈"이므로 IBSchedSB3 를 쓴다.
관측(슬라이스별 의도 이탈도·활성 지표·우선순위·트래픽·단말 수·스펙트럼 효율), 보상(의도 충족도,
고우선 슬라이스 위반 시 벌점), 행동(슬라이스별 점수 -> RBG 비율)은 원저자와 같다.

전술 시나리오에 맞춰 바꾼 것
  1) 슬라이스당 최대 단말 수 5 -> 12 (고부하 ISR 12대). 원저자 값이면 관측 배열을 만들 때 오류가 난다.
  2) RBG 크기 5 -> config.RBS_PER_RBG (4). RBG 27개로 정적 분할·몬테카를로와 같은 단위.
  3) 모델·평가 기록 저장 위치를 results/stage4/ 아래로 (원저자는 실행 위치 기준 ./agents/models).
"""
import os
from typing import Optional

import numpy as np
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.ppo.ppo import PPO

from . import config as C
from .env import NAHUM  # noqa: F401  (원저자 폴더를 import 경로에 넣는다)

from agents.ib_sched import IBSched  # noqa: E402
from agents.sb3_callbacks import CustomEvalCallback  # noqa: E402
from agents.sb3_sched import IBSchedSB3  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STAGE4 = os.path.join(ROOT, "results", "stage4")
MAX_UES_PER_SLICE = 12


class TacticalIBSched(IBSched):
    def __init__(self, *args, fix_action_mapping: bool = True, rescale_obs: bool = True,
                 use_reliability: bool = True, **kwargs):
        self.rescale_obs = rescale_obs
        self.use_reliability = use_reliability
        super().__init__(*args, **kwargs)
        self.max_number_ues_slice = MAX_UES_PER_SLICE
        self.rbs_per_rbg = C.RBS_PER_RBG
        self.fix_action_mapping = fix_action_mapping

    # 관측 정규화 (원저자 값 -> 전술 시나리오 값). 슬라이스 간 관측은 슬라이스마다 10개:
    #   [의도 이탈도 3, 활성 지표 3, 우선순위, 트래픽, 단말 수, 스펙트럼 효율]
    # 원저자는 트래픽/120 Mbps, 단말 수/5, 스펙트럼 효율/40 으로 나눈다. 우리 값(단말당 트래픽 최대 12 Mbps,
    # 슬라이스당 최대 12대, 상향 유효 효율 최대 7.4x0.4 = 약 3)에 그대로 쓰면 트래픽·효율이 0~0.1 로 눌려
    # 에이전트가 거의 구분하지 못한다 (2026-12-02 확인). 0~1 범위가 되도록 다시 나눈다.
    OBS_RESCALE = {7: 120.0 / 12.0, 8: 5.0 / MAX_UES_PER_SLICE, 9: 40.0 / 3.0}

    def obs_space_format(self, obs_space):
        if not self.use_reliability:
            # 비교 실험용: 시나리오 파일은 그대로 두고, 에이전트가 보는 요구조건에서만 신뢰성 의도를 뺀다
            req = {}
            for k, v in obs_space["slice_req"].items():
                if v and "parameters" in v:
                    v = dict(v)
                    v["parameters"] = {pk: pv for pk, pv in v["parameters"].items() if pv["name"] != "reliability"}
                req[k] = v
            obs_space = dict(obs_space)
            obs_space["slice_req"] = req
        out = super().obs_space_format(obs_space)
        if self.rescale_obs:
            o = out["player_0"]["observations"]
            for blk in range(len(o) // 10):
                for i, f in self.OBS_RESCALE.items():
                    o[blk * 10 + i] *= f
        return out

    def action_format(self, action_ori, fixed_intra=None):
        """원저자 행동 역매핑 버그 보정 (2026-12-02 단위 테스트로 확인).

        관측은 '정렬 순서 k번째 블록 = 슬라이스 p[k]' (p = sorted_slices) 로 만들어지므로, 에이전트의
        k번째 점수는 슬라이스 p[k] 의 점수여야 한다: score[p[k]] = a[k], 즉 score = a[argsort(p)].
        원저자 action_format 은 score = a[p] 로 옮겨서, p 가 자기 자신의 역순열이 아니면 슬라이스가
        뒤바뀐다 (예: 고부하 p=[4,0,1,3,2] 에서 ISR 블록의 점수가 C2 에 적용됨).
        원저자 함수는 그대로 두고, 그 안의 a[p] 가 a[argsort(p)] 가 되도록 입력을 미리 바꿔 넘긴다:
          a' = a[q[q]] (q = argsort(p)) 이면 a'[p] = a[q]
        """
        if self.fix_action_mapping and isinstance(action_ori, dict) and "player_0" in action_ori:
            q = np.argsort(self.sorted_slices)
            action_ori = dict(action_ori)
            action_ori["player_0"] = np.asarray(action_ori["player_0"])[q[q]]
        return super().action_format(action_ori, fixed_intra=fixed_intra)


class TacticalPPO(IBSchedSB3):
    """슬라이스 간 배분 PPO 에이전트 1개 + 슬라이스 안 라운드로빈."""

    def __init__(self, env, eval_env=None, name: str = "ppo", seed: int = 10, fix_action_mapping: bool = True,
                 rescale_obs: bool = True, use_reliability: bool = True, episode_evaluation_freq: int = 25, number_evaluation_episodes: int = 10,
                 checkpoint_episode_freq: int = 25, eval_initial_env_episode: int = 100):
        cc = env.comm_env
        super().__init__(env, cc.max_number_ues, cc.max_number_slices, cc.max_number_basestations,
                         cc.num_available_rbs, eval_env=eval_env, agent_type="ppo", seed=seed,
                         agent_name=name, episode_evaluation_freq=episode_evaluation_freq,
                         number_evaluation_episodes=number_evaluation_episodes,
                         checkpoint_episode_freq=checkpoint_episode_freq,
                         eval_initial_env_episode=eval_initial_env_episode)
        self.fake_agent = TacticalIBSched(env, cc.max_number_ues, cc.max_number_slices,
                                          cc.max_number_basestations, cc.num_available_rbs,
                                          fix_action_mapping=fix_action_mapping, rescale_obs=rescale_obs,
                                          use_reliability=use_reliability)
        self.dir = os.path.join(STAGE4, "models", name)

    # ---- 경로만 우리 폴더로 바꾼 원저자 init_agent / train / load
    def init_agent(self) -> None:
        os.makedirs(self.dir, exist_ok=True)
        self.callback_evaluation = None
        if self.eval_env is not None:
            self.callback_evaluation = CustomEvalCallback(
                eval_env=self.eval_env,
                log_path=os.path.join(STAGE4, "eval", self.agent_name),
                best_model_save_path=self.dir,
                n_eval_episodes=self.number_evaluation_episodes,
                eval_freq=self.env.comm_env.max_number_steps * self.episode_evaluation_freq,
                verbose=1, warn=False, seed=self.eval_env.comm_env.seed)
        self.callback_checkpoint = CheckpointCallback(
            save_freq=self.checkpoint_frequency, save_path=os.path.join(self.dir, "checkpoints"),
            name_prefix=self.agent_name)
        self.agent = PPO("MlpPolicy", self.env, verbose=0, seed=self.seed,
                         tensorboard_log=os.path.join(STAGE4, "tb", self.agent_name))

    def train(self, total_timesteps: int) -> None:
        callbacks = [c for c in (self.callback_checkpoint, self.callback_evaluation) if c is not None]
        self.agent.learn(total_timesteps=total_timesteps, progress_bar=True, callback=callbacks,
                         log_interval=1)
        self.agent.save(os.path.join(self.dir, "final_model"))

    def load(self, which: str = "best", *_args, **_kw) -> None:
        path = os.path.join(self.dir, "best_model.zip" if which == "best" else "final_model.zip")
        if not os.path.exists(path):
            raise SystemExit(f"모델 파일이 없어요: {path} (먼저 train 을 실행하세요)")
        self.agent = PPO.load(path, self.env)

    def step(self, obs_space: Optional[np.ndarray]) -> np.ndarray:
        return self.agent.predict(np.asarray(obs_space), deterministic=True)[0]
