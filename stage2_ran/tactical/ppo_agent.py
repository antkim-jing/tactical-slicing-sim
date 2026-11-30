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
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_number_ues_slice = MAX_UES_PER_SLICE
        self.rbs_per_rbg = C.RBS_PER_RBG


class TacticalPPO(IBSchedSB3):
    """슬라이스 간 배분 PPO 에이전트 1개 + 슬라이스 안 라운드로빈."""

    def __init__(self, env, eval_env=None, name: str = "ppo", seed: int = 10,
                 episode_evaluation_freq: int = 25, number_evaluation_episodes: int = 10,
                 checkpoint_episode_freq: int = 25, eval_initial_env_episode: int = 100):
        cc = env.comm_env
        super().__init__(env, cc.max_number_ues, cc.max_number_slices, cc.max_number_basestations,
                         cc.num_available_rbs, eval_env=eval_env, agent_type="ppo", seed=seed,
                         agent_name=name, episode_evaluation_freq=episode_evaluation_freq,
                         number_evaluation_episodes=number_evaluation_episodes,
                         checkpoint_episode_freq=checkpoint_episode_freq,
                         eval_initial_env_episode=eval_initial_env_episode)
        self.fake_agent = TacticalIBSched(env, cc.max_number_ues, cc.max_number_slices,
                                          cc.max_number_basestations, cc.num_available_rbs)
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
