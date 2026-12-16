"""Optional DQN experiment for the revised simulation."""
import argparse
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from triage import Shift, CAPACITY, evaluate


class QueueEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Discrete(CAPACITY)
        self.observation_space = gym.spaces.Box(0., 1., (61,), dtype=np.float32)
        self.shift = Shift()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.shift.reset(int(self.np_random.integers(2**31))), {}

    def step(self, action):
        obs, reward, done = self.shift.step(int(action))
        return obs, reward, done, False, {}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=1_000_000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    env = VecNormalize(make_vec_env(QueueEnv, n_envs=8, seed=args.seed))
    model = DQN('MlpPolicy', env, seed=args.seed, learning_rate=lambda f: .001*f,
                buffer_size=100_000, learning_starts=10_000, batch_size=128,
                tau=.005, target_update_interval=1, exploration_fraction=.2,
                max_grad_norm=1., policy_kwargs=dict(net_arch=[256, 256]), verbose=1)
    model.learn(total_timesteps=args.steps)
    model.save('dqn')
    env.save('normalization.pkl')
    env.training = False

    def predict(obs):
        action, _ = model.predict(env.normalize_obs(obs[None, :]), deterministic=True)
        return int(action[0])

    print('DQN', evaluate(predict))
    env.close()
