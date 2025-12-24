from stable_baselines3 import PPO
from slither_env import SlitherEnv

from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage, VecFrameStack
 
env = SlitherEnv()

model = PPO(
    'CnnPolicy',
    env,
    verbose=1,
    tensorboard_log='./tensorboard_slither/'
)

model.learn(total_timesteps=10_000)
