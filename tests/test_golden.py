# The env against a recording of itself, so a tidy-up that changes results gets caught. Re-record
# only when a change is meant to change results:
#
#     python -m tests.test_golden

from dataclasses import replace
from pathlib import Path

import torch

from racing.env import RaceConfig, RaceEnv
from sim.params import DroneParams

GOLDEN = Path(__file__).with_name("golden_rollout.pt")


def rollout():
    # wear and the sensor on, so the wear and the 33 number observation are in it too
    cfg = RaceConfig(wear_sensor=True, drone=replace(DroneParams(), wear_rate=0.075))
    env = RaceEnv(8, cfg, device="cpu", seed=0)
    g = torch.Generator().manual_seed(1)
    rewards = []
    for _ in range(400):
        obs, reward, done, _ = env.step(torch.rand(8, 4, generator=g) * 2 - 1)
        rewards.append(reward)
    return {
        "obs": obs,
        "rewards": torch.stack(rewards),
        "state": env.drones.state,
        "gates": env.gate_pos,
        "episodes": env.pop_episodes(),
    }


def test_rollout_matches_the_recording():
    recorded = torch.load(GOLDEN, weights_only=True)
    for name, value in rollout().items():
        assert torch.equal(value, recorded[name]), name


if __name__ == "__main__":
    torch.save(rollout(), GOLDEN)
    print("recorded", GOLDEN)
