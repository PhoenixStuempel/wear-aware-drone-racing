"""The policy: RSL-RL's actor-critic with a loss that keeps the mean action inside [-1, 1], and
loading a trained one back from a checkpoint."""

import torch
from rsl_rl.modules import ActorCritic, EmpiricalNormalization

from racing.env import RaceConfig

POLICY = dict(
    actor_hidden_dims=[128, 128], critic_hidden_dims=[128, 128], activation="elu", init_noise_std=0.5
)
BOUNDS_COEF = 0.01  # keeps the policy's mean action inside [-1, 1], see BoundedActorCritic


class BoundedActorCritic(ActorCritic):
    """RSL-RL's actor-critic plus a loss on the mean action leaving [-1, 1].

    The env clamps actions to [-1, 1], so past the edge a mean of 1.5 and a mean of 50 fly the
    same. Nothing pulls the means back, they drift out, and the entropy bonus widens the Gaussian
    for free since most samples get clamped anyway. Noise went 0.2 -> 2+ and crashes 6% -> 18%
    over a 40 min run. Fix: add BOUNDS_COEF * sum(relu(|mu| - 1)^2) to the training loss. A loss
    on the policy's output, not a reward term, so the reward is untouched.

    RSL-RL's update does `loss -= entropy_coef * entropy`, so the penalty rides in on the entropy
    term (divided by entropy_coef) instead of copying its whole update function. Side effect:
    the "entropy" PPO reports includes it, so train() logs entropy and the penalty separately.
    """

    def __init__(self, *args, entropy_coef, **kwargs):
        super().__init__(*args, **kwargs)
        self.entropy_coef = entropy_coef

    @property
    def entropy(self):
        over = torch.relu(self.distribution.mean.abs() - 1.0).pow(2).sum(dim=-1)
        return super().entropy - BOUNDS_COEF / self.entropy_coef * over


def load_policy(run, checkpoint):
    """A trained policy and its observation normaliser, on the CPU and in eval mode, and the race
    config it was trained on. The bounds loss only matters in training, so a plain ActorCritic."""
    ckpt = torch.load(run / "checkpoints" / checkpoint, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    num_obs = ckpt["normalizer"]["_mean"].shape[-1]
    policy = ActorCritic(num_obs, num_obs, 4, **config["policy"])
    policy.load_state_dict(ckpt["policy"])
    normalizer = EmpiricalNormalization(shape=[num_obs])
    normalizer.load_state_dict(ckpt["normalizer"])
    policy.eval()
    normalizer.eval()
    return policy, normalizer, RaceConfig.from_dict(config["race"])
