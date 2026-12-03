# The policy network, and loading a trained one.

import torch
from rsl_rl.modules import ActorCritic, EmpiricalNormalization

from racing.env import RaceConfig

POLICY = dict(
    actor_hidden_dims=[128, 128], critic_hidden_dims=[128, 128], activation="elu", init_noise_std=0.5
)
BOUNDS_COEF = 0.01  # keeps the policy's mean action inside [-1, 1], see BoundedActorCritic


# RSL-RL's actor-critic plus a loss on the mean action going past [-1, 1].
# actions get clamped, so means past 1 all fly the same, drifted out, and the entropy bonus grew
# the noise for free (0.2 -> 2+, crashes 6% -> 18%). A loss on the output, not a reward term.
# Rides in on the entropy term (RSL-RL does loss -= entropy_coef * entropy), so no copied update
class BoundedActorCritic(ActorCritic):
    def __init__(self, *args, entropy_coef, **kwargs):
        super().__init__(*args, **kwargs)
        self.entropy_coef = entropy_coef

    @property
    def entropy(self):
        over = torch.relu(self.distribution.mean.abs() - 1.0).pow(2).sum(dim=-1)
        return super().entropy - BOUNDS_COEF / self.entropy_coef * over


# Policy, normaliser (CPU, eval mode) and race config from a checkpoint.
def load_policy(run, checkpoint):
    ckpt = torch.load(run / "checkpoints" / checkpoint, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    num_obs = ckpt["normalizer"]["_mean"].shape[-1]
    policy = ActorCritic(num_obs, num_obs, 4, **config["policy"])  # bounds loss is training only
    policy.load_state_dict(ckpt["policy"])
    normalizer = EmpiricalNormalization(shape=[num_obs])
    normalizer.load_state_dict(ckpt["normalizer"])
    policy.eval()
    normalizer.eval()
    return policy, normalizer, RaceConfig.from_dict(config["race"])
