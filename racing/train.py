"""Train a racing policy with PPO. RSL-RL does the PPO maths and the networks, this loop does the
logging, evaluation and saving.

    python -m racing.train --name first --minutes 10
    python -m racing.train --name tuned --minutes 30 --from runs/<run>/checkpoints/model_3100.pt
    python -m racing.train --name seed1 --seed 1 --updates 8000

Everything lands in runs/<date>_<name>/:
    config.json         every setting, the git commit, library versions, GPU
    updates.csv         one row per PPO update (trainer stats + episode averages)
    episodes.csv.gz     one row per finished training episode
    eval.csv            deterministic test every --eval-every updates, always from the same seed
    checkpoints/        model_<iteration>.pt, and model_final.pt

Watch the result with: python -m racing.live runs/<run>
"""

import argparse
import csv
import gzip
import json
import math
import platform
import subprocess
import time
from dataclasses import replace
from datetime import datetime
from importlib import metadata
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import EmpiricalNormalization

from racing.env import EPISODE_COLUMNS, RaceConfig, RaceEnv
from racing.evaluate import episode_stats, evaluate
from racing.policy import BOUNDS_COEF, POLICY, BoundedActorCritic
from sim.params import DroneParams

REPO = Path(__file__).resolve().parents[1]

PPO_SETTINGS = dict(
    num_learning_epochs=5,
    num_mini_batches=4,  # few big minibatches, the update is the slow part on a GPU
    clip_param=0.2,
    gamma=0.999,  # looks ~20 s ahead at 50 Hz, a whole race. 0.995 (~4 s) never saw wear's later cost
    lam=0.95,
    value_loss_coef=1.0,
    entropy_coef=0.005,
    learning_rate=1e-3,
    max_grad_norm=1.0,
    schedule="adaptive",  # learning rate follows the KL between old and new policy
    desired_kl=0.01,
)
STEPS_PER_ENV = 24  # per update, so 4096 envs -> ~98k samples per update
EVAL_SEED = 10_000  # every run's tests start from this seed, so runs compare


def git_state():
    def run(*cmd):
        return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout.strip()

    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}


class CsvLog:
    """Appends dict rows; the header comes from the first row."""

    def __init__(self, path, compress=False):
        self.file = gzip.open(path, "wt", newline="") if compress else open(path, "w", newline="")
        self.writer = None

    def write(self, row):
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


@torch.no_grad()
def warm_up(env, policy, normalizer):
    """For a checkpoint saved without its races in progress: give each drone a random amount of race
    time already gone, then fly one race length on the policy (sampled actions, like the rollouts)
    without learning or logging. Afterwards the drones are spread over their races like in a run
    that never stopped, instead of all starting, and all timing out, at once."""
    env.episode_length_buf = torch.randint(
        0, env.max_episode_length, (env.num_envs,), device=env.device, generator=env.gen
    )
    obs, _ = env.get_observations()
    normalizer.eval()
    for _ in range(env.max_episode_length):
        obs, _, _, _ = env.step(policy.act(normalizer(obs)))
    env.pop_episodes()  # partial races, not logged


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="run")
    ap.add_argument("--minutes", type=float, help="wall time budget (default 10, none with --updates)")
    ap.add_argument("--updates", type=int, help="stop after this update, model_<N>.pt is the last")
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wear-rate", type=float, default=0.0, help="life lost per second at full speed")
    ap.add_argument("--wear-sensor", action="store_true", help="agent sees each motor's life")
    ap.add_argument(
        "--wear-exponent", type=float, default=DroneParams.wear_exponent, help="steepness near full speed"
    )
    ap.add_argument("--eval-every", type=int, default=50, help="updates between deterministic evals")
    ap.add_argument("--eval-envs", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--from", dest="start_from", help="checkpoint to carry on training from")
    ap.add_argument("--gamma", type=float, default=PPO_SETTINGS["gamma"], help="discount factor")
    args = ap.parse_args()
    # an update count compares runs better than wall time, which moves with whatever else the GPU is doing
    if args.minutes is not None:
        budget = args.minutes
    elif args.updates is not None:
        budget = math.inf
    else:
        budget = 10.0
    ppo_settings = {**PPO_SETTINGS, "gamma": args.gamma}

    device = "cuda"
    torch.manual_seed(args.seed)
    drone = replace(DroneParams(), wear_rate=args.wear_rate, wear_exponent=args.wear_exponent)
    cfg = RaceConfig(drone=drone, wear_sensor=args.wear_sensor)
    env = RaceEnv(args.envs, cfg, device=device, seed=args.seed)
    eval_env = RaceEnv(args.eval_envs, cfg, device=device, seed=EVAL_SEED)

    run = REPO / "runs" / f"{datetime.now():%Y-%m-%d_%H%M}_{args.name}"
    (run / "checkpoints").mkdir(parents=True, exist_ok=False)
    config = {
        "args": vars(args),
        "race": cfg.to_dict(),
        "policy": POLICY,
        "ppo": ppo_settings,
        "steps_per_env": STEPS_PER_ENV,
        "bounds_coef": BOUNDS_COEF,
        "eval_seed": EVAL_SEED,
        "git": git_state(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "rsl_rl": metadata.version("rsl-rl-lib"),
        },
        "gpu": torch.cuda.get_device_name(0),
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    (run / "config.json").write_text(json.dumps(config, indent=2))

    obs, _ = env.get_observations()
    policy = BoundedActorCritic(
        obs.shape[1], obs.shape[1], env.num_actions, entropy_coef=PPO_SETTINGS["entropy_coef"], **POLICY
    ).to(device)
    normalizer = EmpiricalNormalization(shape=[obs.shape[1]], until=1.0e8).to(device)
    ppo = PPO(policy, device=device, **ppo_settings)
    ppo.init_storage("rl", env.num_envs, STEPS_PER_ENV, [obs.shape[1]], [obs.shape[1]], [env.num_actions])
    it = 0
    if args.start_from:
        # carry on from a saved model: weights, observation normaliser, optimiser, update count
        ckpt = torch.load(args.start_from, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy"])
        normalizer.load_state_dict(ckpt["normalizer"])
        ppo.optimizer.load_state_dict(ckpt["optimizer"])
        ppo.learning_rate = ppo.optimizer.param_groups[0]["lr"]  # the adaptive rate it reached, not 1e-3
        it = ckpt["iteration"]
        if "env" in ckpt:
            # the races in progress and the random number streams, so it carries on mid-race
            env.load_state_dict(ckpt["env"])
            torch.set_rng_state(ckpt["rng"]["cpu"].cpu())
            torch.cuda.set_rng_state(ckpt["rng"]["cuda"].cpu())
            races = "restored"
        else:
            warm_up(env, policy, normalizer)
            races = "warmed up"
        obs, _ = env.get_observations()
        config["started_from"] = {"checkpoint": args.start_from, "iteration": it, "races": races}
        (run / "config.json").write_text(json.dumps(config, indent=2))

    updates_log, eval_log = CsvLog(run / "updates.csv"), CsvLog(run / "eval.csv")
    episodes_log = CsvLog(run / "episodes.csv.gz", compress=True)
    until = f"update {args.updates}" if args.updates is not None else f"{budget} min"
    print(f"run: {run}\nobs {obs.shape[1]}, envs {args.envs}, until {until}", flush=True)

    # done = updates finished, so --from carries on at the next one
    def save(name, done):
        torch.save(
            {
                "iteration": done,
                "policy": policy.state_dict(),
                "normalizer": normalizer.state_dict(),
                "optimizer": ppo.optimizer.state_dict(),
                "config": config,
                "env": env.state_dict(),
                "rng": {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
            },
            run / "checkpoints" / name,
        )

    obs = normalizer(obs)
    start = time.time()
    while time.time() - start < budget * 60 and (args.updates is None or it <= args.updates):
        t0 = time.time()
        # rollout
        policy.train()
        normalizer.train()
        with torch.inference_mode():
            for _ in range(STEPS_PER_ENV):
                actions = ppo.act(obs, obs)
                obs, rewards, dones, extras = env.step(actions)
                obs = normalizer(obs)
                ppo.process_env_step(rewards, dones, extras)
            ppo.compute_returns(obs)
            mu = ppo.storage.mu  # the policy's mean actions this rollout, before update() clears it
            over = torch.relu(mu.abs() - 1.0)
            drift = {
                "mean_abs_mu": mu.abs().mean().item(),
                "share_mu_out": (over > 0).float().mean().item(),  # means past the [-1, 1] clamp
                "loss_bounds": BOUNDS_COEF * over.pow(2).sum(-1).mean().item(),
            }
        t1 = time.time()
        losses = ppo.update()
        t2 = time.time()

        eps = env.pop_episodes()
        for row in eps.tolist():
            episodes_log.write({"iteration": it, **dict(zip(EPISODE_COLUMNS, row))})
        row = {
            "iteration": it,
            "wall_seconds": round(t2 - start, 2),
            "env_steps": (it + 1) * STEPS_PER_ENV * args.envs,
            "steps_per_second": round(STEPS_PER_ENV * args.envs / (t2 - t0)),
            "collect_seconds": round(t1 - t0, 3),
            "learn_seconds": round(t2 - t1, 3),
            "learning_rate": ppo.learning_rate,
            "action_std": policy.std.mean().item(),  # exploration noise, shrinks as it learns
            "loss_value": losses["value_function"],
            "loss_surrogate": losses["surrogate"],
            # Gaussian entropy from the std (PPO's own number has the bounds loss mixed in)
            "entropy": (0.5 * torch.log(2 * math.pi * math.e * policy.std.detach() ** 2)).sum().item(),
            **drift,
            **episode_stats(eps, cfg.drone.control_hz),
        }
        updates_log.write(row)

        if it % args.eval_every == 0:
            ev = evaluate(policy, normalizer, eval_env, EVAL_SEED)
            eval_log.write(
                {"iteration": it, "env_steps": row["env_steps"], "wall_seconds": row["wall_seconds"], **ev}
            )
            print(
                f"it {it:5d}  {row['wall_seconds']:7.0f}s  {row['steps_per_second'] / 1e3:5.0f}k steps/s  "
                f"train: return {row['mean_return']:6.1f} gates {row['mean_gates']:4.2f} "
                f"crash {row['crash_rate']:.2f}   eval: gates {ev['eval_mean_gates']:5.2f} "
                f"({ev['eval_gates_per_second']:.2f}/s) crash {ev['eval_crash_rate']:.2f}",
                flush=True,
            )
        if it % args.save_every == 0:
            save(f"model_{it}.pt", it + 1)
        it += 1

    save("model_final.pt", it)
    for log in (updates_log, eval_log, episodes_log):
        log.close()
    print(f"done: {it} updates in {(time.time() - start) / 60:.1f} min -> {run}", flush=True)


if __name__ == "__main__":
    main()
