"""Scoring a policy: averages over a batch of finished episodes (training's and the test's), and
the deterministic test that runs every --eval-every updates."""

import torch

from racing.env import END_NAMES, END_TIMEOUT, EPISODE_COLUMNS, REWARD_TERMS
from sim.drones import LIFE, ROTOR, VEL

WORN = 0.3  # a motor under this much life counts as nearly worn out
PHASES = 4  # the test's pacing numbers split the race into this many equal parts


def episode_stats(eps, hz, prefix=""):
    """Averages over a batch of finished episodes (rows as in EPISODE_COLUMNS). An empty batch
    still gives every key (as NaN) so the CSV columns never change."""
    if len(eps) == 0:
        return {k: float("nan") for k in episode_stats(torch.zeros(1, len(EPISODE_COLUMNS)), hz, prefix)}
    col = {name: eps[:, i] for i, name in enumerate(EPISODE_COLUMNS)}
    out = {
        "episodes": len(eps),
        "mean_return": col["return"].mean().item(),
        "mean_steps": col["steps"].mean().item(),
        "mean_gates": col["gates"].mean().item(),
        "max_gates": col["gates"].max().item(),
        "gates_per_second": (col["gates"] / (col["steps"] / hz)).mean().item(),
        "mean_speed": col["mean_speed"].mean().item(),
        "mean_command": col["mean_command"].mean().item(),
        "mean_spin": col["mean_spin"].mean().item(),  # rad/s, yaw
        "max_spin": col["max_spin"].mean().item(),
        "mean_life_used": col["life_used"].mean().item(),
        "mean_life_spread": col["life_spread"].mean().item(),  # most minus least worn motor at the end
        "high_speed_share": col["high_speed"].mean().item(),  # motor time above HIGH_SPEED of max
        # crashed with a motor nearly worn out, rather than an ordinary flying mistake
        "crash_worn": ((col["end"] != END_TIMEOUT) & (col["min_life"] < WORN)).float().mean().item(),
    }
    for k, name in enumerate(END_NAMES):
        out[f"end_{name}"] = (col["end"] == k).float().mean().item()
    out["crash_rate"] = 1.0 - out["end_timeout"]  # timeout = flew the whole race
    for t in REWARD_TERMS:
        out[f"r_{t}"] = col[f"r_{t}"].mean().item()
    return {prefix + k: v for k, v in out.items()}


@torch.no_grad()
def evaluate(policy, normalizer, env, seed):
    """Mean action (no sampling), from the same seed every time. Each env's first episode only,
    otherwise quick crashers would count several times.

    Same seed means every test race starts on the same first three gates. After that a new gate
    is drawn every step and kept when the drone passes one, so the later gates depend on when it
    got there: two policies, or one policy at two checkpoints, fly different courses from gate 4
    on. Over 512 races the courses come from the same mix, which is what makes tests compare.

    Also pacing: the race split into PHASES equal parts, with the speed, gates per second and
    rotor speed in each (over drones still on their first race) and the lowest motor's life at
    the end of each. A late push, or saving life early to spend later, shows up here."""
    policy.eval()
    normalizer.eval()
    env.gen.manual_seed(seed)
    env.record = True  # last_state = each step before any reset, so a drone's last step counts too
    obs, _ = env.reset()
    steps, hz, dev = env.max_episode_length, env.cfg.drone.control_hz, env.device
    top = env.cfg.drone.max_rotor_speed
    first = torch.ones(env.num_envs, dtype=torch.bool, device=dev)  # still on its first race
    # sums for each part of the race, over the drones still on their first race
    speed, gates, rotor, drone_steps = (torch.zeros(PHASES, device=dev) for _ in range(4))
    life, life_drones = torch.zeros(PHASES, device=dev), torch.zeros(PHASES, device=dev)  # at each part's end
    for t in range(steps):
        passed_before = env.gates_passed.clone()
        obs, _, done, _ = env.step(policy.act_inference(normalizer(obs)))
        k = t * PHASES // steps
        s = env.last_state
        # a gate passed on a race's last step is missed (the count has reset), rare enough to ignore
        passed = (env.gates_passed - passed_before).clamp(min=0) * ~done.bool()
        speed[k] += (s[:, VEL].norm(dim=-1) * first).sum()
        gates[k] += (passed * first).sum()
        rotor[k] += ((s[:, ROTOR] / top).mean(-1) * first).sum()
        drone_steps[k] += first.sum()
        if (t + 1) * PHASES % steps == 0:  # last step of a part
            life[k] += (s[:, LIFE].min(-1).values * first).sum()
            life_drones[k] += first.sum().float()
        first &= ~done.bool()
    env.record = False

    first_rows = {}
    for row in env.pop_episodes():  # time order, so setdefault keeps each env's first (row[0] = env)
        first_rows.setdefault(int(row[0]), row)
    rows = torch.stack(list(first_rows.values())) if first_rows else torch.zeros(0, len(EPISODE_COLUMNS))
    stats = episode_stats(rows, hz, prefix="eval_")
    speed, gates, rotor, drone_steps = speed.tolist(), gates.tolist(), rotor.tolist(), drone_steps.tolist()
    life, life_drones = life.tolist(), life_drones.tolist()
    for k in range(PHASES):
        n, m = drone_steps[k], life_drones[k]  # blank when no drone is left that far in
        stats[f"eval_speed_p{k + 1}"] = speed[k] / n if n else float("nan")
        stats[f"eval_gates_per_second_p{k + 1}"] = gates[k] / n * hz if n else float("nan")
        stats[f"eval_rotor_p{k + 1}"] = rotor[k] / n if n else float("nan")
        stats[f"eval_life_end_p{k + 1}"] = life[k] / m if m else float("nan")
    return stats
