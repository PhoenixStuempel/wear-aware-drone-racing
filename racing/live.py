# Watch a trained policy race live in the viewer, a new race straight after each one ends.
#
#     python -m racing.live models/sensor_wear/seed2 --checkpoint model_12000.pt

import argparse
import csv
import json
import random
import re
import threading
from dataclasses import replace
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import torch

from racing.env import END_NAMES, EPISODE_COLUMNS, RaceEnv
from racing.policy import load_policy
from sim.drones import LIFE, POS, QUAT, RATE
from sim.params import DroneParams
from viewer.serve import VIEWER_DIR, ViewerFiles, open_in_chrome

# one drone is quicker on the CPU: on the GPU each step is ~15 ms of launch overhead whatever
# the batch size, too close to the 20 ms a step has at 50 Hz
DEVICE = "cpu"
# life lost per second at full rotor speed. A no-wear racer fails about halfway at this
DEFAULT_WEAR_RATE = 0.05
MAX_STEPS = 5  # sim steps per request, MAX_ASK in viewer/live.js


# Update number for the page, from the name when it has one (model_N.pt stores N + 1 inside).
def checkpoint_iteration(run, checkpoint):
    m = re.fullmatch(r"model_(\d+)\.pt", checkpoint)
    if m:
        return int(m.group(1))
    ckpt = torch.load(run / "checkpoints" / checkpoint, map_location="cpu", weights_only=False)
    return int(ckpt["iteration"])


# eval.csv for the viewer's graphs, None if there's none yet. Read fresh, so a live run grows.
def training_history(run):
    path = run / "eval.csv"
    if not path.exists():
        return None
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return {
        "update": [int(r["iteration"]) for r in rows],
        "hours": [round(float(r["wall_seconds"]) / 3600, 3) for r in rows],
        "gates": [round(float(r["eval_mean_gates"]), 2) for r in rows],
        "crashed": [round(100 * float(r["eval_crash_rate"]), 1) for r in rows],  # % of test races
    }


def rounded(v):
    return [round(x, 3) for x in v]


# The live race. step() is called from the web server's threads, so it's locked.
class Race:
    def __init__(self, policy, normalizer, cfg):
        self.policy, self.normalizer, self.cfg = policy, normalizer, cfg
        # the page's settings, for watching not results. They start at what it trained on
        self.settings = {
            "wear": cfg.drone.wear_rate > 0,
            "rate": cfg.drone.wear_rate or DEFAULT_WEAR_RATE,  # used while wear is on
            "default_rate": DEFAULT_WEAR_RATE,
            "seconds": cfg.episode_seconds,
            "default_seconds": cfg.episode_seconds,  # what it was trained on
        }
        self.number = 0  # races so far
        self.cut_short = None  # end record for a race stopped by a settings change
        self.lock = threading.Lock()
        self._new_env()

    def _new_env(self):
        wear = self.settings["rate"] if self.settings["wear"] else 0.0
        # a model trained without wear gets today's wear curve, not whatever its config had
        exponent = self.cfg.drone.wear_exponent if self.cfg.drone.wear_rate > 0 else DroneParams.wear_exponent
        drone = replace(self.cfg.drone, wear_rate=wear, wear_exponent=exponent)
        cfg = replace(self.cfg, episode_seconds=self.settings["seconds"], drone=drone)
        self.env = RaceEnv(1, cfg, device=DEVICE, seed=random.randrange(1 << 30))
        self.env.record = True  # so the last frame of a race is from before the reset
        self.obs, _ = self.env.get_observations()

    # Wear on/off, wear rate (0 to 1), race length (2 to 120 s). Starts a new race.
    def configure(self, wear=None, seconds=None, rate=None):
        with self.lock:
            if wear is not None:
                self.settings["wear"] = bool(wear)
            if rate is not None:
                self.settings["rate"] = min(max(float(rate), 0.0), 1.0)
            if seconds is not None:
                self.settings["seconds"] = min(max(float(seconds), 2.0), 120.0)
            self.cut_short = {"why": "restarted", "gates": int(self.env.gates_passed[0])}
            self.number += 1
            self._new_env()
            return dict(self.settings)

    # One frame per sim step, the JSON viewer/live.js reads. Sim axes, z up.
    #   race       race number, from 0
    #   p, q       position (m) and attitude quaternion (w x y z)
    #   a          the policy's four motor commands, -1 to 1
    #   life       each motor's life, 1 = new
    #   spin       yaw rate, rad/s
    #   settings   what configure() set
    #   gates      the next two: c centre, d the way through, a one side (its roll)
    #   t, passed  seconds into this race, gates passed so far
    #   end        on a race's last step only: why it ended, gates, race length
    #   cut        after a settings change only: the race it stopped
    @torch.no_grad()
    def step(self, count):
        frames = []
        with self.lock:
            for _ in range(count):
                action = self.policy.act_inference(self.normalizer(self.obs)).clamp(-1.0, 1.0)
                self.obs, _, done, _ = self.env.step(action)
                s = self.env.last_state[0].tolist()
                centres, dirs, acrosses = (g[0].tolist() for g in self.env.last_gates)
                frame = {
                    "race": self.number,
                    "p": s[POS],
                    "q": s[QUAT],
                    "a": rounded(action[0].tolist()),
                    "life": [round(v, 4) for v in s[LIFE]],
                    "spin": round(s[RATE][2], 3),  # yaw rate, rad/s
                    "settings": dict(self.settings),
                    "gates": [
                        {"c": rounded(c), "d": rounded(d), "a": rounded(a)}
                        for c, d, a in zip(centres, dirs, acrosses)
                    ],
                }
                if self.cut_short:
                    frame["cut"] = self.cut_short  # the race before this one, stopped by the settings
                    self.cut_short = None
                steps, gates = int(self.env.episode_length_buf[0]), int(self.env.gates_passed[0])
                ended = self.env.pop_episodes()  # also stops the env's episode buffer growing
                if done[0]:
                    row = dict(zip(EPISODE_COLUMNS, ended[0].tolist()))
                    # the env has already reset, so these come from the episode's row
                    steps, gates = int(row["steps"]), int(row["gates"])
                    frame["end"] = {
                        "why": END_NAMES[int(row["end"])],
                        "gates": gates,
                        "seconds": self.settings["seconds"],
                    }
                    self.number += 1
                frame["t"] = round(steps / self.cfg.drone.control_hz, 2)  # s into this race
                frame["passed"] = gates  # gates so far this race
                frames.append(frame)
        return {"frames": frames}


class LiveFiles(ViewerFiles):
    # http.server makes a new handler for every request, so what the requests share sits on the class
    race: Race = None
    run: Path = None
    checkpoint: str = None
    iteration: int = None

    def do_GET(self):
        if urlsplit(self.path).path == "/live/info":
            return self._reply(
                {
                    "run": self.run.name,
                    "checkpoint": self.checkpoint,
                    "iteration": self.iteration,
                    "training": training_history(self.run),
                }
            )
        return super().do_GET()

    def _reply(self, reply):
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/live/step":
            reply = self.race.step(min(max(int(body.get("steps", 1)), 1), MAX_STEPS))
        elif self.path == "/live/settings":
            reply = self.race.configure(body.get("wear"), body.get("seconds"), body.get("rate"))
        else:
            self.send_error(404)
            return
        self._reply(reply)


def main():
    ap = argparse.ArgumentParser(description="Watch a trained policy race live in the viewer.")
    ap.add_argument("run", type=Path)
    ap.add_argument("--checkpoint", default="model_final.pt")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(1)  # tiny tensors, threads only add overhead
    LiveFiles.race = Race(*load_policy(args.run, args.checkpoint))
    LiveFiles.run, LiveFiles.checkpoint = args.run, args.checkpoint
    LiveFiles.iteration = checkpoint_iteration(args.run, args.checkpoint)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(LiveFiles, directory=str(VIEWER_DIR)))
    url = f"http://127.0.0.1:{args.port}/?live"
    print(f"{args.run.name} / {args.checkpoint} live at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        open_in_chrome(url)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
