from pathlib import Path

from racing.live import Race
from racing.policy import load_policy

MODEL = Path(__file__).resolve().parents[1] / "models" / "baseline_nowear_g995"


def test_committed_model_flies_in_the_viewer():
    # pins the checkpoint format, the race config in it, and the frame the viewer reads
    race = Race(*load_policy(MODEL, "model_6500.pt"))
    frames = race.step(2)["frames"]
    assert len(frames) == 2
    assert set(frames[0]) == {"race", "p", "q", "a", "life", "spin", "settings", "gates", "t", "passed"}
    assert len(frames[0]["gates"]) == 2 and set(frames[0]["gates"][0]) == {"c", "d", "a"}
