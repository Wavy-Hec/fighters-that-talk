"""The same two commands must work for every kind of game: train, then record."""
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

import train

ROOT = Path(__file__).parent.parent


def run(*command):
    result = subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


@pytest.mark.parametrize("game", ["pong", "doom-basic", "pong-2v2", "pong-2v2-talk", "doom-2v2", "doom-2v2-talk"])
def test_an_agent_can_be_trained_resumed_and_filmed(game, tmp_path):
    run("train.py", game, "--steps", 512, "--copies", 2, "--runs", tmp_path)
    agent = tmp_path / game / "agent.zip"
    assert agent.exists()
    first = agent.read_bytes()

    run("train.py", game, "--steps", 512, "--copies", 2, "--runs", tmp_path, "--resume")
    assert agent.read_bytes() != first, "resuming did not change the agent"
    rivals_kept = len(list((tmp_path / game / "past").glob("*.zip")))
    assert rivals_kept == (2 if "2v2" in game else 0)  # one older version from each run

    gif = tmp_path / "clip.gif"
    out = run("record.py", game, "--seconds", 2, "--runs", tmp_path, "--out", gif)
    assert "trained agent" in out
    with Image.open(gif) as clip:
        assert clip.format == "GIF" and clip.n_frames > 10

    result = run("versus.py", game, "--games", 2, "--runs", tmp_path)
    assert ("of 2 matches" if "2v2" in game else "over 2 tries") in result


def test_resuming_keeps_the_points_scale_learned_so_far(tmp_path):
    # Points are rescaled by what the agent has seen. Starting that over would shake a long run.
    run("train.py", "pong", "--steps", 512, "--copies", 2, "--runs", tmp_path)
    run("train.py", "pong", "--steps", 512, "--copies", 2, "--runs", tmp_path, "--resume")
    scale = pickle.loads((tmp_path / "pong" / "scale.pkl").read_bytes())
    assert scale.ret_rms.count > 1000, "the scale only remembers the second run"


def test_recording_without_an_agent_says_it_is_random(tmp_path):
    out = run("record.py", "pong", "--seconds", 1, "--runs", tmp_path, "--out", tmp_path / "clip.gif")
    assert "random buttons" in out


@pytest.mark.parametrize("stop", [signal.SIGINT, signal.SIGTERM])
def test_stopping_2v2_doom_leaves_no_copies_of_doom_running(stop, tmp_path):
    training = subprocess.Popen(
        [sys.executable, "train.py", "doom-2v2", "--copies", "1", "--runs", tmp_path],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True,
    )
    for line in training.stdout:  # wait until it is really training
        if "total_timesteps" in line:
            break
    training.send_signal(stop)
    training.wait(timeout=30)
    time.sleep(1)
    left = subprocess.run(["ps", "-s", str(training.pid), "-o", "args="], capture_output=True, text=True).stdout
    assert left.strip() == ""


def test_stopping_in_the_middle_of_a_save_keeps_the_old_agent(tmp_path):
    class StoppedHalfway:
        def save(self, path):
            Path(path).write_bytes(b"half an agent")
            raise KeyboardInterrupt

    (tmp_path / "agent.zip").write_bytes(b"the last good agent")
    with pytest.raises(KeyboardInterrupt):
        train.save(StoppedHalfway(), None, tmp_path)
    assert (tmp_path / "agent.zip").read_bytes() == b"the last good agent"


def test_training_never_overwrites_a_saved_agent(tmp_path):
    saved = tmp_path / "pong" / "agent.zip"
    saved.parent.mkdir()
    saved.write_bytes(b"ten hours of work")
    result = subprocess.run(
        [sys.executable, "train.py", "pong", "--steps", "256", "--copies", "2", "--runs", tmp_path],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0 and "--resume" in result.stderr
    assert saved.read_bytes() == b"ten hours of work"


def test_resuming_with_nothing_saved_says_so(tmp_path):
    result = subprocess.run(
        [sys.executable, "train.py", "pong", "--runs", tmp_path, "--resume"], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode != 0 and "nothing to resume" in result.stderr


def test_an_unknown_game_lists_the_real_ones():
    result = subprocess.run([sys.executable, "train.py", "tetris"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert "doom-basic" in result.stderr and "pong-2v2" in result.stderr
