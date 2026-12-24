"""The same two commands must work for every kind of game: train, then record."""
import multiprocessing
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import train
from games import open_games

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
    assert ("points per match" if "2v2" in game else "over 2 tries") in result
    if game == "pong-2v2-talk":
        assert "pong-2v2-talk: a different word changes" in run("listen.py", game, "--moves", 20, "--runs", tmp_path)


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
    try:
        assert any("total_timesteps" in line for line in training.stdout), "it ended before it was really training"
        training.send_signal(stop)
        training.wait(timeout=30)
        time.sleep(1)
        left = subprocess.run(["ps", "-s", str(training.pid), "-o", "args="], capture_output=True, text=True).stdout
        assert left.strip() == ""
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(training.pid)])


@pytest.mark.parametrize("seconds", [0, 3], ids=["starting", "playing"])
def test_stopping_any_other_script_also_closes_doom(seconds, tmp_path):
    def copies():
        return subprocess.run(["pgrep", "-s", str(filming.pid), "-f", "vizdoom/vizdoom "], capture_output=True).stdout

    filming = subprocess.Popen(
        [sys.executable, "record.py", "doom-2v2", "--seconds", "600", "--runs", tmp_path, "--out", tmp_path / "clip.gif"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
    )
    try:
        deadline = time.time() + 40
        while not copies() and time.time() < deadline:
            time.sleep(0.1)
        assert copies(), "no match ever started"
        time.sleep(seconds)
        filming.terminate()
        filming.wait(timeout=40)
        time.sleep(1)
        assert not copies()
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(filming.pid)])


def test_2v2_training_saves_along_the_way_and_leaves_two_seats_to_an_older_version(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "SAVE_EVERY", 1)  # after every batch of 128 moves
    monkeypatch.setattr(sys, "argv", f"train.py pong-2v2 --steps 3584 --copies 4 --runs {tmp_path}".split())
    train.main()
    # 4 matches have 16 players, but only 14 of them learn, and 14 x 128 is 1792.
    assert {file.stem for file in (tmp_path / "pong-2v2" / "past").iterdir()} == {"1792", "3584"}


@pytest.mark.parametrize("game", ["pong", "pong-2v2"])
def test_ctrl_c_stops_training_without_a_scary_error(game, tmp_path):
    training = subprocess.Popen(
        [sys.executable, "-u", "train.py", game, "--copies", "2", "--runs", tmp_path],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        assert any("total_timesteps" in line for line in training.stdout), "it ended before it was really training"
        os.killpg(training.pid, signal.SIGINT)  # in a terminal, Ctrl+C reaches the copies of the game too
        _, errors = training.communicate(timeout=30)
        assert "Traceback" not in errors and errors.splitlines()[-1].startswith("stopped")
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(training.pid)])


def test_ctrl_c_is_not_scary_either_when_the_copies_of_the_game_stop_first(tmp_path, monkeypatch):
    def ctrl_c(*_, **__):
        for copy in multiprocessing.active_children():
            copy.terminate()
            copy.join()
        raise KeyboardInterrupt

    monkeypatch.setattr(train.PPO, "learn", ctrl_c)
    monkeypatch.setattr(sys, "argv", f"train.py pong --copies 2 --runs {tmp_path}".split())
    with pytest.raises(SystemExit, match="stopped before the first save"):
        train.main()


@pytest.mark.parametrize("problem", ["one copy crashed", "one answer was read already"])
def test_closing_a_solo_game_never_waits_for_an_answer(problem):
    games = open_games("pong", copies=2)
    copies = games.venv.processes
    games.reset()
    if problem == "one copy crashed":
        copies[0].kill()
        copies[0].join()
    games.venv.waiting = True  # a move is going on
    games.venv.remotes[1].send(("step", np.int64(0)))
    if problem == "one answer was read already":
        games.venv.remotes[1].recv()  # Ctrl+C can come between two answers
    closing = threading.Thread(target=games.close, daemon=True)
    closing.start()
    closing.join(timeout=20)
    left = [copy for copy in copies if copy.is_alive()]
    for copy in left:
        copy.kill()
    assert not closing.is_alive() and not left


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


@pytest.mark.parametrize("script, game", [("versus.py", "pong"), ("listen.py", "pong-2v2-talk"), ("play.py", "doom-2v2")])
def test_scripts_that_need_a_trained_agent_say_how_to_get_one(script, game, tmp_path):
    result = subprocess.run([sys.executable, script, game, "--runs", tmp_path], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and result.stderr.strip().endswith(f"Train one first: python train.py {game}")


def test_an_unknown_game_lists_the_real_ones():
    result = subprocess.run([sys.executable, "train.py", "tetris"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert "doom-basic" in result.stderr and "pong-2v2" in result.stderr
