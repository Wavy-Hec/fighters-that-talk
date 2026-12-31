"""The scripts as you run them: train, carry on, record, compare, and stop halfway."""
import multiprocessing
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageSequence
from stable_baselines3 import PPO

import train
from games import TEAM_GAMES, open_games
from games.speaking_lessons import SpeakingLessons

ROOT = Path(__file__).parent.parent


def test_pokemon_trains_with_saved_games(tmp_path, monkeypatch):
    def open_nothing(name, copies, saves=None):
        sys.exit(f"saves in {saves}")

    monkeypatch.setattr(train, "open_games", open_nothing)
    monkeypatch.setattr(sys, "argv", ["train.py", "pokemon", "--runs", str(tmp_path)])
    with pytest.raises(SystemExit, match="saves in .*/pokemon/saves"):
        train.main()


def run(*command):
    result = subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def error_of(*command):
    result = subprocess.run([sys.executable, *map(str, command)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and "Traceback" not in result.stderr
    return result.stderr


@pytest.mark.parametrize("game", [
    "pong", "doom-basic", "surround-1v1", "pong-2v2", "pong-2v2-talk", "doom-2v2-ping", "doom-crew-talk",
])
def test_every_script(game, tmp_path):
    run("train.py", game, "--steps", 512, "--copies", 2, "--runs", tmp_path)
    agent = tmp_path / game / "agent.zip"
    assert agent.exists()
    first = agent.read_bytes()

    run("train.py", game, "--steps", 2048, "--copies", 2, "--runs", tmp_path)
    assert agent.read_bytes() != first, "it did not learn any more"
    rivals_kept = len(list((tmp_path / game / "past").glob("*.zip")))
    assert rivals_kept == (2 if game in TEAM_GAMES else 0)  # one older version from each run

    gif = tmp_path / "clip.gif"
    out = run("record.py", game, "--seconds", 2, "--runs", tmp_path, "--out", tmp_path / "clip")  # .gif is added
    assert out.startswith(f"This is the agent in {tmp_path / game}") and "2,048 steps" in out
    with Image.open(gif) as clip:
        length = sum(picture.info["duration"] for picture in ImageSequence.Iterator(clip))
        assert clip.format == "GIF" and clip.n_frames > 5 and length == pytest.approx(2000, abs=90)

    result = run("versus.py", game, "--games", 2, "--runs", tmp_path)
    assert ("points per match" if game in TEAM_GAMES else "over 2 tries") in result
    if game.endswith("-talk"):
        assert "a word tells " in run("words.py", game, "--steps", 20, "--runs", tmp_path)
        assert agent.with_name("words.png").exists()


def test_the_same_command_carries_on(tmp_path):
    def training(steps, *options):
        return run("train.py", "pong", "--steps", steps, "--copies", 2, "--runs", tmp_path, *options)

    saved = tmp_path / "pong" / "agent.zip"
    assert "carries on" not in training(512)
    assert PPO.load(saved).learning_rate == 0.00025
    assert "It carries on from 512 steps." in training(1024, "--learning-rate", 0.0001)
    assert PPO.load(saved).num_timesteps == 1024 and PPO.load(saved).learning_rate == 0.0001
    scale = pickle.loads((tmp_path / "pong" / "scale.pkl").read_bytes())
    assert scale.ret_rms.count > 1000, "the scale only remembers the second run"
    before = saved.read_bytes()
    assert "already has 1,024 steps" in training(1024)
    assert saved.read_bytes() == before, "a finished agent must not change"


def test_an_agent_that_can_only_play(tmp_path):
    run("train.py", "pong", "--steps", 256, "--copies", 2, "--runs", tmp_path)
    (tmp_path / "pong" / "scale.pkl").unlink()  # the included agents do not have it either
    assert "can only play" in error_of("train.py", "pong", "--steps", 512, "--copies", 2, "--runs", tmp_path)


def test_an_agent_with_other_buttons(tmp_path):
    run("train.py", "pong", "--steps", 256, "--copies", 2, "--runs", tmp_path)
    (tmp_path / "pong").rename(tmp_path / "boxing")  # Boxing has more buttons than Pong
    assert "other buttons" in error_of("train.py", "boxing", "--steps", 512, "--copies", 2, "--runs", tmp_path)
    assert "other buttons" in error_of("record.py", "boxing", "--runs", tmp_path)


def test_without_an_agent_of_your_own(tmp_path):
    """The scripts use the included agents then, but still save their files in runs/."""
    for script, *options in (["record.py", "--seconds", 1], ["words.py", "--steps", 20], ["versus.py", "--games", 1]):
        printed = run(script, "pong-2v2-talk", *options, "--runs", tmp_path)
        assert printed.startswith("This is the agent that comes with the project"), script
    assert "against the silent team" in printed, "both teams are included"
    clip, words = sorted(file.name for file in (tmp_path / "pong-2v2-talk").iterdir())
    assert clip.startswith("included-") and words == "words.png", "the clip must not replace one of your own agent"


@pytest.mark.parametrize("game, stop, reaches", [
    ("doom-2v2", signal.SIGINT, "only the script"),
    ("doom-2v2", signal.SIGTERM, "only the script"),
    ("doom-2v2", signal.SIGTERM, "everything"),
    ("doom-basic", signal.SIGTERM, "everything"),  # the way a cluster ends a job
])
def test_stopping_training_closes_doom(game, stop, reaches, tmp_path):
    training = subprocess.Popen(
        [sys.executable, "-u", "train.py", game, "--copies", "1", "--runs", tmp_path],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True,
    )
    try:
        assert "Training" in training.stdout.readline()
        time.sleep(2)
        if reaches == "everything":
            os.killpg(training.pid, stop)
        else:
            training.send_signal(stop)
        training.wait(timeout=30)
        time.sleep(1)
        processes = ["ps", "-s", str(training.pid), "-o", "stat=,args="]
        left = subprocess.run(processes, capture_output=True, text=True).stdout.splitlines()
        assert not [line for line in left if not line.startswith("Z")]  # Z means that it has ended already
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(training.pid)])


@pytest.mark.parametrize("seconds", [0, 3], ids=["starting", "playing"])
def test_stopping_recording_closes_doom(seconds, tmp_path):
    def copies():
        return subprocess.run(["pgrep", "-s", str(filming.pid), "-f", "vizdoom/vizdoom "], capture_output=True).stdout

    clip = tmp_path / "clip.gif"
    filming = subprocess.Popen(
        [sys.executable, "record.py", "doom-2v2", "--seconds", "600", "--runs", tmp_path, "--out", clip],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        deadline = time.time() + 40
        while not copies() and time.time() < deadline:
            time.sleep(0.1)
        assert copies(), "no match ever started"
        time.sleep(seconds)
        filming.terminate()
        assert "Traceback" not in filming.communicate(timeout=40)[1]
        time.sleep(1)
        assert not copies()
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(filming.pid)])


def test_progress():
    agent = SimpleNamespace(num_timesteps=110_000, ep_info_buffer=[{"r": 10}, {"r": 21}])
    line = train.progress(agent, start=100_000, goal=200_000, seconds=60)
    assert line == "110,000 of 200,000 steps, average score 15.5, about 9 min left"
    agent.num_timesteps = 201_000  # it always finishes the round it is in
    assert train.progress(agent, start=100_000, goal=200_000, seconds=60).endswith("about 0 min left")
    agent.ep_info_buffer = []
    assert "no score yet" in train.progress(agent, start=100_000, goal=200_000, seconds=60)


@pytest.mark.parametrize("game, lessons", [("pong-2v2", 0), ("pong-2v2-talk", 2), ("doom-2v2-ping", 2)])
def test_only_teams_that_talk_or_ping_get_lessons(game, lessons, tmp_path, monkeypatch):
    given = []
    monkeypatch.setattr(SpeakingLessons, "lesson", lambda self: given.append(self))
    monkeypatch.setattr(train, "REPORT_EVERY", 500)  # so it trains in two parts
    monkeypatch.setattr(sys, "argv", f"train.py {game} --steps 1000 --copies 1 --runs {tmp_path}".split())
    train.main()  # two rounds of 128 steps for four players
    assert len(given) == lessons
    assert len(set(given)) <= 1, "the second part has to remember what the words mean"


def test_saving_older_versions(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, "REPORT_EVERY", 1)  # after every 128 steps of each player
    monkeypatch.setattr(train, "SAVE_EVERY", 1)
    monkeypatch.setattr(sys, "argv", f"train.py pong-2v2-talk --steps 3584 --copies 4 --runs {tmp_path}".split())
    train.main()
    # 4 matches have 16 players, but only 14 of them learn, and 14 x 128 is 1792.
    assert {file.stem for file in (tmp_path / "pong-2v2-talk" / "past").iterdir()} == {"1792", "3584"}
    reports = [line for line in capsys.readouterr().out.splitlines() if "steps," in line]
    assert [line.split(" steps")[0] for line in reports] == ["1,792 of 3,584", "3,584 of 3,584"]


@pytest.mark.parametrize("game", ["pong", "pong-2v2"])
def test_ctrl_c(game, tmp_path):
    training = subprocess.Popen(
        [sys.executable, "-u", "train.py", game, "--copies", "2", "--runs", tmp_path],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        assert "Training" in training.stdout.readline()
        time.sleep(2)
        os.killpg(training.pid, signal.SIGINT)  # in a terminal, Ctrl+C reaches the copies of the game too
        _, errors = training.communicate(timeout=30)
        assert "Traceback" not in errors and errors.splitlines()[-1].startswith("stopped")
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(training.pid)])


def test_ctrl_c_when_the_copies_stop_first(tmp_path, monkeypatch):
    def ctrl_c(*_, **__):
        for copy in multiprocessing.active_children():
            copy.terminate()
            copy.join()
        raise KeyboardInterrupt

    monkeypatch.setattr(train.PPO, "learn", ctrl_c)
    monkeypatch.setattr(sys, "argv", f"train.py pong --copies 2 --runs {tmp_path}".split())
    with pytest.raises(SystemExit, match="There was no save yet"):
        train.main()


@pytest.mark.parametrize("problem", ["one copy crashed", "one answer was read already"])
def test_closing_never_hangs(problem):
    games = open_games("pong", copies=2)
    copies = games.venv.processes
    games.reset()
    if problem == "one copy crashed":
        copies[0].kill()
        copies[0].join()
    games.venv.waiting = True  # a step is going on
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


def test_stopping_mid_save(tmp_path):
    class StoppedHalfway:
        def save(self, path):
            Path(path).write_bytes(b"half")
            raise KeyboardInterrupt

    (tmp_path / "agent.zip").write_bytes(b"old agent")
    with pytest.raises(KeyboardInterrupt):
        train.save(StoppedHalfway(), None, tmp_path)
    assert (tmp_path / "agent.zip").read_bytes() == b"old agent"


def test_unknown_game():
    error = error_of("train.py", "tetris")
    assert "doom-basic" in error and "pong-2v2" in error
