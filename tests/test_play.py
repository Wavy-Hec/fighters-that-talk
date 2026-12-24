"""play.py: a person plays 2v2 Doom with trained agents."""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.skipif(not shutil.which("Xvfb"), reason="needs Xvfb, a screen that only exists in memory")


@pytest.fixture(scope="module")
def team(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    train = [sys.executable, "train.py", "doom-2v2-talk", "--steps", "256", "--copies", "1", "--runs", folder]
    subprocess.run(train, cwd=ROOT, capture_output=True, check=True)
    return folder


@pytest.fixture
def playing(team, monkeypatch):
    """Somebody who has just started a match."""
    screen = subprocess.Popen(["Xvfb", ":79", "-screen", "0", "800x600x24", "-nolisten", "tcp"], stderr=subprocess.DEVNULL)
    monkeypatch.setenv("DISPLAY", ":79")
    program = subprocess.Popen(
        [sys.executable, "-u", "play.py", "doom-2v2-talk", "--runs", team],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        deadline = time.time() + 40
        while copies_of_doom(program) < 4 and time.time() < deadline:
            time.sleep(0.2)
        time.sleep(8)  # until everybody has joined the match
        assert program.poll() is None, program.stderr.read()[-1500:]
        yield program
        time.sleep(1)
        assert copies_of_doom(program) == 0, "Doom is still running"
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(program.pid)])
        screen.terminate()
        screen.wait()


def copies_of_doom(program):
    found = subprocess.run(["pgrep", "-s", str(program.pid), "-f", "vizdoom/vizdoom "], capture_output=True).stdout
    return len(found.split())


@pytest.mark.parametrize("how", ["-TERM", "-KILL"], ids=["closed", "crashed"])
def test_the_game_ends_cleanly_when_the_window_is_gone(how, playing):
    # Closing the window ends the person's copy of Doom. It is the host, the one with "-host" in its command.
    subprocess.run(["pkill", how, "-s", str(playing.pid), "-f", "vizdoom/vizdoom .*-host"], check=True)
    said, _ = playing.communicate(timeout=20)
    assert playing.returncode == 0 and "Thanks for playing" in said


def test_stopping_the_program_also_closes_the_game(playing):
    playing.terminate()
    playing.wait(timeout=20)
