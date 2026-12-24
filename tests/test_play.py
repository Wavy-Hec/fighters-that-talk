"""play.py: a person plays 2v2 Doom with trained agents."""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def test_playing_without_a_trained_team_says_what_to_do(tmp_path):
    result = subprocess.run(
        [sys.executable, "play.py", "doom-2v2", "--runs", tmp_path], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode != 0 and "python train.py doom-2v2" in result.stderr


@pytest.mark.skipif(not shutil.which("Xvfb"), reason="needs Xvfb, a screen that only exists in memory")
@pytest.mark.parametrize("how", ["-TERM", "-KILL"], ids=["closed", "crashed"])
def test_the_game_ends_cleanly_when_the_window_is_gone(how, tmp_path, monkeypatch):
    train = [sys.executable, "train.py", "doom-2v2-talk", "--steps", "256", "--copies", "1", "--runs", tmp_path]
    subprocess.run(train, cwd=ROOT, capture_output=True, check=True)
    screen = subprocess.Popen(["Xvfb", ":79", "-screen", "0", "800x600x24", "-nolisten", "tcp"], stderr=subprocess.DEVNULL)
    monkeypatch.setenv("DISPLAY", ":79")
    playing = subprocess.Popen(
        [sys.executable, "-u", "play.py", "doom-2v2-talk", "--runs", tmp_path],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    try:
        time.sleep(8)
        assert playing.poll() is None, playing.stderr.read()[-1500:]
        # Closing the window ends the person's copy of Doom. It is the host, the one with "-host" in its command.
        subprocess.run(["pkill", how, "-s", str(playing.pid), "-f", "vizdoom/vizdoom .*-host"], check=True)
        said, _ = playing.communicate(timeout=20)
        assert playing.returncode == 0 and "Thanks for playing" in said
        time.sleep(1)
        assert subprocess.run(["pgrep", "-s", str(playing.pid)], capture_output=True).stdout == b""
    finally:
        subprocess.run(["pkill", "-KILL", "-s", str(playing.pid)])
        screen.terminate()
        screen.wait()
