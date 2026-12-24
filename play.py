"""Play 2v2 Doom yourself: you and a trained teammate (red) against two trained rivals (blue).

    python play.py doom-2v2-talk
"""
import argparse
import signal
import time
from pathlib import Path

import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack, VecMonitor

from games.doom import TICS
from games.team_doom import BUTTONS, TeamDoom

HOW_TO_PLAY = """
  Walk and turn    arrow keys, or W A S D to walk and step sideways
  Shoot            Ctrl or space
  Talk             hold 1 to 7 (only in doom-2v2-talk). Your teammate's words show up in the top left corner.
  Stop             close the window, or press Ctrl+C here

You are on the red team. A match lasts one minute, and the next one starts by itself.
Nobody knows what the words mean. The agents made them up, so watch what your teammate does.
"""
# The only keys that work, so you can do exactly what the agents can do.
KEYS = {
    "uparrow": "+forward", "downarrow": "+back", "leftarrow": "+left", "rightarrow": "+right", "ctrl": "+attack",
    "w": "+forward", "s": "+back", "a": "+moveleft", "d": "+moveright", "space": "+attack",
}
# Keys 1 to 7 say a word. A key has to do something in Doom, so these are seven buttons that change nothing here.
WORD_KEYS = {
    "USE": "+use", "ALTATTACK": "+altattack", "RELOAD": "+reload", "ZOOM": "+zoom",
    "JUMP": "+jump", "MOVE_UP": "+moveup", "MOVE_DOWN": "+movedown",
}


class WithPerson(TeamDoom):
    """One match in real time, where a person plays player 0 on this computer's screen and keyboard."""

    def __init__(self, **options):
        super().__init__(matches=1, **options)
        self.next_tic = 0  # when to go on
        self.heard = []  # what the teammate said in the last second

    def _join(self, p):
        if p > 0:
            return super()._join(p)
        doom = self._settings(p)
        doom.set_mode(vzd.Mode.SPECTATOR)  # Doom listens to the keyboard
        doom.set_window_visible(True)
        doom.set_screen_resolution(vzd.ScreenResolution.RES_800X600)
        doom.set_render_hud(True)
        doom.set_render_messages(True)
        doom.set_available_buttons([getattr(vzd.Button, name) for name in (*BUTTONS, *WORD_KEYS)])
        doom.add_game_args("+use_mouse 0")  # or the mouse cannot leave the window
        doom.init()
        doom.send_game_command("unbindall")
        numbered = {str(number): action for number, action in enumerate(WORD_KEYS.values(), 1)}
        for key, action in {**KEYS, **numbered}.items():
            doom.send_game_command(f'bind {key} "{action}"')
        doom.send_game_command("con_scaletext 2")  # messages are tiny otherwise
        return doom

    def _restart(self):
        """Doom often freezes when it restarts with a person playing. So everybody just plays on."""

    def _press(self, p, choices):
        if p > 0:  # pressing something for the person would let go of the keys they hold
            super()._press(p, choices)

    def _play(self):
        """Play 4 of Doom's 35 tics per second, and find out which number key the person holds."""
        self.words[0] = 0
        for _ in range(TICS):
            time.sleep(max(0, self.next_tic - time.time()))
            self.next_tic = max(time.time(), self.next_tic) + 1 / 35
            self._everyone(lambda p: self.players[p].advance_action(1, True))
            held = np.flatnonzero(self.players[0].get_last_action()[len(BUTTONS) :])
            if self.talk and len(held):
                self.words[0] = held[0] + 1
        if self.talk:
            self._show_words()

    def _show_words(self):
        """Once a second, show the person the word their teammate said most. Every single one would be a blur."""
        self.heard.append(self.words[2])
        if len(self.heard) == 9:
            word = max(set(self.heard), key=self.heard.count)
            if word:
                self.players[0].send_game_command(f'echo "Your teammate says {word}"')
            self.heard = []


def main():
    parser = argparse.ArgumentParser(
        description=__doc__ + HOW_TO_PLAY, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("game", choices=["doom-2v2", "doom-2v2-talk"])
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()
    file = args.runs / args.game / "agent.zip"
    if not file.exists():
        parser.error(f"there is no trained agent yet. Train one first: python train.py {args.game}")

    print(HOW_TO_PLAY)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes the game
    agent = PPO.load(file)
    match = WithPerson(talk=args.game.endswith("-talk"))
    games = VecFrameStack(VecMonitor(match), 4)
    try:
        pictures = games.reset()
        while True:
            pictures, _, over, infos = games.step(agent.predict(pictures)[0])
            if over[0]:
                score = round(infos[0]["episode"]["r"], 2)
                result = "You won" if score > 0 else "You lost" if score < 0 else "It is a draw"
                print(f"{result}: {score:+.1f} points")
                match.players[0].send_game_command(f'echo "{result}: {score:+.1f} points"')
    except (RuntimeError, KeyboardInterrupt):  # the window was closed, or Ctrl+C
        print("Thanks for playing!")
    finally:
        games.close()


if __name__ == "__main__":
    main()
