"""Play 2v2 Doom yourself: you and a trained teammate (red) against two trained rivals (blue).

    python play.py doom-2v2-ping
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
from games.team_doom import BUTTONS, TeamDoom, direction

HOW_TO_PLAY = """
  Walk and turn    arrow keys, or W A S D to walk and step sideways
  Shoot            Ctrl or space
  Talk             in doom-2v2-talk, hold 1 to 7 to say that word
  Ping             in doom-2v2-ping, hold 1 to show your teammate the rival you see
  Stop             close the window, or press Ctrl+C here

You are on the red team. A match lasts one minute, and the next one starts by itself.
Once a second, the top left corner tells you where your teammate is and what they said or pinged.
The agents made up the words 1 to 7. What they mean in the team that comes with the project is in agents/README.md.
"""
GAMES = {"doom-2v2": "nothing", "doom-2v2-talk": "words", "doom-2v2-ping": "pings"}  # and what you hear in it
# What to call the directions 1 to 7. 4 is straight ahead, and 0 is no direction.
WAYS = ("", "behind you", "on your left", "on your left", "ahead", "on your right", "on your right", "behind you")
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
            if self.hears != "nothing" and len(held):
                self.words[0] = 1 if self.hears == "pings" else held[0] + 1
        self._tell()

    def _tell(self):
        """Once a second, tell the person where their teammate is, and their last ping or the word they said most."""
        self.heard.append(self._heard(0))
        if len(self.heard) == 9:
            me, teammate, heard = self.facts[0], self.facts[2], [word for word in self.heard if word]
            if teammate[2] <= 0:
                news = "dead"
            else:
                news = WAYS[direction(me, teammate[3:5])]
                if heard and self.hears == "pings":
                    news += f", sees a rival {WAYS[heard[-1]]}"
                elif heard:
                    news += f", says {max(set(heard), key=heard.count)}"
            self.players[0].send_game_command(f'echo "Teammate {news}"')  # short: Doom shows the last three
            self.heard = []


def main():
    parser = argparse.ArgumentParser(
        description=__doc__ + HOW_TO_PLAY, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("game", choices=GAMES)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()
    file, team = args.runs / args.game / "agent.zip", "your own team."
    if not file.exists():
        file = Path(__file__).parent / "agents" / args.game / "agent.zip"
        team = f"the team that comes with the project. To train your own, run: python train.py {args.game}"

    print(HOW_TO_PLAY)
    print(f"You play with {team}")
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes the game
    agent = PPO.load(file)
    match = WithPerson(hears=GAMES[args.game])
    games = VecFrameStack(VecMonitor(match), 4)
    try:
        pictures = games.reset()
        while True:
            pictures, _, over, infos = games.step(agent.predict(pictures)[0])
            if over[0]:
                score = round(infos[0]["episode"]["r"], 2) + 0.0  # or a draw could show up as -0.0
                result = "You won" if score > 0 else "You lost" if score < 0 else "It is a draw"
                print(f"{result}: {score:+.1f} points")
                match.players[0].send_game_command(f'echo "{result}: {score:+.1f} points"')
    except (RuntimeError, KeyboardInterrupt) as end:  # the window was closed, Ctrl+C, or Doom froze
        froze = isinstance(end.__cause__, TimeoutError)
        print("Doom froze. Please start again." if froze else "Thanks for playing!")
    finally:
        games.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Ctrl+C while the game was still starting
        print("Stopped.")
