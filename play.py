"""Play 2v2 Doom yourself: you and a trained teammate (red) against two trained rivals (blue).

    python play.py doom-2v2-ping
"""
import argparse
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # no advertisement in the terminal
import pygame
import vizdoom as vzd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack, VecMonitor

from games.arena import WHITE, YELLOW
from games.doom import TICS
from games.team_doom import BLUE, BUTTONS, RED, TeamDoom, turn_to

HOW_TO_PLAY = """
  Walk and turn    arrow keys, or W A S D to walk and step sideways
  Shoot            Ctrl or space
  Talk             in doom-2v2-talk, hold 1 to 7 to say that word
  Ping             in doom-2v2-ping, hold 1 to show your teammate the rival you see
  Stop             Escape, or close the window

You are on the red team. Every 100 damage and every kill is a point, and after a minute the team with more points wins.
Then the next match starts by itself. The strip at the top shows which way your teammate is, and the rival they ping
or the word they say. The middle is straight ahead, and both ends are behind you. The agents made up the words 1 to 7.
What they mean in the team that comes with the project is in agents/README.md.
"""
GAMES = {"doom-2v2": "nothing", "doom-2v2-talk": "words", "doom-2v2-ping": "pings"}  # and what you hear in it
KEYS = {
    pygame.K_UP: "MOVE_FORWARD", pygame.K_w: "MOVE_FORWARD",
    pygame.K_DOWN: "MOVE_BACKWARD", pygame.K_s: "MOVE_BACKWARD",
    pygame.K_a: "MOVE_LEFT", pygame.K_d: "MOVE_RIGHT",
    pygame.K_LEFT: "TURN_LEFT", pygame.K_RIGHT: "TURN_RIGHT",
    pygame.K_SPACE: "ATTACK", pygame.K_LCTRL: "ATTACK", pygame.K_RCTRL: "ATTACK",
}
WORD_KEYS = {"nothing": [], "pings": [pygame.K_1], "words": range(pygame.K_1, pygame.K_8)}
SIZE = WIDTH, HEIGHT = 800, 600
BLACK, GREY = (0, 0, 0), (110, 110, 110)
STAY = 35  # tics that a ping or a word stays in the window after the last one, so one second


class WithPerson(TeamDoom):
    """One match in real time. A person plays player 0, in a window with a larger picture than the agents get."""

    def __init__(self, **options):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("Fighters That Talk")
        self.window = pygame.display.set_mode(SIZE, pygame.SCALED | pygame.RESIZABLE)
        if pygame.display.get_driver() in ("dummy", "offscreen"):  # what pygame falls back to
            raise RuntimeError("There is no screen to open the window on.")
        self.small, self.large = pygame.font.Font(None, 26), pygame.font.Font(None, 64)
        self._write("Doom is starting", self.large, WHITE, center=(WIDTH / 2, HEIGHT / 2))
        pygame.display.flip()
        super().__init__(matches=1, **options)
        self.next_tic = 0  # when to go on
        self.news, self.fresh = None, 0  # the last ping or word of the teammate, and for how many more tics to show it
        self.result, self.shown = "", 0  # how the last match ended, and for how many more tics to show it

    def _settings(self, p):
        doom = super()._settings(p)
        if p == 0:
            doom.set_screen_resolution(vzd.ScreenResolution.RES_800X600)
            doom.set_render_hud(True)  # the bar with your health
            doom.set_sound_enabled(True)  # if this computer cannot play sound, Doom just stays silent
        return doom

    def _press(self, p, choices):
        if p > 0:  # the person presses their own buttons
            super()._press(p, choices)

    def reset(self):
        self.fresh = 0  # everybody is somewhere else now
        return super().reset()

    def _read_keys(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise KeyboardInterrupt
        held = pygame.key.get_pressed()
        if held[pygame.K_ESCAPE]:
            raise KeyboardInterrupt
        down = {button for key, button in KEYS.items() if held[key]}
        self.players[0].set_action([button in down for button in BUTTONS])
        self.words[0] = max([key - pygame.K_0 for key in WORD_KEYS[self.hears] if held[key]], default=0)

    def _play(self):
        """Play 4 of Doom's 35 tics per second."""
        for _ in range(TICS):
            self._read_keys()
            time.sleep(max(0, self.next_tic - time.time()))
            self.next_tic = max(time.time(), self.next_tic) + 1 / 35
            self._everyone(lambda p: self.players[p].advance_action(1, True))
            self._read()
            self._draw()

    def _write(self, text, font, colour, ground=None, **place):
        words = font.render(text, True, colour, ground)
        self.window.blit(words, words.get_rect(**place).clamp(self.window.get_rect()))

    def _point(self, text, degrees, y, colour):
        """Write in the strip at the top. The middle is straight ahead, and both ends are behind you."""
        self._write(f" {text} ", self.small, BLACK, colour, midtop=(WIDTH / 2 * (1 - degrees / 180), y))

    def _draw(self):
        screen = self.states[0].screen_buffer
        self.window.blit(pygame.image.frombuffer(screen.tobytes(), SIZE, "RGB"), (0, 0))
        pygame.draw.rect(self.window, BLACK, (0, 0, WIDTH, 42))
        pygame.draw.line(self.window, GREY, (WIDTH / 2, 0), (WIDTH / 2, 42))
        me, teammate, rival = self.facts[0], self.facts[2], self._pinged(2)
        if teammate[2] > 0:
            self._point("teammate", turn_to(me, teammate[3:5]), 2, WHITE)
        if rival is not None or (self.hears == "words" and self.words[2]):
            self.news, self.fresh = self.words[2] if rival is None else self.facts[rival, 3:5], STAY
        if self.fresh:
            if self.hears == "words":
                self._point(f"says {self.news}", turn_to(me, teammate[3:5]), 22, YELLOW)
            else:
                self._point("rival", turn_to(me, self.news), 22, YELLOW)
            self.fresh -= 1

        red, blue = self.points_so_far(0)
        seconds = (self.length - self.steps) * TICS // 35
        self._write(f" {red:.2f} ", self.large, WHITE, RED, topleft=(0, 42))
        self._write(f" {blue:.2f} ", self.large, WHITE, BLUE, topright=(WIDTH, 42))
        self._write(f"{seconds // 60}:{seconds % 60:02}", self.large, WHITE, midtop=(WIDTH / 2, 46))
        if self.shown:
            self._write(self.result, self.large, WHITE, center=(WIDTH / 2, HEIGHT / 3))
            self.shown -= 1
        pygame.display.flip()

    def tell(self, result):
        """Show how the last match ended, for two seconds."""
        self.result, self.shown = result, 70

    def close(self):
        super().close()
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__ + HOW_TO_PLAY, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("game", choices=GAMES)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()
    file, team = args.runs / args.game / "agent.zip", f"the team in {args.runs / args.game}"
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
                print(f"{result}: {score:+.2f} points")
                match.tell(f"{result}: {score:+.2f}")
    except (RuntimeError, KeyboardInterrupt) as end:  # Escape, Ctrl+C, the window was closed, or Doom froze
        print("Doom froze. Please start again." if isinstance(end, RuntimeError) else "Thanks for playing!")
    finally:
        games.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Ctrl+C while the game was still starting
        print("Stopped.")
    except RuntimeError as problem:
        sys.exit(str(problem))
