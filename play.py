"""Play against the agents yourself.

    python play.py doom-2v2-ping    you and a trained teammate against two trained rivals
    python play.py boxing-1v1       you against a trained boxer, and the same with surround-1v1 and pong-1v1
"""
import argparse
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # no advertisement in the terminal
import numpy as np
import pygame
import vizdoom as vzd
from gymnasium.spaces import MultiDiscrete
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack, VecMonitor

from games import INCLUDED
from games.arena import WHITE, YELLOW
from games.doom import BUTTONS, CHOICES, TICS
from games.duel import DUELS, Duel, person_button
from games.team_doom import BLUE, HEARS, RED, TeamDoom, turn_to, turn_to_angle

DOOM_HELP = """
2v2 Doom
  Walk and turn    arrow keys, not the mouse. W A S D walk and step sideways
  Shoot            Ctrl or space
  Talk             in doom-2v2-talk, hold 1 to 7 to say that word
  Ping             in doom-2v2-ping, hold 1 to show your teammate the rival you see
  Stop             Escape, or close the window

You are on the red team. Every 100 damage and every kill is a point, and after a minute the team with more points wins.
Then the next match starts by itself. The strip at the top shows which way your teammate is, and the rival they ping. A
word they say stands where they are looking. The middle is straight ahead, and both ends are behind you. The agents made
up the words 1 to 7. What they mean in the team that comes with the project is in agents/README.md.
"""
DUEL_HELP = """
One against one
  Move             arrow keys, or W A S D
  Punch            Ctrl or space
  Stop             Escape, or close the window

  boxing-1v1       You are the black boxer. Tap the key once for every punch. A match ends after two minutes, or as soon
                   as somebody has 100 points.
  surround-1v1     You have the snake with the orange head, on the left. The snakes never stop, and both leave a trail.
                   Whoever runs into a wall or a trail gives the other one a point, and the first with 10 points wins.
                   The longer a round takes, the faster both get.
  pong-1v1         You have the paddle on the left, and the first with 21 points wins. With each of the first three hits
                   the ball gets faster.

When a match is over, the next one starts by itself.
"""
DOOM_GAMES = {"doom-2v2": "nothing", "doom-2v2-talk": "words", "doom-2v2-ping": "pings"}  # and what you hear in each
KEYS = {
    pygame.K_UP: "MOVE_FORWARD", pygame.K_w: "MOVE_FORWARD",
    pygame.K_DOWN: "MOVE_BACKWARD", pygame.K_s: "MOVE_BACKWARD",
    pygame.K_a: "MOVE_LEFT", pygame.K_d: "MOVE_RIGHT",
    pygame.K_LEFT: "TURN_LEFT", pygame.K_RIGHT: "TURN_RIGHT",
    pygame.K_SPACE: "ATTACK", pygame.K_LCTRL: "ATTACK", pygame.K_RCTRL: "ATTACK",
}
WORD_KEYS = {"nothing": [], "pings": [pygame.K_1], "words": range(pygame.K_1, pygame.K_8)}
LEVELS = 5
WIDTH, HEIGHT = 800, 600
BLACK, GREY = (0, 0, 0), (110, 110, 110)


class Window:
    """What a person sees and presses."""

    def __init__(self, width=WIDTH, height=HEIGHT):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("Fighters That Talk")
        self.picture = pygame.display.set_mode((width, height), pygame.SCALED | pygame.RESIZABLE)
        if pygame.display.get_driver() in ("dummy", "offscreen"):  # what pygame falls back to
            raise RuntimeError("There is no screen to open the window on.")
        self.small, self.large = pygame.font.Font(None, 26), pygame.font.Font(None, 64)
        self.down = []  # the keys that the person holds
        self.next_picture = 0  # when it is due
        self.result, self.result_until = "", 0
        self.write("One moment", self.large, WHITE, center=(width / 2, height / 2))
        self.show()

    def keys(self):
        """The buttons that the person holds down, in the order in which they pressed them, and all their keys."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                raise KeyboardInterrupt
        held = pygame.key.get_pressed()
        self.down = [key for key in self.down if held[key]]
        self.down += [key for key in KEYS if held[key] and key not in self.down]
        return [KEYS[key] for key in self.down], held

    def wait(self, per_second):
        """Until the next picture is due. If the game was slow, it can catch up with 4 pictures, but not with more."""
        time.sleep(max(0, self.next_picture - time.time()))
        self.next_picture = max(time.time() - 4 / per_second, self.next_picture) + 1 / per_second

    def draw(self, screen):
        """The screen of the game, stretched over the whole window."""
        height, width, _ = screen.shape
        picture = pygame.image.frombuffer(screen.tobytes(), (width, height), "RGB")
        self.picture.blit(pygame.transform.scale(picture, self.picture.get_size()), (0, 0))

    def write(self, text, font, colour, ground=None, **place):
        words = font.render(text, True, colour, ground)
        self.picture.blit(words, words.get_rect(**place).clamp(self.picture.get_rect()))

    def show(self):
        if time.time() < self.result_until:
            self.write(f" {self.result} ", self.large, WHITE, BLACK, center=(WIDTH / 2, HEIGHT / 3))
        pygame.display.flip()

    def tell(self, lead, level):
        """Say who won and what is next, in the terminal and for two seconds in the window."""
        result = "You won" if lead > 0 else "You lost" if lead < 0 else "It is a draw"
        self.result = f"{result}. Next: level {level.number}"
        self.result_until = time.time() + 2
        print(self.result)


class WithPerson(TeamDoom):
    """One match of 2v2 Doom in real time. A person plays player 0, and gets a larger picture than the agents."""

    def __init__(self, window, **options):
        super().__init__(matches=1, **options)
        self.window = window
        self.news, self.fresh = None, 0  # the last ping or word of the teammate, and for how many more tics to show it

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

    def _play(self):
        """Play 4 of Doom's 35 tics per second."""
        for _ in range(TICS):
            down, held = self.window.keys()
            self.players[0].set_action([button in down for button in BUTTONS])
            self.words[0] = max([key - pygame.K_0 for key in WORD_KEYS[self.hears] if held[key]], default=0)
            self.window.wait(35)
            self._everyone(lambda p: self.players[p].advance_action(1, True))
            self._read()
            self._draw()

    def _point(self, text, degrees, y, colour):
        """Write in the strip at the top. The middle is straight ahead, and both ends are behind you."""
        place = WIDTH / 2 * (1 - degrees / 180), y
        self.window.write(f" {text} ", self.window.small, BLACK, colour, midtop=place)

    def _draw(self):
        window = self.window
        window.draw(self.states[0].screen_buffer)
        pygame.draw.rect(window.picture, BLACK, (0, 0, WIDTH, 42))
        pygame.draw.line(window.picture, GREY, (WIDTH / 2, 0), (WIDTH / 2, 42))
        me, teammate, rival = self.facts[0], self.facts[2], self._pinged(2)
        if teammate[2] > 0:
            self._point("teammate", turn_to(me, teammate[3:5]), 2, WHITE)
        if rival is not None or (self.hears == "words" and self.words[2]):
            self.news, self.fresh = self.words[2] if rival is None else self.facts[rival, 3:5], 35  # one second
        if self.fresh:
            if self.hears == "words":
                looking = turn_to_angle(me, teammate[5])  # a word is about what they see there
                self._point(f"says {self.news}", looking, 22, YELLOW)
            else:
                self._point("rival", turn_to(me, self.news), 22, YELLOW)
            self.fresh -= 1

        red, blue = self.points_so_far(0)
        seconds = (self.length - self.steps) * TICS // 35
        window.write(f" {red:.2f} ", window.large, WHITE, RED, topleft=(0, 42))
        window.write(f" {blue:.2f} ", window.large, WHITE, BLUE, topright=(WIDTH, 42))
        window.write(f"{seconds // 60}:{seconds % 60:02}", window.large, WHITE, midtop=(WIDTH / 2, 46))
        window.show()


class Level:
    """How good the rivals are."""

    def __init__(self, number):
        self.number, self.steps = number, 0
        self.dice = np.random.default_rng()

    def slow(self, choices):
        """What the rivals press. On the last level they choose with every step, on the one before with every second,
        and so on. On level 1, they hold their buttons for five steps."""
        if self.steps % (LEVELS + 1 - self.number) == 0:
            self.choices = choices
        self.steps += 1
        return self.choices

    def careless(self, draws, buttons):
        """What the rival presses in Surround, where a slow snake would crash right away. The agent has drawn its choice
        several times, and the most common one counts. But on level 4, one of ten choices is just a random button, and
        on level 1, four of ten."""
        if self.dice.random() < (LEVELS - self.number) / 10:
            return self.dice.integers(buttons)
        return np.bincount(draws.flat).argmax()

    def next(self, lead):
        """When the person wins, the rivals get better, and when they lose, worse."""
        self.number = min(max(self.number + (lead > 0) - (lead < 0), 1), LEVELS)
        self.steps = 0  # the next match starts with a new choice


def play_doom(game, agent, window, level):
    games = VecFrameStack(VecMonitor(WithPerson(window, hears=DOOM_GAMES[game])), 4)
    try:
        pictures = games.reset()
        while True:
            choices = agent.predict(pictures)[0]
            choices[[1, 3]] = level.slow(choices[[1, 3]])
            pictures, _, over, infos = games.step(choices)
            if over[0]:
                lead = round(infos[0]["episode"]["r"], 2)  # without rounding, a draw can be 0.000000004
                level.next(lead)
                window.tell(lead, level)
    finally:
        games.close()


def play_duel(game, agent, window, level):
    match = Duel(game)
    while True:
        match.reset()
        pictures = np.zeros((84, 84, 4), np.uint8)
        while not match.over:
            pictures = np.concatenate([pictures[:, :, 1:], match.picture(0)], axis=2)  # the agent is the first player
            if match.rules.places:
                draws, _ = agent.predict(np.repeat(pictures[None], 5, axis=0))
                choice = level.careless(draws, len(match.rules.buttons))
            else:
                choice = level.slow(agent.predict(pictures[None])[0]).item()
            for _ in match.step():
                match.frame(match.rules.buttons[choice], person_button(game, window.keys()[0]))
                window.wait(60)
                window.draw(match.screen)
                window.show()
        level.next(-match.lead)
        window.tell(-match.lead, level)
        while time.time() < window.result_until:
            window.keys()
            window.wait(60)
            window.draw(match.screen)
            window.show()


def find_agent(runs, game):
    """Your own agent, or else the one that comes with the project, or None. And what to say about it."""
    own, included = runs / game / "agent.zip", INCLUDED / game / "agent.zip"
    if own.exists():
        return own, f"the agent in {runs / game}"
    if included.exists():
        return included, f"the agent that comes with the project. To train your own, run: python train.py {game}"
    return None, f"nobody, just random buttons. To train an agent, run: python train.py {game}"


def buttons(game):
    """What an agent for this game chooses from."""
    return MultiDiscrete([len(DUELS[game].buttons)] if game in DUELS else CHOICES + HEARS[DOOM_GAMES[game]])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__ + DOOM_HELP + DUEL_HELP, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("game", choices=[*DOOM_GAMES, *DUELS])
    parser.add_argument("--level", type=int, default=1, choices=range(1, LEVELS + 1), help="how good the rivals are at "
                        "first. When you win, they get one level better, and when you lose, one worse")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()
    file, whose = find_agent(args.runs, args.game)
    agent = PPO.load(file)
    if agent.action_space != buttons(args.game):
        parser.error(f"{file} was trained with other buttons. To start over, rename the folder {file.parent}.")

    print(DUEL_HELP if args.game in DUELS else DOOM_HELP)
    print(f"This is {whose}")
    print(f"The rivals start on level {args.level} of {LEVELS}. They get better when you win, and worse when you lose.")
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes the game
    (play_duel if args.game in DUELS else play_doom)(args.game, agent, Window(), Level(args.level))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Escape, Ctrl+C, or the window was closed
        print("Thanks for playing!")
    except RuntimeError as problem:  # there is no screen, or Doom froze
        sys.exit(str(problem))
