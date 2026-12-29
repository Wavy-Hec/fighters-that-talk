"""Play against the agents yourself.

    python play.py doom-2v2-ping            you and a trained teammate against two trained rivals
    python play.py doom-crew-talk           you see, walk and talk, and your teammate turns and shoots
    python play.py doom-crew-talk --gunner  the other way round
    python play.py boxing-1v1               you against a trained boxer, and the same with surround-1v1 and pong-1v1
"""
import argparse
import os
import signal
import sys
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # only works before pygame is imported
import numpy as np
import pygame
import vizdoom as vzd
from gymnasium.spaces import MultiDiscrete
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecFrameStack, VecMonitor

from games import find_agent
from games.arena import WHITE, YELLOW
from games.common import SIGHTS, WORDS
from games.crew import CrewDoom
from games.doom import BUTTONS, CHOICES, TICS, pressed
from games.doom_match import BLUE, RED, turn_to
from games.duel import DUELS, Duel, person_button
from games.team_doom import TeamDoom

DOOM_HELP = """
2v2 Doom
  Walk and turn    arrow keys, not the mouse. W A S D walk and step sideways
  Shoot            Ctrl or space
  Ping             in doom-2v2-ping, press 1 to show your teammate the rival you see
  Stop             Escape, or close the window

  The strip at the top shows which way your teammate is, and the rival they ping. The middle is straight ahead, and both
  ends are behind you.

Two in one fighter: doom-crew-talk
  Walk             arrow keys, or W A S D
  Talk             hold 1 to 7 to say that word
  Stop             Escape, or close the window

  You are the lookout. Your teammate turns and shoots, but sees nothing except the word you say. The strip at the top
  shows which words the agents made up for a rival, and what they mean. The one you say is yellow. To look around, say
  the word for left or right, even if nobody is there.

The other way round: doom-crew-talk --gunner
  Turn             left and right arrow keys, or A and D
  Shoot            Ctrl or space
  Stop             Escape, or close the window

  You are the gunner, and an agent is your lookout. You see nothing except the word it says. No word means that it sees
  nobody. The dot on the circle shows which way you face, seen from above.

You are on the red team. Every 100 damage and every kill is a point, and after a minute the team with more points wins.
Then the next match starts by itself.
"""
DUEL_HELP = """
One against one
  Move             arrow keys, or W A S D
  Punch            Ctrl or space
  Stop             Escape, or close the window

  boxing-1v1       You are the black boxer. Tap the key once for every punch. A match ends after two minutes, or as soon
                   as somebody has 100 points.
  surround-1v1     You are the snake with the orange head, on the left. Whoever runs into a wall or a trail gives the
                   other one a point, and the first with 10 points wins.
  pong-1v1         You are the paddle on the left, and the first with 21 points wins.

When a match is over, the next one starts by itself.
"""
KEYS = {
    pygame.K_UP: "MOVE_FORWARD", pygame.K_w: "MOVE_FORWARD",
    pygame.K_DOWN: "MOVE_BACKWARD", pygame.K_s: "MOVE_BACKWARD",
    pygame.K_a: "MOVE_LEFT", pygame.K_d: "MOVE_RIGHT",
    pygame.K_LEFT: "TURN_LEFT", pygame.K_RIGHT: "TURN_RIGHT",
    pygame.K_SPACE: "ATTACK", pygame.K_LCTRL: "ATTACK", pygame.K_RCTRL: "ATTACK",
}
NUMBERS = {pygame.K_0 + word: word for word in range(1, WORDS)}  # the keys for the words
LEVELS = 5
WIDTH, HEIGHT = 800, 600
BLACK, GREY = (0, 0, 0), (110, 110, 110)


class Window:
    """The window of play.py and watch.py, and the keys pressed in it."""

    def __init__(self, width=WIDTH, height=HEIGHT):
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption("Fighters That Talk")
        self.picture = pygame.display.set_mode((width, height), pygame.SCALED | pygame.RESIZABLE)
        if pygame.display.get_driver() in ("dummy", "offscreen"):  # what pygame falls back to
            raise RuntimeError("There is no screen to open the window on.")
        self.small, self.large, self.huge = (pygame.font.Font(None, size) for size in (26, 64, 300))
        self.down = []  # the keys that the person holds
        self.next_picture = 0  # when it is due
        self.result, self.result_until = "", 0
        self.write("One moment", self.large, WHITE, center=(width / 2, height / 2))
        self.show()

    def keys(self):
        """The buttons and numbers that are down, in the order they were pressed. Taps since the last call count too."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT or event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                raise KeyboardInterrupt
        held, tapped = pygame.key.get_pressed(), pygame.key.get_just_pressed()
        keys = [key for key in (*KEYS, *NUMBERS) if held[key] or tapped[key]]
        self.down = [key for key in self.down if key in keys]
        self.down += [key for key in keys if key not in self.down]
        buttons = [KEYS[key] for key in self.down if key in KEYS]
        numbers = [NUMBERS[key] for key in self.down if key in NUMBERS]
        return buttons, numbers

    def wait(self, per_second):
        """Wait until the next picture is due. A slow game can catch up with 4 pictures, but not with more."""
        time.sleep(max(0, self.next_picture - time.time()))
        self.next_picture = max(time.time() - 4 / per_second, self.next_picture) + 1 / per_second

    def draw(self, screen):
        height, width, _ = screen.shape
        picture = pygame.image.frombuffer(screen.tobytes(), (width, height), "RGB")
        self.picture.blit(pygame.transform.scale(picture, self.picture.get_size()), (0, 0))

    def write(self, text, font, colour, ground=None, **place):
        words = font.render(text, True, colour, ground)
        self.picture.blit(words, words.get_rect(**place).clamp(self.picture.get_rect()))

    def show(self):
        if time.time() < self.result_until:
            self.write(f" {self.result} ", self.large, WHITE, BLACK, midtop=(WIDTH / 2, 86))  # below the clock
        pygame.display.flip()

    def tell(self, lead, level):
        result = "You won" if lead > 0 else "You lost" if lead < 0 else "It is a draw"
        self.result = f"{result}. Next: level {level.number}"
        self.result_until = time.time() + 2
        print(self.result)


class WithPerson:
    """A mixin that turns a Doom game into one match in real time, with a person in fighter 0.

    The classes below say which numbers are words (my_words), what the fighter presses (_my_buttons) and what is in the
    strip at the top (_draw_strip).
    """

    sees = True

    def __init__(self, window, **options):
        super().__init__(matches=1, **options)
        self.window = window

    def _settings(self, f):
        doom = super()._settings(f)
        if f == 0:
            doom.set_sound_enabled(True)  # if the computer cannot play sound, Doom stays silent
            if self.sees:
                doom.set_screen_resolution(vzd.ScreenResolution.RES_800X600)
                doom.set_render_hud(True)
        return doom

    def _press(self, f, choices):
        if f > 0:  # the person presses their own buttons
            super()._press(f, choices)

    def _play(self):
        """One step is 4 tics, and Doom has 35 per second."""
        if self.my_words:
            self.words[0] = 0
        for _ in range(TICS):
            down, numbers = self.window.keys()
            self.programs[0].set_action(self._my_buttons(down))
            for number in numbers:
                if number in self.my_words:
                    self.words[0] = number  # the last one counts, and a short tap counts for the whole step
            self.window.wait(35)
            self._everyone(lambda f: self.programs[f].advance_action(1, True))
            self._read()
            self._draw()

    def _draw_view(self):
        self.window.draw(self.states[0].screen_buffer)

    def _draw(self):
        window = self.window
        self._draw_view()
        pygame.draw.rect(window.picture, BLACK, (0, 0, WIDTH, 42))
        self._draw_strip()
        red, blue = self.points_so_far(0)
        seconds = (self.length - self.steps) * TICS // 35
        window.write(f" {red:.2f} ", window.large, WHITE, RED, topleft=(0, 42))
        window.write(f" {blue:.2f} ", window.large, WHITE, BLUE, topright=(WIDTH, 42))
        window.write(f"{seconds // 60}:{seconds % 60:02}", window.large, WHITE, midtop=(WIDTH / 2, 46))
        window.show()


class TeamDoomWithPerson(WithPerson, TeamDoom):
    """The person has a fighter of their own."""

    my_words = [1]  # a ping

    def _my_buttons(self, down):
        return [button in down for button in BUTTONS]

    def _mark(self, text, place, y, colour):
        """The middle of the strip is straight ahead, and both ends are behind the person."""
        x = WIDTH / 2 * (1 - turn_to(self.facts[0], place) / 180)
        self.window.write(f" {text} ", self.window.small, BLACK, colour, midtop=(x, y))

    def _draw_strip(self):
        pygame.draw.line(self.window.picture, GREY, (WIDTH / 2, 0), (WIDTH / 2, 42))
        teammate = self.facts[2]
        if teammate[2] > 0:
            self._mark("teammate", teammate[3:5], 2, WHITE)
        if self.pings[0]:
            self._mark("rival", self.pings[0][1], 22, YELLOW)


class CrewDoomWithPerson(WithPerson, CrewDoom):
    """The person is the lookout, and their gunner is an agent."""

    my_words = range(1, WORDS)

    def _my_buttons(self, down):
        """The arrow keys to the left and right step sideways, because only the gunner can turn."""
        walks = {button.replace("TURN", "MOVE") for button in down if button != "ATTACK"}
        gunner = pressed([0, 0, *self.actions[self.gunners[0], 2:4]])
        return [button in walks or by_gunner for button, by_gunner in zip(BUTTONS, gunner)]

    def _draw_strip(self):
        # best_words[0] is staying quiet, for seeing nobody.
        for word, meaning, x in zip(self.best_words[1:], SIGHTS[1:], (1 / 6, 1 / 2, 5 / 6)):
            colour = YELLOW if word == self.words[0] else WHITE
            self.window.write(f" {word} {meaning} ", self.window.small, BLACK, ground=colour, midtop=(x * WIDTH, 11))


class CrewDoomAsGunner(CrewDoomWithPerson):
    """The person is the gunner, and their lookout is an agent."""

    my_words = ()
    sees = False  # Doom's picture is for the agent, which only knows small ones without the status bar

    def _my_buttons(self, down):
        turns = {button.replace("MOVE", "TURN") for button in down}  # A and D turn too
        lookout = pressed([*self.actions[self.lookouts[0], :2], 0, 0])
        return [button in turns or by_lookout for button, by_lookout in zip(BUTTONS, lookout)]

    def _draw_view(self):
        """The word, in a circle with a dot that shows which way the person faces, seen from above."""
        picture, centre = self.window.picture, pygame.Vector2(WIDTH / 2, 350)
        picture.fill(BLACK)
        if self.facts[0, 2] > 0:  # not while they are dead
            pygame.draw.circle(picture, GREY, centre, 200, width=2)
            pygame.draw.circle(picture, WHITE, centre + pygame.Vector2(200, 0).rotate(-self.facts[0, 5]), 14)
        if word := self.words[0]:
            self.window.write(str(word), self.window.huge, WHITE, center=centre + (0, 18))


DOOM_GAMES = {
    "doom-2v2": TeamDoomWithPerson,
    "doom-2v2-ping": partial(TeamDoomWithPerson, ping=True),
    "doom-crew-talk": partial(CrewDoomWithPerson, talk=True),
}


class Level:
    """How good the rivals are."""

    def __init__(self, number):
        self.number, self.steps = number, 0

    def slow(self, choices):
        """What the rivals press. On level 5 they choose with every step, and on level 1 only with every fifth."""
        if self.steps % (LEVELS + 1 - self.number) == 0:
            self.choices = choices
        self.steps += 1
        return self.choices

    def careless(self, draws, buttons):
        """For Surround, where a slow snake would crash right away. One bad move loses the round, so the rival presses
        what the agent drew most often. But on level 4, one of ten choices is random, and on level 1, four of ten."""
        if np.random.random() < (LEVELS - self.number) / 10:
            return np.random.randint(buttons)
        return np.bincount(draws.flat).argmax()

    def next(self, lead):
        if lead > 0:
            self.number = min(self.number + 1, LEVELS)
        elif lead < 0:
            self.number = max(self.number - 1, 1)
        self.steps = 0  # the next match starts with a new choice


def play_doom(match, agent, window, level):
    games = VecFrameStack(VecMonitor(match), 4)
    games.set_attr("best_words", getattr(agent, "best_words", ()))  # the window shows what they mean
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
            if match.rules.grid:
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


def buttons(game):
    """What an agent for this game chooses from."""
    if game in DUELS:
        return MultiDiscrete([len(DUELS[game].buttons)])
    says = {"doom-2v2-ping": [2], "doom-crew-talk": [WORDS]}.get(game, [])
    return MultiDiscrete(CHOICES + says)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__ + DOOM_HELP + DUEL_HELP, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("game", choices=[*DOOM_GAMES, *DUELS])
    parser.add_argument("--gunner", action="store_true", help="in doom-crew-talk, shoot instead of seeing")
    parser.add_argument("--level", type=int, default=1, choices=range(1, LEVELS + 1),
                        help="how good the rivals are at first")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where agents are saved")
    args = parser.parse_args()
    if args.gunner and args.game != "doom-crew-talk":
        parser.error("Only doom-crew-talk has a gunner.")
    file, whose = find_agent(args.runs, args.game)
    agent = PPO.load(file)
    if agent.action_space != buttons(args.game):
        parser.error(f"{file} was trained with other buttons. If it is your own, rename its folder. "
                     f"Then train a new one: python train.py {args.game}")

    print(DUEL_HELP if args.game in DUELS else DOOM_HELP)
    print(f"This is {whose}")
    print(f"The rivals start on level {args.level} of {LEVELS}. They get better when you win, and worse when you lose.")
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # "kill" works like Ctrl+C, so it also closes the game
    window, level = Window(), Level(args.level)
    if args.game in DUELS:
        play_duel(args.game, agent, window, level)
    else:
        match = CrewDoomAsGunner(window, talk=True) if args.gunner else DOOM_GAMES[args.game](window)
        play_doom(match, agent, window, level)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:  # Escape, Ctrl+C, or the window was closed
        print("stopped")
    except RuntimeError as problem:  # there is no screen, or Doom froze
        sys.exit(str(problem))
