# Fighters That Talk

This program learns to play Doom, Pong, Pokémon Red and other games by trial and error. While it plays, all it gets is a small grey picture of the screen, and all it can do is press buttons.

In some of the games, teammates can also talk. Either they say one of seven words, and settle during training which word stands for what they see. Or they ping a rival, and their teammate sees which way that rival is.

<p align="center">
<img src="gifs/doom-2v2-talk.gif" width="480" alt="A Doom match, seen through the eyes of all four players, with the word that each of them says"><br>
<a href="docs/rules.md#2v2-doom"><b>doom-2v2-talk</b></a><br>
<sub>trained for 1,000,000 steps</sub>
</p>

Each view belongs to one player: the red team is on the left, the blue team on the right. Both are the same trained team. The number is the word this player says to their teammate. Nobody told them what the words mean, but most of the time you can see it: they stay quiet until a rival comes into view. `7` then means that the rival is in front or on the left, and `5` that the rival is on the right.

The white dash at the top shows which way the teammate is. The middle is straight ahead. A step is one choice of what to press, and in Doom there are about 9 a second.

## Does talking help?

In 2v2 Pong, yes. In 2v2 Doom, teammates do use each other's pings, but that has not made their team clearly better. Words don't help there yet.

<p align="center">
<img src="gifs/pong-2v2-talk.gif" width="300" alt="Pong with two paddles on each side, and a number next to each player"><br>
<a href="docs/rules.md#2v2-pong"><b>pong-2v2-talk</b></a><br>
<sub>trained for 1,000,000 steps</sub>
</p>

In this game, one teammate only sees the top half of the court and the other only the bottom half, so each can tell the other where the ball is. The upper number comes from the player who sees the top half. In this team, `7` and `5` mean "not in my half", `3` "on the rivals' side" and `1` "in the middle". They stay quiet when the ball is close to their own side.

After a million steps of training, every kind of team had two tests:

- **Against itself, but misled:** does the team use what it hears? The players on one side heard what was meant for players in another match. Both sides are the same team and hear equally much, but only one of them hears the truth. The table shows how often that side won. 50% would mean that what they hear makes no difference.
- **Against teams that never talk:** is the team better off? The others trained just as long and see just as little.

| Matches won | Against itself, but misled | Against teams that never talk |
|---|:-:|:-:|
| 2v2 Pong, words | 83% | 75% |
| 2v2 Doom, words | 53% | 39% |
| 2v2 Doom, pings | 60% | 53% |

**Words** have to get their meaning from the agents themselves. On their own, they never got that far, and their words stayed random. So now they get [speaking lessons](docs/rules.md#the-2v2-games) while they train. In a lesson, the code looks up where each player sees a rival, or the ball, and makes the words that tell this best more likely. Which word means what is still up to them, and every team ends up with other words.

In Doom, such a word says too little: "there is a rival in front of me" does not help a teammate who can't see which way you are looking. [A test](docs/results.md#why-words-say-so-little-in-doom) showed that even perfect words would only tell them that there is a rival, but not where.

**Pings** say more: your teammate sees which way the rival is from where *they* stand. The agents only have to learn when to ping. On their own, they pressed the button about half of the time, whether they saw a rival or not. Now they get lessons for that too, and ping about 8 out of 10 times when they see a rival. All six teams that learned this won more often with the right pings than with wrong ones. But against six teams that never ping, they won only 462 of 864 matches. The best of them won 99 of its 144, and the worst only 41. So for now, the luck of the training matters more than the pings.

[This page](docs/results.md) has all the experiments and numbers.

## Watch it learn

Every game has its own player, called an agent. This is the one for [Pokémon Red](docs/rules.md#pokémon-red) at four points of its training, at 10x speed. Each clip starts in the bedroom of a new game:

<table align="center">
<tr valign="top">
<td align="center" width="50%"><img src="gifs/pokemon-0.gif" width="347" alt="The agent walks around in its bedroom"><br><b>before training</b><br><sub>15 points per try</sub></td>
<td align="center" width="50%"><img src="gifs/pokemon-150000.gif" width="347" alt="The agent leaves its house and meets Professor Oak"><br><b>150,000 steps</b><br><sub>30 points per try</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/pokemon-300000.gif" width="347" alt="The agent follows Professor Oak to his laboratory"><br><b>300,000 steps</b><br><sub>43 points per try</sub></td>
<td align="center"><img src="gifs/pokemon.gif" width="347" alt="The agent picks Charmander and wins a fight against a Squirtle"><br><b>1,000,000 steps</b><br><sub>59 points per try</sub></td>
</tr>
</table>

At first it presses random buttons, and in this clip it never leaves the bedroom. Later it finds the way out, meets Professor Oak and follows him to his laboratory. In the last clip it picks Charmander and wins its first fight, against its rival's Squirtle. That clip is a bit longer than the others, so you can see how the fight ends. The points are the average of 8 tries.

## The other games

These agents have been trained too, for this many steps:

<table align="center">
<tr valign="top">
<td align="center" width="50%"><img src="gifs/doom-defend.gif" width="347" alt="The agent turns around and shoots monsters that come closer"><br><a href="docs/rules.md#doom-defend"><b>doom-defend</b></a><br><sub>400,000 steps</sub></td>
<td align="center" width="50%"><img src="gifs/doom-health.gif" width="347" alt="The agent walks from medkit to medkit on a green floor"><br><a href="docs/rules.md#doom-health"><b>doom-health</b></a><br><sub>300,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/doom-basic.gif" width="347" alt="The agent steps sideways and shoots a monster"><br><a href="docs/rules.md#doom-basic"><b>doom-basic</b></a><br><sub>120,000 steps</sub></td>
<td align="center"><img src="gifs/boxing.gif" width="238" alt="Two boxers, seen from above"><br><a href="docs/rules.md#atari"><b>boxing</b></a><br><sub>600,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/pong.gif" width="238" alt="Pong"><br><a href="docs/rules.md#atari"><b>pong</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center"><img src="gifs/space-invaders.gif" width="238" alt="Space Invaders"><br><a href="docs/rules.md#atari"><b>space-invaders</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/breakout.gif" width="238" alt="Breakout"><br><a href="docs/rules.md#atari"><b>breakout</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center"><img src="gifs/ms-pacman.gif" width="238" alt="Ms. Pac-Man"><br><a href="docs/rules.md#atari"><b>ms-pacman</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/doom-corridor.gif" width="347" alt="The agent runs towards armed guards in a corridor"><br><a href="docs/rules.md#doom-corridor"><b>doom-corridor</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center"><img src="gifs/doom-deathmatch.gif" width="347" alt="The agent runs through an arena with high walls"><br><a href="docs/rules.md#doom-deathmatch"><b>doom-deathmatch</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center" colspan="2"><img src="gifs/pong-2v2.gif" width="238" alt="Pong with two paddles on each side"><br><a href="docs/rules.md#2v2-pong"><b>pong-2v2</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
</table>

In `doom-defend` the agent has to hold the middle of a round room. In `doom-health` the floor is poisonous, so it has to find medkits. In `doom-basic` it has to shoot the monster. In `doom-corridor` it should reach the armour at the end, but so far it only gets past the first guards. `doom-deathmatch` is still too hard for it: it should fight monsters, but mostly runs into walls. In Boxing it is the white one, and in Pong the green one on the right. `pong-2v2` is the same game as `pong-2v2-talk`, but nobody says anything.

## The rules

[One page](docs/rules.md) has all of them: what earns points in each game, which buttons there are, how long a try lasts, what the agent sees and how it learns. The name under a clip takes you to the rules of that game.

Some you might not expect: in Doom the agent never sees its own health. And every agent plays a little randomly, even when it is being scored.

## How it learns

1. The screen is shrunk to a small grey picture. The agent gets the last four, so it can tell what is moving.
2. A small neural network looks at them and picks a button.
3. The agent plays 8 copies of the game at once. After every 128 steps in each copy, whatever earned more points than expected becomes a bit more likely.

This method is called PPO. The code for it comes from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3). In the 2v2 games one agent plays all four players, and learns by playing against itself and against older versions of itself. Words are the exception: points do not teach them, [speaking lessons](docs/rules.md#the-2v2-games) do.

Doom runs on [ViZDoom](https://vizdoom.farama.org), Atari on [ALE](https://github.com/Farama-Foundation/Arcade-Learning-Environment) and Pokémon on [PyBoy](https://github.com/Baekalfen/PyBoy).

## Set it up

Tested on Linux with Python 3.12. Any version from 3.11 to 3.14 should work.

On GitHub, press the green Code button, choose Download ZIP and unpack it. Open a terminal in its folder. On Ubuntu, first add the one thing it does not come with:

```bash
sudo apt update && sudo apt install python3-venv
```

Then install the rest. If you have an NVIDIA GPU, leave out the `torch` line: the last line then installs the GPU version, and training uses it automatically.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

In every new terminal, go to this folder and run `source .venv/bin/activate` first. Without it, Ubuntu does not know the command `python`.

## Play it yourself

Join a match of 2v2 Doom: you and a trained teammate against two trained rivals. Three trained teams come with the project, so this works straight away. But don't play [on public Wi-Fi](docs/rules.md#network-ports), because others there could reach the game.

```bash
python play.py doom-2v2-ping
```

<p align="center">
<img src="docs/play.png" width="560" alt="What you see when you play: your pistol, a rival between the crates, and what your teammate says in the top left corner">
</p>

Walk and turn with the arrow keys, or walk and step sideways with `W` `A` `S` `D`. Shoot with the space bar or `Ctrl`. Hold `1` to ping the rival you see. In the top left corner you read where your teammate is, and which way the rivals are that they ping. Close the window to stop.

In `doom-2v2-talk` you hold `1` to `7` to say a word instead. The agents made the words up. [Here](agents/README.md#what-the-words-mean) is what they mean in the included team.

If you train a team of your own with `python train.py doom-2v2-ping`, you play with that one from its first save on. To go back to the included team, rename the folder `runs/doom-2v2-ping`.

## Train your own

Teach an agent to shoot the monster in `doom-basic`. This takes about 5 minutes on a 4-core machine:

```bash
python train.py doom-basic --steps 120_000
```

It prints a line every 10,000 steps. The average score first drops and then climbs to about 80.

Film what it learned. This saves 8 seconds as `gifs/doom-basic.gif`:

```bash
python record.py doom-basic
```

And see [how good it is](docs/rules.md#testing-an-agent), compared with pressing random buttons:

```bash
python versus.py doom-basic
```

### Other games and longer training

For another game, use the name under its clip, or one of the other versions of [2v2 Doom](docs/rules.md#2v2-doom). They all work straight away. Pokémon Red is called `pokemon`, and that game is not included: save your own copy (the USA/Europe version) as `roms/PokemonRed.gb`. Git ignores everything in `roms/`, so it cannot be uploaded by accident.

Don't run 2v2 Doom on public Wi-Fi, because it keeps [network ports](docs/rules.md#network-ports) open.

You can add these to any `train.py` command:

- `--steps 5_000_000` trains for longer. The default is 1,000,000 steps, added up over all copies and players.
- `--resume` carries on from the saved agent, for another full `--steps` on top of what it already did. Without it, training refuses to start if there already is an agent, so nothing gets overwritten.
- `--copies 16` plays more copies at once. The default of 8 uses about 2 GB of memory. More is faster until you run out of CPU cores, except in 2v2 Pong, where all matches run in one program.

Agents are saved in `runs/` every 50,000 steps, so you can stop with Ctrl+C and resume later. On a 4-core machine without a GPU, a million steps takes about half an hour for Atari, 45 minutes for solo Doom and 2v2 Pong, an hour for 2v2 Doom and 75 minutes for Pokémon. Hard games need many more steps than that.

## The files

```
train.py               teach an agent
record.py              film it
versus.py              score it
listen.py              test the words
play.py                play it yourself

games/
  __init__.py          the list of games
  common.py            what agents see
  atari.py             five Atari games
  doom.py              five Doom levels
  pokemon.py           Pokémon Red
  team_pong.py         2v2 Pong
  team_doom.py         2v2 Doom
  arena.py             the Doom arena
  past_selves.py       older rivals
  speaking_lessons.py  for teams that talk

docs/rules.md          every rule
docs/results.md        every experiment
agents/                teams to play with
roms/                  your own games
tests/                 the checks
research/              the review
```

Every script lists its options with `--help`.

`python -m pytest` runs the checks. The ones that need Pokémon Red or a pretend screen (`sudo apt install xvfb libxtst6`) are skipped without them.

The project started from a [research review](research/README.md): what others have found about training agents to fight each other and to communicate. Three of its ideas are built in here. Some matches are played against older versions, teammates see different things, and there is a team that is always told where the nearest rival is, to find out whether talking could help at all.

The code is under the [MIT License](LICENSE). The clips show other people's games, which keep their own licenses.
