# Fighters That Talk

One small trainer that learns to play Atari, Doom and Pokémon Red, alone or in teams of two that talk to each other. The agent only sees the screen and only presses buttons, like a person would.

<table>
<tr>
<td align="center"><img src="gifs/doom-2v2.gif" width="400"><br><b>doom-2v2</b><br>random buttons</td>
<td align="center"><img src="gifs/doom-2v2-talk.gif" width="400"><br><b>doom-2v2-talk</b><br>trained for 300,000 steps</td>
</tr>
</table>

Red team on the left, blue team on the right. The numbers are the words the players say to their teammate.

<table>
<tr>
<td align="center"><img src="gifs/doom-basic.gif" width="220"><br><b>doom-basic</b><br>trained for 120,000 steps</td>
<td align="center"><img src="gifs/pokemon.gif" width="220"><br><b>pokemon</b><br>trained for 150,000 steps</td>
<td align="center"><img src="gifs/pong-2v2.gif" width="160"><br><b>pong-2v2</b><br>random buttons</td>
</tr>
<tr>
<td align="center"><img src="gifs/doom-defend.gif" width="220"><br><b>doom-defend</b><br>trained for 400,000 steps</td>
<td align="center"><img src="gifs/doom-corridor.gif" width="220"><br><b>doom-corridor</b><br>random buttons</td>
<td align="center"><img src="gifs/doom-deathmatch.gif" width="220"><br><b>doom-deathmatch</b><br>random buttons</td>
</tr>
<tr>
<td align="center"><img src="gifs/pong.gif" width="160"><br><b>pong</b><br>random buttons</td>
<td align="center"><img src="gifs/boxing.gif" width="160"><br><b>boxing</b><br>trained for 600,000 steps</td>
<td align="center"><img src="gifs/breakout.gif" width="160"><br><b>breakout</b><br>random buttons</td>
</tr>
<tr>
<td align="center"><img src="gifs/space-invaders.gif" width="160"><br><b>space-invaders</b><br>random buttons</td>
<td align="center"><img src="gifs/ms-pacman.gif" width="160"><br><b>ms-pacman</b><br>random buttons</td>
<td align="center"><img src="gifs/doom-health.gif" width="220"><br><b>doom-health</b><br>random buttons</td>
</tr>
</table>

"Random buttons" means that game has not been trained yet. The Pokémon clip runs at 10x speed and shows the agent leaving home, meeting Professor Oak and picking its first Pokémon.

## Set up

Tested on Linux with Python 3.12.

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r requirements.txt
```

Skip the second command if you have an NVIDIA GPU. The third one then installs the GPU version, and training uses it automatically.

Doom and Atari work straight away. Pokémon needs [your own copy of the game](#pokémon-red-bring-your-own-copy).

## Use it

Teach an agent to play:

```bash
python train.py doom-basic
```

Film what it learned, saved as `gifs/doom-basic.gif`:

```bash
python record.py doom-basic
```

See how good it is, compared with pressing random buttons:

```bash
python versus.py doom-basic
```

Swap `doom-basic` for any name in the table below. Useful options for training:

| Option | What it does |
|---|---|
| `--steps 5_000_000` | Practise for longer. The default is 1,000,000 button presses. |
| `--copies 16` | Play more copies of the game at once. The default is 8, which uses about 2 GB of memory. More is faster until you run out of CPU cores. |
| `--resume` | Carry on from the saved agent. Without it, training refuses to start if there is already an agent, so nothing gets overwritten. |

Agents are saved in `runs/` every 50,000 steps, so you can stop with Ctrl+C and resume later.

On a 4-core machine without a GPU, the default million steps takes about half an hour for Atari, 45 minutes for Doom and the 2v2 games, and 75 minutes for Pokémon. Hard games need many more steps than that.

## The games and how they are scored

| Name | The goal | What earns points |
|---|---|---|
| `pong` `boxing` `breakout` `space-invaders` `ms-pacman` | Beat the Atari game | The game's own score |
| `doom-basic` | Shoot the one monster in the room | +106 for the kill, -5 per shot, -1 per tic (35 tics is one second) |
| `doom-defend` | Hold the middle of a round room | +1 per kill, -1 for dying |
| `doom-corridor` | Reach the armour at the end of a guarded corridor | Points for getting closer, +1000 for reaching it, -100 for dying |
| `doom-health` | Stay alive on a poisonous floor by finding medkits | +1 per tic alive, -100 for dying |
| `doom-deathmatch` | Fight every kind of monster in an arena | Points per kill, more for tougher monsters |
| `pokemon` | Explore, build a team and follow the story | +0.1 per new tile, +1 per team level, +2 per story event, +10 per gym badge |
| `pong-2v2` | Win at Pong as a team of two | +1 for your team's points, -1 for theirs |
| `pong-2v2-talk` | The same, but you can only see half the court | The same |
| `doom-2v2` | Win a two against two gunfight | +1 for every 100 damage and +1 for every kill by your team, and the same taken away for theirs |
| `doom-2v2-talk` | The same, with teammates that talk | The same |

In Pokémon, each try starts in the bedroom of a new game and lasts 2,048 button presses. That is enough to get the first Pokémon. To aim for gym badges, raise `PRESSES_PER_TRY` in `games/pokemon.py` and carry on with `--resume`. The agent has no Start or Select button, which keeps it out of the main menu.

In the 2v2 games, the average score in the training log is above 0 when the team is beating its older versions. Use `versus.py` to see how good a team really is. It plays your team against random buttons and counts the wins.

## Pokémon Red: bring your own copy

The game is **not included**. You need your own copy of Pokémon Red (the USA/Europe version) saved as `roms/PokemonRed.gb`. The code checks that it is the right version. Everything in `roms/` is ignored by git, so the game cannot be uploaded by accident.

## How it works

1. The screen is shrunk to a small grey picture. The agent sees the last four, so it can tell what is moving.
2. A small neural network looks at them and picks a button.
3. After every batch of tries, the network is nudged toward whatever earned more points than expected. This method is called PPO, and it comes from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

```
train.py               teaches an agent to play any game
record.py              films a game as a GIF
versus.py              compares an agent with random buttons
listen.py              checks whether teammates listen to each other
play.py                lets you play 2v2 Doom with your agents
games/
    __init__.py        the list of games
    common.py          turns any screen into the picture the agent sees
    atari.py           Pong, Boxing, Breakout, Space Invaders, Ms. Pac-Man
    doom.py            five Doom levels
    team_doom.py       2v2 Doom, with or without talking
    arena.py           the 2v2 Doom arena, drawn as text
    past_selves.py     2v2 practice against older versions of the agent
    pokemon.py         Pokémon Red
    team_pong.py       2v2 Pong, with or without talking
roms/                  your own game files, never uploaded
tests/                 checks that every game works
research/              the review this project started from
```

## Teammates that talk

Talking only helps when your teammate knows something you don't, so in both talking games the players see different things:

- **`doom-2v2-talk`**: everyone only sees what is in front of them, and crates block the view.
- **`pong-2v2-talk`**: one teammate sees only the top half of the court and the other only the bottom half. Both can always see their own team's paddles.

Each time they move, players can also say one of seven words or stay quiet, and only their teammate hears it. Nobody tells them what the words mean. They have to work that out by playing. All four players share one network, which learns by playing against itself. In one of every four matches the rivals are an older version of it, so new tricks don't make it forget the old ones.

Are they listening? Agents that can talk often learn to ignore each other, so check before believing in it:

```bash
python listen.py doom-2v2-talk
```

It swaps the word a player hears for one that was said at another moment, and counts how often they would now press a different button. 0% means nobody listens.

**First results.** After a short training of 300,000 steps, the talking Doom team won 10 of 12 matches against random buttons. A different word changed a player's next button about 5% of the time, against 0% for a team that was never trained. So they have started to react to words. Whether that helps them win is still an open question. To find out, train `doom-2v2` and `doom-2v2-talk` for equally long, several times each, and compare them.

<img src="gifs/pong-2v2-talk.gif" width="200">

## 2v2 Doom

A match lasts one minute. Everyone has a pistol that never runs out, and players who die come back about a second later. Teammates cannot hurt each other. In the picture the agent sees, rivals are painted white and the teammate black.

The arena is drawn as text in `games/arena.py`. Move the walls (`#`) and spawn points (`S`) around and you have a new battlefield:

```
################
#S....S..S....S#
#..............#
#..##..##..##..#
#..#...##...#..#
#......##......#
#......##......#
#..#...##...#..#
#..##..##..##..#
#..............#
#S....S..S....S#
################
```

### Play it yourself

Take the first seat: you and a trained teammate against two trained rivals. Train them first, because the trained agents are too big to include here (about 21 MB each).

```bash
python train.py doom-2v2-talk
python play.py doom-2v2-talk
```

| To do this | Press |
|---|---|
| Walk and turn | arrow keys, or `W` `A` `S` `D` to walk and step sideways |
| Shoot | `Ctrl` or space |
| Talk to your teammate | hold `1` to `7` |
| Stop | close the window |

Your teammate's words show up in the top left corner. Nobody knows what they mean, because the agents made them up. Watch what your teammate does and see if you can work it out.

### Good to know

Doom runs a match as a small network game between four copies of itself. While it runs, each match keeps one port open that other devices on your network could reach, so don't train it on public Wi-Fi.

If a match ever freezes or crashes, training stops with an error instead of hanging, and `--resume` carries on from the last save.

## The research behind it

The [`research/`](research/README.md) folder holds the review this project started from: what others have found about training agents to fight each other and to communicate. Open `research/fighters-that-talk.html` in a browser to read it.

## Run the checks

```bash
python -m pytest
```

The Pokémon checks are skipped if you have not added the game.
