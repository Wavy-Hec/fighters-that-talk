# Fighters That Talk

One small trainer that learns to play Atari, Doom and Pokémon Red, alone or in teams of two that talk to each other. The agent only gets a small grey picture of the screen, and all it can do is press buttons.

<table>
<tr>
<td align="center"><img src="gifs/doom-2v2.gif" width="400"><br><b>doom-2v2</b><br>trained for 300,000 steps</td>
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

Tested on Linux with Python 3.12. Any version from 3.11 to 3.14 should work.

On Ubuntu, first add two things it does not come with:

```bash
sudo apt install python3-venv git
```

Then download this project. On GitHub, press the green Code button, choose Download ZIP and unpack it. Or, if git on your computer is logged in to GitHub:

```bash
git clone https://github.com/Wavy-Hec/fighters-that-talk
```

Open a terminal in its folder and run these one by one:

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -r requirements.txt
```

Skip the `torch` command if you have an NVIDIA GPU. The last one then installs the GPU version, and training uses it automatically.

Every time you open a new terminal, go to this folder and run `source .venv/bin/activate` again. Without it, Ubuntu does not know the command `python`.

Doom and Atari work straight away. Pokémon needs [your own copy of the game](#pokémon-red-bring-your-own-copy).

## Use it

Teach an agent to play. This takes about 5 minutes on a 4-core machine, and for this easy game that was enough:

```bash
python train.py doom-basic --steps 120_000
```

It prints a table every few seconds. The number to watch is `ep_rew_mean`, the average score of the last 100 tries. In `doom-basic` it first drops and then climbs to about 80. The same numbers are saved in `runs/doom-basic/log-from-0/progress.csv`.

Film what it learned, saved as `gifs/doom-basic.gif`:

```bash
python record.py doom-basic
```

It films 8 seconds. Add `--seconds 20` for a longer film. Every game except 2v2 Doom gives the same film each time, so add `--seed 1` to see another one.

See how good it is, compared with pressing random buttons:

```bash
python versus.py doom-basic
```

It plays 8 tries, or 8 matches in the 2v2 games. That is a small sample, so luck plays a part. Run it a few times and add up the results before you believe a difference.

Swap `doom-basic` for any name in the table below. Useful options for training:

| Option | What it does |
|---|---|
| `--steps 5_000_000` | Practise for longer. The default is 1,000,000 button presses, added up over all copies and all players. |
| `--copies 16` | Play more copies of the game at once. The default is 8, which uses about 2 GB of memory. More is faster until you run out of CPU cores, except in 2v2 Pong, where all matches run in one program. |
| `--resume` | Carry on from the saved agent, for another full `--steps` on top of what it already did. Without it, training refuses to start if there is already an agent, so nothing gets overwritten. |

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
| `doom-deathmatch` | Fight every kind of monster in an arena | +1 to +10 per kill, more for tougher monsters |
| `pokemon` | Explore, build a team and follow the story | +0.1 per new tile, +1 per team level, +2 per story event, +10 per gym badge |
| `pong-2v2` | Win at Pong as a team of two | +1 for your team's points, -1 for theirs |
| `pong-2v2-talk` | The same, but you can only see half the court | The same |
| `doom-2v2` | Win a two against two gunfight | +1 for every 100 damage and +1 for every kill by your team, and the same taken away for theirs |
| `doom-2v2-talk` | The same, with teammates that talk | The same |

In Pokémon, each try starts in the bedroom of a new game and lasts 2,048 button presses. That is enough to get the first Pokémon. To aim for gym badges, raise `PRESSES_PER_TRY` in `games/pokemon.py` and carry on with `--resume`. The agent has no Start or Select button, which keeps it out of the main menu. It also means it can never use moves like Cut, so the second badge is as far as it can get. To go further, add `"start"` to `BUTTONS` and train a new agent.

In every 2v2 game, talking or not, all four players share one network, which learns by playing against itself. In one of every four matches the rivals are an older version of it, so new tricks don't make it forget the old ones. That needs at least 4 copies. Until the first save, these rivals press random buttons, and only the last 10 saved versions are kept.

`versus.py` tells you how good a 2v2 team really is. It plays your team against random buttons and counts the wins. The team with more points at the end wins, so in Doom one extra hit is enough. If you have trained both Doom teams, `python versus.py doom-2v2-talk` also lets the one that talks play the one that cannot. In the training tables, `ep_rew_mean` only tells you whether your team beats its older versions: then it is above 0. It stays small, because most players counted there play against themselves.

### Rules you might not expect

- **One button at a time.** In Doom the agent cannot turn or shoot while it walks, and it cannot run. Some solo levels have only three buttons: in `doom-basic` it can only step sideways and shoot, in `doom-defend` only turn and shoot, and in `doom-health` only turn and walk forward. Atari is the exception: there, one press can be a direction and the fire button together. In 2v2 Pong the serve button is always held down, because the game takes a point from a team that waits too long.
- **Every press lasts a moment.** That is 4 frames in Atari (15 presses a second), 4 tics in Doom (about 9 a second) and 24 frames in Pokémon (0.4 seconds).
- **It plays a little randomly.** The agent does not always press its favourite button. It draws one by chance, favourites more often. It trains, plays and is scored that way. The Boxing agent scores about 7 points like this, and about 14 when it only presses its favourites.
- **Points soon beat points later.** With every press, a future point counts 1% less. A point 100 presses away counts for about a third. That is 11 seconds in Doom and 40 in Pokémon.
- **The picture is not exactly the screen.** Doom's bar with health and ammunition is left out. In the solo levels the red flash when you get hurt is left out too, so in `doom-health` the agent cannot see that it is losing health. In Atari each picture is the last two frames laid over each other, because some things are only drawn every other frame. In 2v2 Pong the scoreboard is blacked out, the left team sees the court mirrored, and the second player of each team sees a white bar at the top, so it knows which of the two it is. 2v2 Doom has [its own changes](#2v2-doom).
- **Doom has time limits.** `doom-basic` lasts 9 seconds, `doom-deathmatch` two minutes and the others one minute. In `doom-defend` you get 26 bullets, so 26 is the best possible score. In `doom-corridor` stepping back costs points.
- **Atari scores are not the published kind.** Games start after a short random wait, and the code presses fire at the start of every life (this serves the ball in Breakout). A button never sticks (in many papers it does 25% of the time). Losing a life ends a try in training, but the scores count whole games.
- **Points are rescaled for learning.** They are divided by their usual size, and one press never counts for more than ten times that. The scores you see are always the real points.

## Pokémon Red: bring your own copy

The game is **not included**. You need your own copy of Pokémon Red (the USA/Europe version) saved as `roms/PokemonRed.gb`. The code checks that it is the right version. Everything in `roms/` is ignored by git, so the game cannot be uploaded by accident.

## How it works

1. The screen is shrunk to a small grey picture. The agent sees the last four, so it can tell what is moving.
2. A small neural network looks at them and picks a button.
3. After every 128 button presses in each copy, the network is nudged toward whatever earned more points than expected. This method is called PPO. The code for it comes from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

```
train.py               teaches an agent to play any game
record.py              films a game as a GIF
versus.py              compares an agent with random buttons, and the talking Doom team with the silent one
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

Each time they move, players can also say one of seven words or stay quiet, and only their teammate hears it. Nobody tells them what the words mean. They have to work that out by playing.

Are they listening? Agents that can talk often learn to ignore each other, so check before believing in it:

```bash
python listen.py doom-2v2-talk
```

It swaps the word a player hears for one that was said at another moment, and counts how often they would now press a different button. A team that never heard a word also reacts a little, because any change in the picture matters a bit to a trained network. So if you have also trained `doom-2v2`, it shows that team the same pictures. Only a clearly higher number than theirs means that teammates listen.

**First results: talking does not help yet.** Both Doom teams practised for 300,000 button presses.

| 24 matches | Won | Drawn | Lost |
|---|---|---|---|
| Silent team against random buttons | 18 | 3 | 3 |
| Talking team against random buttons | 20 | 4 | 0 |
| Talking team against the silent team | 7 | 0 | 17 |

They hardly listen either. A different word changed a player's next button on 2.9% of the moves, against 2.3% for the team that never heard a word. Perhaps they need more practice, because they also have to learn what to say and what it means. Or perhaps knowing more does not win this game. Each team was trained only once, so luck plays a part too.

To try it yourself, train both teams for equally long and let them play each other:

```bash
python versus.py doom-2v2-talk
```

Both teams see the same part of the game, so only the words differ. One training run proves little. Train both teams a few times, each time with a different folder, like `--runs runs-2`.

<table>
<tr>
<td align="center"><img src="gifs/pong-2v2-talk.gif" width="200"><br><b>pong-2v2-talk</b><br>random buttons, so these words mean nothing yet</td>
</tr>
</table>

## 2v2 Doom

A match lasts one minute. Everyone has a pistol that never runs out, and players who die come back about a second later, as far from the others as possible. Teammates cannot hurt each other, and nobody can run or jump.

Two things are different in the picture the agent sees. Rivals are painted white and the teammate black, because red and blue look the same in grey. And a black strip across the top tenth is kept free for the teammate's word, which shows up as a white block. Without talking the strip stays empty, so `doom-2v2` and `doom-2v2-talk` only differ in the words.

The arena is drawn as text in `games/arena.py`. Move the walls (`#`) and spawn points (`S`, at least four) around and you have a new battlefield:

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
```

```bash
python play.py doom-2v2-talk
```

| To do this | Press |
|---|---|
| Walk and turn | arrow keys, or `W` `A` `S` `D` to walk and step sideways |
| Shoot | `Ctrl` or space |
| Talk to your teammate | hold `1` to `7` |
| Stop | close the window |

Escape opens Doom's own menu, and no other key does anything. So you can do exactly what the agents can do, except that you can press several keys at once.

You are on the red team. Your teammate's words show up in the top left corner, one a second: the one they said most. (The agents hear a new one with every move.) Nobody knows what they mean, because the agents made them up. Watch what your teammate does and see if you can work it out.

When a minute is over the score starts again, and everybody plays on from where they are.

### Good to know

Doom runs a match as a small network game between four copies of itself. While it runs, each match keeps four ports open that other devices on your network could reach, so don't train it on public Wi-Fi.

When matches start, Doom prints hundreds of lines such as "Contacting host". That is normal.

If a match ever freezes or crashes, training stops with an error instead of hanging, and `--resume` carries on from the last save.

## The research behind it

The [`research/`](research/README.md) folder holds the review this project started from: what others have found about training agents to fight each other and to communicate. Open `research/fighters-that-talk.html` in a browser to read it.

## Run the checks

```bash
python -m pytest
```

The Pokémon checks are skipped if you have not added the game. The checks for playing yourself need a pretend screen, and are skipped without it:

```bash
sudo apt install xvfb libxtst6
```
