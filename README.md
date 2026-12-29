# Fighters That Talk

This program learns to play Doom, Pong, Pokémon Red and other games by trial and error. While it plays, all it gets is a small grey picture of the screen, and all it can do is press buttons.

In some of the games, teammates can also talk. Either they say one of seven words, and settle during training which word stands for what they see. Or they ping a rival, and their teammate sees on which side that rival is.

You can [play yourself](#play-it-yourself): join a match with a trained teammate, or box against a trained rival. Or [train your own player](#train-your-own), called an agent: the easiest game takes 5 minutes.

<p align="center">
<img src="gifs/doom-2v2-talk.gif" width="400" alt="A Doom match: a map from above with all four players and the words they say, and below it what each of them sees"><br>
<a href="docs/rules.md#2v2-doom"><b>doom-2v2-talk</b></a><br>
<sub>trained for 1,000,000 steps</sub>
</p>

On top is the arena from above, where every player lights up what they can see. Below are the views of all four, with the red team on the left. One agent plays all four. A number is the word this player says to their teammate. The white marker at the top of a view shows which way that teammate is, and the grey one which way they are looking. Nobody told them what the words mean, but most of the time you can see it: `6` is a rival straight ahead, `3` one on the left, `4` one on the right, and `2` means that nobody is in view. `1` mostly comes from players who have just appeared.

A step is one choice of what to press, and in Doom there are about 9 a second. The agents see neither the map nor the points.

## Watch it learn

Every game has its own agent. This is the one for [Pokémon Red](docs/rules.md#pokémon-red) at four points of its training, at 10x speed. Each clip starts in the bedroom of a new game:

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

At first it presses random buttons, and in this clip it never leaves the bedroom. Later it finds the way out, meets Professor Oak and follows him to his laboratory. In the last clip it picks Charmander and wins its first fight, against its rival's Squirtle. The points are the average of 8 tries.

## Does talking help?

In 2v2 Pong, yes. In 2v2 Doom, pings help a little, but words don't yet.

<table align="center">
<tr valign="top">
<td align="center" width="50%"><img src="gifs/pong-2v2-talk.gif" width="300" alt="Pong with two paddles on each side, and a number next to each player"><br><a href="docs/rules.md#2v2-pong"><b>pong-2v2-talk</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center" width="50%"><img src="gifs/doom-2v2-ping.gif" width="300" alt="A Doom match: on the map, yellow arrows point from players to the rivals they ping, and below, a yellow block at the edge of a view shows on which side that rival is"><br><a href="docs/rules.md#2v2-doom"><b>doom-2v2-ping</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
</table>

In Pong, one teammate only sees the top half of the court and the other only the bottom half, so each can tell the other where the ball is. The upper number comes from the player who sees the top half. In this team, `7` and `5` mean "not in my half", `3` "on the rivals' side" and `1` "in the middle". They stay quiet when the ball is close to their own side.

In Doom, a yellow arrow on the map is a ping, and in the teammate's view, a yellow block at the edge shows on which side that rival is. The agents see it in white.

To find out if talking helps, several teams of each kind played teams that never say anything and trained just as long. In Doom, that was only 300,000 steps:

| | Matches won |
|---|:-:|
| 2v2 Pong, words | 75% |
| 2v2 Doom, pings | 58% |
| 2v2 Doom, words | 36% |

A draw counts as half a win. In Doom, both numbers can still be luck. But the ping teams also won 57% of their matches against themselves without pings.

**Words** get their meaning during training. With points alone, they stayed random. So teams with words also get [speaking lessons](docs/rules.md#the-2v2-games): the code looks up where each player sees a rival, or the ball, and makes the words that tell this best more likely. Which word means what is still up to the players, so in every team the words mean something else.

**Pings** always mean the same: a white block at the edge of your teammate's view shows on which side the rival is. Rivals are painted white too, so agents turn to the block anyway, and nobody has to learn what a ping means. In lessons, the players practise when to ping, but nobody sees pings while a team trains.

[This page](docs/results.md) has the numbers, how sure they are, and what was changed and why.

## Set it up

Tested on Linux with Python 3.12, but not on a Mac. Any version from 3.11 to 3.14 should work, and `python3 --version` shows yours. One of the packages does not exist for Windows. There, first install [WSL](https://learn.microsoft.com/windows/wsl/install), which gives you an Ubuntu terminal, and do everything in that. This way is not tested yet.

On GitHub, press the green Code button, choose Download ZIP (about 100 MB) and unpack it. Open a terminal in the folder that has `play.py` in it. On Windows, open that folder in the Explorer, type `wsl` in the address bar and press Enter. On Ubuntu, first add two things it may not come with, one for Python and one for the sound in Doom:

```bash
sudo apt update && sudo apt install python3-venv libopenal1
```

Then install the rest, which takes about 1.5 GB. If you have an NVIDIA GPU, leave out the `torch` line: the last line then installs the GPU version, and training uses it automatically.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

In every new terminal, go to this folder and run `source .venv/bin/activate` first. Without it, Ubuntu does not know the command `python`.

To get a newer version later, download the ZIP again and unpack it somewhere else. Copy everything from its folder into this one, let it replace the old files, and run the last `pip install` line again. Your agents in `runs/` and your game in `roms/` stay, but changes you made to the project's own files are lost. If a new version changes the buttons of a game, your old agent for it no longer fits. The program then tells you to rename its folder, and you can train a new one.

## Play it yourself

Trained agents come with the project, so this works straight away. The rivals start on level 1 of 5. Each time you win, they get one level better, and when you lose, one worse. Add `--level 5` to any `play.py` command to meet them at their best right away.

### 2v2 Doom

Join a match: you and a trained teammate against two trained rivals. But don't play, watch or train 2v2 Doom [on public Wi-Fi](docs/rules.md#network-ports), because others there could reach the game.

```bash
python play.py doom-2v2-ping
```

<p align="center">
<img src="docs/play.png" width="560" alt="The window when you play: your pistol, a rival between the crates, both teams' points, the time left, and at the top a strip with the words teammate and rival">
</p>

- **Keys:** walk and turn with the arrow keys, not the mouse. `W` `A` `S` `D` walk and step sideways. Shoot with the space bar or `Ctrl`. Press `1` to ping the rival you see. `Escape` stops the game.
- **Points:** your team gets one for every 100 damage and one for every kill. After a minute, the team with more points wins, and the next match starts by itself.
- **The strip at the top** shows which way your teammate is, and the rival they ping. The middle is straight ahead, and both ends are behind you.

In `doom-2v2-talk` you hold `1` to `7` to say a word instead. Your teammate's word stands in the strip where they are looking. The agents made the words up. [Here](agents/README.md#what-the-words-mean) is what they mean in the included team.

### One against one

Box against a trained agent, or play Pong or Surround against one:

```bash
python play.py boxing-1v1
```

```bash
python play.py surround-1v1
```

```bash
python play.py pong-1v1
```

<table align="center">
<tr valign="top">
<td align="center" width="50%"><img src="gifs/boxing-1v1.gif" width="238" alt="A white and a black boxer, seen from above"><br><a href="docs/rules.md#one-against-one"><b>boxing-1v1</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center" width="50%"><img src="gifs/surround-1v1.gif" width="238" alt="Two snakes leave trails and try not to run into them"><br><a href="docs/rules.md#one-against-one"><b>surround-1v1</b></a><br><sub>2,000,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center" colspan="2"><img src="gifs/pong-1v1.gif" width="238" alt="Pong with one paddle on each side"><br><a href="docs/rules.md#one-against-one"><b>pong-1v1</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
</table>

In these clips, the same agent plays both sides. You are the black boxer, the snake with the orange head on the left, or the paddle on the left. Move with the arrow keys or `W` `A` `S` `D`, and tap the space bar or `Ctrl` to punch. Surround works like Snake or Tron: whoever runs into a wall or a trail loses the round.

### Just watch

This shows an agent playing in a window. In 2v2 Doom, you see the map and all four views:

```bash
python watch.py doom-2v2-talk
```

This works with every game on this page, because each one comes with a trained agent. Only Pokémon also needs [your own copy of the game](#other-games-and-longer-training).

### Your own agents

If you train an agent of your own, for example with `python train.py boxing-1v1`, all scripts use that one from its first save on. Add `--runs agents` to get the included one back. [Here](docs/rules.md#playing-it-yourself) are the rest of the rules for playing.

## Train your own

Teach an agent to shoot the monster in `doom-basic`. This takes about 5 minutes on a 4-core machine:

```bash
python train.py doom-basic --steps 120_000
```

It prints a line every 10,000 steps. The average score starts far below 0, because every shot and every moment costs points, and climbs to about 80.

Film what it learned. This saves 8 seconds as a GIF in `runs/doom-basic/`:

```bash
python record.py doom-basic
```

And see [how good it is](docs/rules.md#testing-an-agent), compared with random buttons and with the included agent:

```bash
python versus.py doom-basic
```

### Other games and longer training

For another game, use the name under its clip [further down](#the-other-games), or one of the other versions of [2v2 Doom](docs/rules.md#2v2-doom). They all work straight away, except Pokémon Red. It is called `pokemon`, and the game is not included: save your own copy (the USA/Europe version) as `roms/PokemonRed.gb`. Git ignores everything in `roms/`, so it cannot be uploaded by accident.

You can add these to any `train.py` command:

- `--copies 16` plays 16 copies of the game at once instead of 8. The 8 use about 2 GB of memory. More copies are faster as long as there is a free CPU core for each. In the 1v1 games and 2v2 Pong they are not, because there all matches run in one program.
- `--steps 5_000_000` trains until the agent has that many steps, added up over all copies and players. The default is 1,000,000.

Agents are saved in `runs/` every 50,000 steps. You can stop with Ctrl+C at any time, and the same command carries on from the last save. To start over, rename the agent's folder. On a 4-core machine without a GPU, a million steps takes about half an hour for Atari and the 1v1 games, 45 minutes for solo Doom and 2v2 Pong, an hour for 2v2 Doom and 75 minutes for Pokémon. Hard games need many more steps than that.

In the 1v1 and 2v2 games, the average score can fall while the agent gets better. It only counts matches against older versions of the agent, and they get better too.

## The other games

Below each clip is how long the agent trained. All of them are included, so you can also [watch them play](#just-watch). [This table](agents/README.md) shows how many points they get.

### Doom

<table align="center">
<tr valign="top">
<td align="center" width="50%"><img src="gifs/doom-defend.gif" width="347" alt="The agent turns around and shoots monsters that come closer"><br><a href="docs/rules.md#doom-defend"><b>doom-defend</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center" width="50%"><img src="gifs/doom-health.gif" width="347" alt="The agent walks from medkit to medkit on a green floor"><br><a href="docs/rules.md#doom-health"><b>doom-health</b></a><br><sub>350,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/doom-corridor.gif" width="347" alt="The agent shoots its way through a corridor and reaches the green armour"><br><a href="docs/rules.md#doom-corridor"><b>doom-corridor</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center"><img src="gifs/doom-deathmatch.gif" width="347" alt="The agent shoots monsters with a shotgun"><br><a href="docs/rules.md#doom-deathmatch"><b>doom-deathmatch</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center" colspan="2"><img src="gifs/doom-basic.gif" width="347" alt="The agent steps sideways and shoots a monster"><br><a href="docs/rules.md#doom-basic"><b>doom-basic</b></a><br><sub>120,000 steps</sub></td>
</tr>
</table>

- `doom-defend`: it has to hold the middle of a round room. It has 26 bullets, and hits about 21 monsters with them.
- `doom-health`: the floor is poisonous, so it has to find medkits. In a test, it survived the whole minute in all 32 tries.
- `doom-corridor`: it has to get past the guards and reach the armour at the end. It manages that in about 4 of 10 tries.
- `doom-deathmatch`: it has to shoot six kinds of monsters. In this clip it has picked up a shotgun.
- `doom-basic`: it has to shoot the monster.

### Atari

<table align="center">
<tr valign="top">
<td align="center" width="50%"><img src="gifs/pong.gif" width="238" alt="Pong"><br><a href="docs/rules.md#atari"><b>pong</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center" width="50%"><img src="gifs/boxing.gif" width="238" alt="Two boxers, seen from above"><br><a href="docs/rules.md#atari"><b>boxing</b></a><br><sub>3,000,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/space-invaders.gif" width="238" alt="Space Invaders"><br><a href="docs/rules.md#atari"><b>space-invaders</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center"><img src="gifs/breakout.gif" width="238" alt="Breakout"><br><a href="docs/rules.md#atari"><b>breakout</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/ms-pacman.gif" width="238" alt="Ms. Pac-Man"><br><a href="docs/rules.md#atari"><b>ms-pacman</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center"><img src="gifs/kung-fu-master.gif" width="238" alt="A fighter in white knocks down one attacker after another"><br><a href="docs/rules.md#atari"><b>kung-fu-master</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/donkey-kong.gif" width="238" alt="At the bottom of the ladders, a small man jumps over one barrel after another"><br><a href="docs/rules.md#atari"><b>donkey-kong</b></a><br><sub>1,000,000 steps</sub></td>
<td align="center"><img src="gifs/mario-bros.gif" width="238" alt="A man with a purple cap jumps from floor to floor, and creatures walk around on them"><br><a href="docs/rules.md#atari"><b>mario-bros</b></a><br><sub>3,000,000 steps</sub></td>
</tr>
<tr valign="top">
<td align="center"><img src="gifs/frogger.gif" width="238" alt="A frog hops across a road between the cars, and then over turtles and logs in a river"><br><a href="docs/rules.md#atari"><b>frogger</b></a><br><sub>3,000,000 steps</sub></td>
<td align="center"><img src="gifs/pong-2v2.gif" width="238" alt="Pong with two paddles on each side"><br><a href="docs/rules.md#2v2-pong"><b>pong-2v2</b></a><br><sub>1,000,000 steps</sub></td>
</tr>
</table>

- `pong`: it is the green one on the right.
- `boxing`: it is the white one.
- `donkey-kong`: it found a trick. Instead of climbing up, it stays at the bottom and jumps over one barrel after another, for 100 points each.
- `mario-bros`: this one is hard. Now and then it knocks a creature over and kicks it away, but so far that earns only a few more points than random buttons.
- `frogger`: it gets across the road and most of the way across the river, but hardly ever to the other side.
- `pong-2v2`: the same game as `pong-2v2-talk`, but nobody says anything.

## The rules

[One page](docs/rules.md) has all of them: what earns points in each game, which buttons there are, how long a try lasts, what the agent sees and how it learns. The name under a clip takes you to the rules of that game.

Some you might not expect: in Doom the agent never sees its own health. And every agent plays a little randomly, even when it is being scored.

## How it learns

1. The screen is shrunk to a small grey picture. The agent gets the last four, so it can tell what is moving.
2. A small neural network looks at them and picks a button.
3. The agent plays 8 copies of the game at once. After every 128 steps in each copy, whatever earned more points than expected becomes a bit more likely.

This method is called PPO. The code for it comes from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3). In the 1v1 and 2v2 games one agent plays everybody, and learns by playing against itself and against older versions of itself.

Doom runs on [ViZDoom](https://vizdoom.farama.org), Atari on [ALE](https://github.com/Farama-Foundation/Arcade-Learning-Environment) and Pokémon on [PyBoy](https://github.com/Baekalfen/PyBoy).

## The files

```
train.py               teach an agent
record.py              film it
versus.py              score it
listen.py              test the words
play.py                play it yourself
watch.py               watch an agent play

games/
  __init__.py          the list of games
  common.py            what agents see
  atari.py             nine Atari games
  doom.py              five Doom levels
  pokemon.py           Pokémon Red
  duel.py              the 1v1 games
  team_pong.py         2v2 Pong
  team_doom.py         2v2 Doom
  arena.py             the Doom arena
  past_selves.py       older rivals
  speaking_lessons.py  for teams that talk or ping

docs/rules.md          every rule
docs/results.md        the experiments
agents/                a trained agent for every game
roms/                  your copy of Pokémon Red
tests/                 the checks
research/              the review
```

Every script lists its options with `--help`.

`python -m pytest` runs the checks. The ones that need Pokémon Red or a pretend screen (`sudo apt install xvfb libxtst6`) are skipped without them.

The project started from a [research review](research/README.md): what others have found about training agents to fight each other and to communicate.

The code is under the [MIT License](LICENSE). The clips show other people's games, which keep their own licenses.
