# Fighters That Talk

This program learns to play Doom, Atari games and Pokémon Red by trial and error. It sees the screen as a small grey picture and can only press buttons. A trained player for every game, called an agent, is included.

In some games, two players team up against two others, and teammates can say one of seven words or ping a rival.

<p align="center">
<img src="gifs/doom-crew-talk.gif" width="400" alt="A Doom match between two fighters: a map from above, the views of both lookouts, and below each view the word they say and what it means"><br>
<a href="docs/rules.md#two-in-one-fighter"><b>doom-crew-talk</b></a><br>
<sub>trained for 1,000,000 steps (a step is one choice of what to press)</sub>
</p>

Each of these fighters is shared by two players. The lookout sees and walks, and the gunner turns and shoots but sees only the word its lookout says. In this team, `1` means a rival on the left, `3` in the middle and `4` on the right. Quiet means that nobody is in view. The map, the points and the meanings are only shown to people.

<p align="center">
<img src="docs/words.png" width="700" alt="Four grey tiles. The one for quiet has no white patch. For 1 it is on the left, for 3 in the middle and for 4 on the right"><br>
<sub>How the lookout's screen differs from its average when it says each word. The white patches are rivals.</sub>
</p>

In [speaking lessons](docs/rules.md#the-2v2-games), the code looks up where the lookout sees the rival, and the word that already fits that place best becomes more likely. So every team ends up with its own words. The gunner gets no lessons.

## Does talking help?

Several teams of each kind played silent teams that had trained just as long: 300,000 steps in 2v2 Doom and 1,000,000 in the other two games. A draw counts as half a win.

| Game | Teams with | Won against silent teams |
|---|---|:-:|
| 2v2 Pong | words | 75% |
| Doom, two players per fighter | words | 68% |
| 2v2 Doom | pings | 58% |
| 2v2 Doom | words | 36% |

Words clearly help in the first two. Both numbers for 2v2 Doom could be luck, though the ping teams also won 57% of their matches against copies of themselves without pings, and that is not luck. There is no sign that words help in 2v2 Doom, and that version was taken out. [docs/results.md](docs/results.md) has the numbers and how sure they are.

<table align="center">
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/pong-2v2-talk.gif" width="320" alt="Pong with two paddles on each side and a number next to each player"><br>
<a href="docs/rules.md#2v2-pong"><b>pong-2v2-talk</b></a><br>
<sub>1,000,000 steps</sub>
</td>
<td align="center" width="50%">
<img src="gifs/doom-2v2-ping.gif" width="320" alt="A Doom match with four fighters: yellow arrows on the map, and a yellow block at the edge of a view"><br>
<a href="docs/rules.md#2v2-doom"><b>doom-2v2-ping</b></a><br>
<sub>1,000,000 steps</sub>
</td>
</tr>
</table>

In 2v2 Pong, one teammate sees only the top half of the court and the other only the bottom half. In this team, `1` means that the ball is in the middle, `3` on the rivals' side, and `5` and `7` out of sight. Quiet means close to their own side. The upper number comes from the player who sees the top half.

In 2v2 Doom, everyone has a fighter of their own. A yellow arrow points from a player to the rival they ping, and a yellow block at the edge of the teammate's view shows on which side that rival is.

## Install

Tested only on Linux with Python 3.12, though 3.11 to 3.14 should work. Windows needs [WSL](https://learn.microsoft.com/windows/wsl/install), and everything below runs in its terminal.

On GitHub, press Code and then Download ZIP (about 100 MB). Unpack it and open a terminal in the folder. On Windows, type `wsl` in that terminal first. On Ubuntu, first run:

```bash
sudo apt update && sudo apt install python3-venv libopenal1
```

The rest takes about 1.5 GB. Leave out the `torch` line if you have an NVIDIA GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

In a new terminal, go to this folder and run the `source` line again. To update later, install the new version in a new folder and move `runs` and `roms/PokemonRed.gb` there.

## Play it yourself

Rivals start on level 1 of 5, go up one when you win and down one when you lose. `--level 5` starts at the top, and `Escape` stops a game.

Games that start with `doom-crew` or `doom-2v2` [open network ports](docs/rules.md#network-ports), so don't run them on public Wi-Fi.

```bash
python play.py doom-crew-talk
```

<p align="center">
<img src="docs/play-crew.png" width="560" alt="The window as the lookout: a rival shoots on the left, and at the top are the words 1, 3 and 4 with their meanings. The first one is yellow">
</p>

You are the lookout, and an agent is your gunner. Walk with the arrow keys or WASD, and hold `1`, `3` or `4` to say where the rival is. The gunner turns to the side you say even if nobody is there, so that is also how you look around. When you say nothing, it mostly turns right.

```bash
python play.py doom-crew-talk --gunner
```

<p align="center">
<img src="docs/play-gunner.png" width="400" alt="The window as the gunner: black, with a large 4 inside a circle, a white dot on the circle, and at the top the words 1, 3 and 4 with their meanings">
</p>

Now it is the other way round: an agent sees, walks and talks. You turn with the arrow keys and shoot with space or `Ctrl`, but you see nothing except its word. No word means that it sees nobody. The dot on the circle shows which way you face, seen from above.

```bash
python play.py doom-2v2-ping
```

<p align="center">
<img src="docs/play.png" width="560" alt="The window with a fighter of your own: a pistol, crates, a rival by the wall on the left, and at the top the labels rival and teammate">
</p>

You and an agent play two others, each with a fighter of their own. The arrow keys walk and turn, WASD walk and step sideways, space or `Ctrl` shoots, and `1` pings the rival you see. The strip at the top shows which way your teammate is, and the rival they ping.

Doom matches last a minute, with a point for every 100 damage and one for every kill.

```bash
python play.py boxing-1v1
```

`surround-1v1` (like Snake or Tron) and `pong-1v1` start the same way. Move with the arrow keys or WASD, and punch with space or `Ctrl`.

<table align="center">
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/boxing-1v1.gif" width="240" alt="Two boxers from above: black has white at the ropes, then white drives him across the ring and catches up"><br>
<a href="docs/rules.md#one-against-one"><b>boxing-1v1</b></a><br>
<sub>3,000,000 steps<br>you are the black boxer</sub>
</td>
<td align="center" width="50%">
<img src="gifs/surround-1v1.gif" width="240" alt="Two snakes fill a blue field with their trails"><br>
<a href="docs/rules.md#one-against-one"><b>surround-1v1</b></a><br>
<sub>2,000,000 steps<br>you have the orange head</sub>
</td>
</tr>
<tr valign="top">
<td align="center" colspan="2">
<img src="gifs/pong-1v1.gif" width="240" alt="Pong with one paddle on each side"><br>
<a href="docs/rules.md#one-against-one"><b>pong-1v1</b></a><br>
<sub>1,000,000 steps<br>you are on the left</sub>
</td>
</tr>
</table>

## Train your own

```bash
python train.py doom-basic --steps 120_000
python record.py doom-basic
python versus.py doom-basic
```

Training takes about 5 minutes on four cores. `record.py` then saves a clip in `runs/doom-basic/`, and `versus.py` compares the agent with random buttons and with the included one.

<p align="center">
<img src="gifs/doom-basic.gif" width="320" alt="The agent steps sideways and shoots a monster"><br>
<a href="docs/rules.md#doom-basic"><b>doom-basic</b></a><br>
<sub>120,000 steps</sub>
</p>

For another game, use the name under its clip. The default is 1,000,000 steps, which takes from half an hour (Atari) to an hour (Pokémon) on four cores without a GPU. `Ctrl+C` stops, and the same command carries on from the last save.

All scripts use your own agent once there is one, and `--runs agents` gives the included one back. `--help` lists the other options.

## The other games

`python watch.py doom-defend` shows the agent playing in a window, and the other names work the same way. [docs/rules.md](docs/rules.md) has the rules of every game, and [agents/README.md](agents/README.md) the scores.

### Doom

<table align="center">
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/doom-defend.gif" width="320" alt="The agent turns around in a round room and shoots monsters"><br>
<a href="docs/rules.md#doom-defend"><b>doom-defend</b></a><br>
<sub>1,000,000 steps<br>26 bullets, about 21 monsters hit</sub>
</td>
<td align="center" width="50%">
<img src="gifs/doom-health.gif" width="320" alt="The agent walks from medkit to medkit on a green floor"><br>
<a href="docs/rules.md#doom-health"><b>doom-health</b></a><br>
<sub>350,000 steps<br>medkits on a poisonous floor</sub>
</td>
</tr>
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/doom-corridor.gif" width="320" alt="The agent shoots its way down a corridor to the green armour"><br>
<a href="docs/rules.md#doom-corridor"><b>doom-corridor</b></a><br>
<sub>3,000,000 steps<br>reaches the armour in about 3 of 4 tries</sub>
</td>
<td align="center" width="50%">
<img src="gifs/doom-deathmatch.gif" width="320" alt="The agent shoots monsters with a shotgun"><br>
<a href="docs/rules.md#doom-deathmatch"><b>doom-deathmatch</b></a><br>
<sub>1,000,000 steps<br>six kinds of monsters</sub>
</td>
</tr>
</table>

### Pokémon Red

In [`pokemon`](docs/rules.md#pokémon-red), the goal is the second gym badge. A marker in the agent's picture shows the way three steps ahead, but the clips leave it out. The agent had to learn to follow it, to talk to people and to fight.

<p align="center">
<img src="gifs/pokemon.gif" width="320" alt="The agent loses against Misty, walks back from the Pokémon Center, and this time its Squirtle beats her Staryu and Starmie"><br>
<b>2,000,000 steps</b><br>
<sub>wins both badges in 31 of 32 games<br>this is the end of one, at 10x speed</sub>
</p>

These clips show earlier parts of the story, played at earlier stages of the same training, also at 10x speed. The checkpoints are averages over at least 8 whole games.

<table align="center">
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/pokemon-0.gif" width="320" alt="The agent reads the bookshelf in its house, steps outside for a moment and goes back in"><br>
<b>before training</b><br>
<sub>3 of 49 checkpoints<br>random buttons</sub>
</td>
<td align="center" width="50%">
<img src="gifs/pokemon-150000.gif" width="320" alt="The agent picks Squirtle, beats its rival's Bulbasaur and walks out of town"><br>
<b>150,000 steps</b><br>
<sub>12 of 49 checkpoints<br>here it beats its rival</sub>
</td>
</tr>
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/pokemon-600000.gif" width="320" alt="The agent walks into the gym, and its Squirtle beats Brock's Geodude and Onix"><br>
<b>600,000 steps</b><br>
<sub>39 of 49 checkpoints<br>here it wins the first badge</sub>
</td>
<td align="center" width="50%">
<img src="gifs/pokemon-1000000.gif" width="320" alt="In Mt. Moon, the agent beats two trainers with hardly any health left and takes a fossil"><br>
<b>1,000,000 steps</b><br>
<sub>49 of 49 checkpoints<br>here it wins a fossil</sub>
</td>
</tr>
</table>

After 1,000,000 steps, the agent needed about 2 hours of game time for both badges. After 2,000,000, it takes about an hour and a half.

The game is not included. To train or watch `pokemon`, save your own copy (USA/Europe) as `roms/PokemonRed.gb`. This agent trained with the two commands below, which takes about 2 hours on four cores and needs 10 GB of memory. The second one carries on from the first, but the agent changes less in every round of learning.

```bash
python train.py pokemon --steps 150_000 --copies 48
python train.py pokemon --steps 2_000_000 --copies 48 --learning-rate 0.0001
```

### Atari

<table align="center">
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/pong.gif" width="240" alt="Pong with one paddle on each side"><br>
<a href="docs/rules.md#atari"><b>pong</b></a><br>
<sub>3,000,000 steps<br>the agent is green</sub>
</td>
<td align="center" width="50%">
<img src="gifs/boxing.gif" width="240" alt="A white and a black boxer, seen from above"><br>
<a href="docs/rules.md#atari"><b>boxing</b></a><br>
<sub>3,000,000 steps<br>the agent is white</sub>
</td>
</tr>
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/space-invaders.gif" width="240" alt="A cannon shoots at rows of invaders"><br>
<a href="docs/rules.md#atari"><b>space-invaders</b></a><br>
<sub>1,000,000 steps</sub>
</td>
<td align="center" width="50%">
<img src="gifs/breakout.gif" width="240" alt="A paddle bounces a ball into rows of coloured bricks"><br>
<a href="docs/rules.md#atari"><b>breakout</b></a><br>
<sub>3,000,000 steps</sub>
</td>
</tr>
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/ms-pacman.gif" width="240" alt="Ms. Pac-Man eats dots and blue ghosts in a maze"><br>
<a href="docs/rules.md#atari"><b>ms-pacman</b></a><br>
<sub>3,000,000 steps</sub>
</td>
<td align="center" width="50%">
<img src="gifs/kung-fu-master.gif" width="240" alt="A fighter in white knocks down one attacker after another"><br>
<a href="docs/rules.md#atari"><b>kung-fu-master</b></a><br>
<sub>1,000,000 steps</sub>
</td>
</tr>
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/donkey-kong.gif" width="240" alt="At the bottom of the ladders, a small man jumps over barrels"><br>
<a href="docs/rules.md#atari"><b>donkey-kong</b></a><br>
<sub>1,000,000 steps<br>jumps over barrels, 100 points each</sub>
</td>
<td align="center" width="50%">
<img src="gifs/mario-bros.gif" width="240" alt="A man in a purple cap jumps from floor to floor among creatures"><br>
<a href="docs/rules.md#atari"><b>mario-bros</b></a><br>
<sub>3,000,000 steps<br>hardly better than random buttons</sub>
</td>
</tr>
<tr valign="top">
<td align="center" width="50%">
<img src="gifs/frogger.gif" width="240" alt="A frog crosses a road between cars, then a river on turtles and logs"><br>
<a href="docs/rules.md#atari"><b>frogger</b></a><br>
<sub>3,000,000 steps<br>crosses the road and most of the river</sub>
</td>
<td align="center" width="50%">
<img src="gifs/pong-2v2.gif" width="240" alt="Pong with two paddles on each side"><br>
<a href="docs/rules.md#2v2-pong"><b>pong-2v2</b></a><br>
<sub>1,000,000 steps<br>like pong-2v2-talk, but silent</sub>
</td>
</tr>
</table>

## Credits and licence

The agents learn with PPO from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3). The games run on [ViZDoom](https://vizdoom.farama.org), [ALE](https://github.com/Farama-Foundation/Arcade-Learning-Environment) and [PyBoy](https://github.com/Baekalfen/PyBoy). The project started from [a review of the research](research/README.md) on agents that fight and communicate.

The code is under the [MIT License](LICENSE). The clips show other people's games, which keep their own licences.
