# The rules

What the agents see, what they can press, what earns them points and how they learn. [Back to the front page](../README.md).

- Every game: [seeing and pressing](#seeing-and-pressing), [learning](#learning)
- Solo games: [Atari](#atari), [Doom](#solo-doom), [Pokémon Red](#pokémon-red)
- Two against two: [both games](#the-2v2-games), [2v2 Pong](#2v2-pong), [2v2 Doom](#2v2-doom), [network ports](#network-ports)
- Testing: [an agent](#testing-an-agent), [the words](#testing-the-words)

## Seeing and pressing

- The agent sees the last four pictures of the screen, in grey and only 84 by 84 pixels each ([`games/common.py`](../games/common.py)). They are not exactly the screen. What is left out or changed is listed with each game.
- With every step it chooses what to press, and holds it for a moment. It can also press nothing, except in Pokémon. In solo Doom and Pokémon it presses one button at a time, so in solo Doom it cannot turn or shoot while it walks.
- It plays a little randomly. It does not always make its favourite choice. It draws one by chance, favourites more often. It trains, plays and is scored that way. The Boxing agent scores about 7 points like this, and about twice as many when it only presses its favourites.

## Learning

- The method is PPO, with the usual settings for learning from pictures. They are all in [`train.py`](../train.py), with what each one does.
- The agent learns after every 128 steps in each copy of the game.
- Points soon beat points later. A future point counts 1% less for every step it is away. After 100 steps (11 seconds in Doom, 40 in Pokémon) about a third is left.
- Points are divided by their usual size, and one step never counts for more than ten times that. The scores you see are always the real points.
- There is a tiny bonus for not being too predictable, so the agent keeps trying things.
- Running out of time does not count as dying, or staying alive would look as bad as being killed.

## Atari

`pong` `boxing` `breakout` `space-invaders` `ms-pacman` ([`games/atari.py`](../games/atari.py))

- Points: the game's own score.
- Buttons: the joystick and its fire button. One press can be a direction and fire together. A step lasts 4 frames, so there are 15 a second.
- Time: one whole game, but 30 minutes at most. In training, losing a life ends a try. The scores you see count whole games.
- Picture: the last two frames laid over each other, because some things are only drawn every other frame.
- A game starts after a random wait of up to half a second. The code presses fire at the start of every life, which serves the ball in Breakout.
- A button never sticks. In many papers it does 25% of the time, so don't compare these scores with published ones.

## Solo Doom

These levels come with [ViZDoom](https://vizdoom.farama.org) ([`games/doom.py`](../games/doom.py)).

- Doom counts time in tics: 35 tics is one second. A step lasts 4 tics, so there are about 9 a second.
- The agent cannot run.
- The bar with health and ammunition is left out of the picture, and so is the red flash when you get hurt.

### doom-basic

Shoot the one monster in the room.

- Points: +106 for the kill, -5 per shot, -1 per tic.
- Buttons: step left, step right, shoot.
- Time: 9 seconds.

### doom-defend

Hold the middle of a round room.

- Points: +1 per kill, -1 for dying. There are 26 bullets, so 26 is the best possible score.
- Buttons: turn left, turn right, shoot.
- Time: one minute.

### doom-corridor

Reach the armour at the end of a guarded corridor.

- Points: some for getting closer, the same off for stepping back, +1000 for reaching it, -100 for dying.
- Buttons: walk forward or back, step sideways, turn, shoot.
- Time: one minute.

### doom-health

Stay alive on a poisonous floor by finding medkits. The agent cannot see that it is losing health.

- Points: +1 per tic alive, +1 for every bit of health it picks up, -100 for dying. The level itself pays nothing for health. This project added that, because without it the agent never found out what medkits are for.
- Buttons: turn left, turn right, walk forward.
- Time: one minute.

### doom-deathmatch

Fight six kinds of monsters in an arena.

- Points: +1 to +10 per kill, more for tougher monsters.
- Buttons: walk forward or back, step sideways, turn, shoot, change weapon. The mouse is not used.
- Time: two minutes.

## Pokémon Red

`pokemon` ([`games/pokemon.py`](../games/pokemon.py)): explore, build a team and follow the story.

- Points: +0.1 per new tile, +1 per team level, +2 per story event, +10 per gym badge. Nothing is ever taken away.
- Buttons: up, down, left, right, A and B. A step lasts 24 frames (0.4 seconds).
- Every try starts in the bedroom of a new game.
- Time: 2,048 steps, about 14 minutes in the game. That is enough to get the first Pokémon. To aim for gym badges, raise `STEPS_PER_TRY` in `games/pokemon.py` and carry on with `--resume`.
- There is no Start or Select button, which keeps the agent out of the main menu. It also means it can never use moves like Cut, so the second badge is as far as it can get. To go further, add `"start"` to `BUTTONS` in the same file and train a new agent.
- The code checks that your copy of the game is the USA/Europe version.

## The 2v2 games

- One agent plays all four players, and learns by playing against itself.
- In one of every four matches the rivals are an older version of it, so new tricks don't make it forget the old ones ([`games/past_selves.py`](../games/past_selves.py)). That needs at least 4 copies.
- The older version is picked at random from the last 10 saves. Until the first save, these rivals press random buttons. Their steps do not count.
- In the games that end in `-talk`, players say one of seven words with every step, or stay quiet. Only their teammate hears it. Words earn no points, and nobody tells the players what they mean.
- A word is a white block in a black strip across the top tenth of the teammate's picture. Each word has its own place.
- Talking only helps when your teammate knows something you don't, so in both talking games the players see different things.

### 2v2 Pong

`pong-2v2` `pong-2v2-talk` ([`games/team_pong.py`](../games/team_pong.py))

- Points: +1 for your team's points, -1 for theirs.
- Buttons: up and down. The serve button is always held down, because the game takes a point from a team that waits too long. A step lasts 4 frames, so there are 15 a second.
- Time: until a team has 21 points.
- Picture: the scoreboard is blacked out and the left team sees the court mirrored. The second player of each team sees a white bar at the top, so it knows which of the two it is.
- In `pong-2v2-talk`, one teammate sees only the top half of the court and the other only the bottom half. Both always see their own team's paddles. In `pong-2v2`, everybody sees the whole court.

### 2v2 Doom

`doom-2v2` `doom-2v2-talk` `doom-2v2-told` ([`games/team_doom.py`](../games/team_doom.py))

- Points: +1 for every 100 damage and +1 for every kill by your team, the same off for theirs. The team with more points wins, so one extra hit is enough.
- Buttons: walk forward or back, step sideways, turn and shoot, all at the same time if they like. A step lasts 4 tics, so there are about 9 a second. Nobody can run or jump, and nothing helps them aim.
- Time: one minute.
- Everyone has a pistol that never runs out. Teammates cannot hurt each other. Players who die come back about a second later, as far from the others as possible and facing the middle.
- Picture: rivals are painted white and the teammate black, because red and blue look the same in grey. The bar with health and ammunition is left out.
- Everyone only sees what is in front of them, and crates block the view. The strip for the words is there in every version, so they only differ in what it says: nothing in `doom-2v2`, the teammate's word in `doom-2v2-talk`.
- In `doom-2v2-told` the players don't talk. The game says one of the same seven words to each of them, and it is always the right one: the direction of the nearest rival. 4 is straight ahead, 3 to 1 is further and further to the left, and 5 to 7 further and further to the right. That is about the most useful thing a teammate could say, so this team shows whether talking can help at all. A real teammate has a harder job: it does not know where you are or which way you are looking.

#### The arena

It is drawn as text in [`games/arena.py`](../games/arena.py). Move the walls (`#`) and the places where players appear (`S`, at least four) around and you have a new battlefield. Keep a wall all the way around. That wall looks different on each half, so players can tell where they are.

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

#### Network ports

Doom runs a match as a small network game between four copies of itself. While it runs, each match keeps four ports open that other devices on your network could reach, so don't run 2v2 Doom on public Wi-Fi. No other game opens a port.

If a match ever freezes or crashes, training stops with an error instead of hanging, and `--resume` carries on from the last save.

#### Playing it yourself

You are on the red team. Escape opens Doom's own menu, and apart from the keys on the [front page](../README.md#play-it-yourself) no other key does anything. So you can do exactly what the agents can do.

You see one word a second: the one your teammate said most. The agents hear a new one with every step. When a minute is over, the score starts again and everybody plays on from where they are.

## Testing an agent

- `versus.py` plays 8 tries, or 8 matches in a 2v2 game. That is a small sample, so luck plays a part. Add up a few runs before you believe a difference.
- In a 2v2 game your team plays against random buttons, half of the matches on each side. If you have also trained `doom-2v2`, the talking team and the told team play that silent team as well.
- While a 2v2 team trains, the average score only counts the matches against its older versions. Above 0 means that it beats them.
- Training also saves all its numbers, for `doom-basic` in `runs/doom-basic/log-from-0/progress.csv`.
- `record.py` makes a new film every time. Add `--seconds 20` for a longer one. In 2v2 Doom it leaves out the first 2 seconds, when everybody arrives in a bright flash. Without a trained agent it presses random buttons.

## Testing the words

Train the teams for equally long and let each of them play the silent team:

```bash
python train.py doom-2v2 --steps 300_000
python train.py doom-2v2-talk --steps 300_000
python train.py doom-2v2-told --steps 300_000
python versus.py doom-2v2-talk
python versus.py doom-2v2-told
python listen.py doom-2v2-talk
```

`versus.py` plays 8 matches at a time, so run it a few times and add them up. One training run proves little. So do all of this several times, each time in a new folder: add for example `--runs runs-2` to all six commands.

Agents that can talk often learn to ignore each other. So `listen.py` watches 4 matches, swaps the word a player hears for one that was said at another moment, and counts how often they would now choose different buttons. It shows the silent team the same pictures. They react a little too, because any change in the picture matters a bit to a trained agent. Only a clearly higher number than theirs means that teammates listen.
