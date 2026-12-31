# The rules

What the agents see, what they can press, what earns them points and how they learn. [Back to the front page](../README.md).

- Every game: [seeing and pressing](#seeing-and-pressing), [learning](#learning)
- Solo games: [Atari](#atari), [Doom](#solo-doom), [Pokémon Red](#pokémon-red)
- One against one: [Boxing, Surround and Pong](#one-against-one)
- Two against two: [all of them](#the-2v2-games), [2v2 Pong](#2v2-pong), [2v2 Doom](#2v2-doom), [two in one fighter](#two-in-one-fighter), [network ports](#network-ports)
- Against the agents: [playing it yourself](#playing-it-yourself)
- Testing: [an agent](#testing-an-agent), [the words](#testing-the-words)

## Seeing and pressing

- The agent sees the last four pictures of the screen, in grey and only 84 by 84 pixels each ([`games/common.py`](../games/common.py)). They are not exactly the screen. What is left out or changed is listed with each game.
- With every step it chooses what to press, and holds it for a moment. It can also press nothing, except in Pokémon. In 2v2 Doom, `doom-corridor`, `doom-deathmatch` and `doom-health` it can walk, step sideways, turn and shoot at the same time. With [two in one fighter](#two-in-one-fighter), two players share these buttons. In the other Doom levels and in Pokémon it presses one button at a time.
- It plays a little randomly. It does not always make its favourite choice. It draws one by chance, favourites more often. It trains, plays and is scored that way. That costs a few points: the agent for `boxing` gets 82 per match, and would get 86 if it only pressed its favourites. Only against you in Surround is it [more careful](#playing-it-yourself).

## Learning

- The method is PPO: choices that earned more points than expected become a little more likely. The settings are the usual ones for learning from pictures. The ones this project sets are in [`train.py`](../train.py). The rest are the defaults of Stable-Baselines3.
- The agent learns after every 128 steps in each copy of the game.
- The sooner a point comes, the more it counts: 1% less for every step it is away. After 100 steps (11 seconds in Doom, 40 in Pokémon) about a third is left.
- Points are divided by their usual size, and one step never counts for more than ten times that. The scores you see are always the real points.
- There is a tiny bonus for not being too predictable, so the agent keeps trying things.
- Running out of time does not count as dying. Otherwise, staying alive would look as bad as being killed. Only in Boxing, where nobody can die, does the end of the match count as a real end.

## Atari

`pong` `boxing` `breakout` `space-invaders` `ms-pacman` `kung-fu-master` `donkey-kong` `mario-bros` `frogger` ([`games/atari.py`](../games/atari.py))

- Points: the game's own score.
- Buttons: the joystick and its fire button. One press can be a direction and fire together. A step lasts 4 frames, so there are 15 a second.
- Time: one whole game, but 30 minutes at most. In training, losing a life ends a try. The scores you see count whole games.
- Picture: the last two frames laid over each other, because some things are only drawn every other frame.
- A game starts after a random wait of up to half a second. At the start of every life, the code presses fire, which serves the ball in Breakout. Then it presses right, or up in Boxing, Donkey Kong and Mario Bros. Ms. Pac-Man and Frogger have no fire button, and Kung-Fu Master only has it together with a direction, so there it presses nothing.
- A button never sticks. In many papers it does 25% of the time, so don't compare these scores with published ones.
- Learning rate: `space-invaders` trained its last 1,500,000 steps with `--learning-rate 0.0001`. That took it from about 340 points to 570.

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

- Points: +1 per kill, -1 for dying, and a quarter point off for every bullet it fires. The level itself does not charge for bullets. This project added that, because the agent cannot see how many are left, and without it, it fired all of them in the first 10 seconds. There are 26 bullets, so 19.5 is the best possible score.
- Buttons: turn left, turn right, shoot.
- Time: one minute.

### doom-corridor

Reach the armour at the end of a guarded corridor.

- Points: some for getting closer, the same off for stepping back, +1000 for reaching it, -100 for dying.
- Buttons: walk forward or back, step sideways, turn and shoot, all at the same time if it likes.
- Time: one minute.

### doom-health

Stay alive on a poisonous floor by finding medkits. The agent cannot see that it is losing health.

- Points: +1 per tic alive, +1 for every bit of health it picks up, -100 for dying. The level itself pays nothing for health. This project added that, because without it the agent never found out what medkits are for.
- Buttons: walk forward or back, step sideways, turn and shoot, all at the same time if it likes. Shooting does nothing here.
- Time: one minute.

### doom-deathmatch

Fight six kinds of monsters in an arena.

- Points: +1 to +10 per kill, more for tougher monsters.
- Buttons: walk forward or back, step sideways, turn and shoot, all at the same time if it likes. The agent has no buttons for changing weapons, but Doom switches to a new weapon when the player picks it up.
- Time: two minutes.

## Pokémon Red

`pokemon` ([`games/pokemon.py`](../games/pokemon.py)): follow the story to the second gym badge.

- Checkpoints: there are 49 on the way, and they only count in the right order. First, the agent gets a Squirtle from Professor Oak and fetches him a parcel from Viridian City, which opens the way north. Then it heals in Viridian City, walks through Viridian Forest, heals in Pewter City and beats Brock, the leader of the first gym. After that, it heals in front of Mt. Moon, walks through the cave and takes a fossil, heals in Cerulean City and beats Misty, the leader of the second gym. The whole list is in `games/pokemon.py`.
- First Pokémon: only Squirtle counts. If the agent takes one of the other two, it gets no further in that try. They lost much more often, and the agent cannot find that out by itself, because it chooses long before the hard fights.
- The way is the shortest one on foot to the next checkpoint, and jumping down a ledge counts as one step. The code works it out from the maps in the game file. If the next checkpoint is on another map or cannot be reached on this one, the way leads to the last checkpoint that can. In a wrong house, on a wrong road or after a wrong ladder, it leads back to where the agent came in.
- Points: +1 per checkpoint, or +5 if it is a gym leader. +0.05 for every step closer to the end of the way, and -0.05 for every step back. Steps closer to the next checkpoint than ever before pay double. +1 for beating a Pokémon, where every hit already pays its part. Wild Pokémon never run out, so more points do not always mean that the agent got further. But when they paid nothing, it ran away from them and stayed too weak.
- Picture: the agent cannot read what people tell it, so a marker shows it the way: a black square with a white middle, always 3 steps ahead on the way, or at the end of it. It leads around anybody who stands on these 3 steps. The points ignore people, so a step around somebody can cost 0.05. There is no marker in fights. The agent has to find out by itself what the marker means, how to talk to people and how to fight. Clips and `watch.py` show the real screen.
- A lost fight does not end a try. As usual in the game, it sends the agent back home, or to the last Pokémon Center it used, with full health. Poison can do the same, but the very first fight never does. Losing costs no points. When it did, one agent stopped pressing A and B as soon as its Pokémon had fainted, and the fight never ended. With the parcel, coming home like this reaches the next checkpoint too.
- Buttons: up, down, left, right, A and B. There is no Start or Select, which keeps the agent out of the main menu. A step lasts 24 frames (0.4 seconds), and a second longer when it leads to another place. Text runs fast, and there are no animations in fights.
- Training: a try ends with the second badge, or after 2,400 steps (about 16 minutes in the game) without reaching a checkpoint or getting closer to the next one than ever before. The game is saved at every checkpoint, in `runs/pokemon/saves/`, and a new save replaces the old one of the same checkpoint. A quarter of the tries start a new game. Half of the others continue from the furthest checkpoint that any copy has reached. The rest practise what is hard: the longer no copy has reached a checkpoint, the more tries start at the one before it. The average score that training prints only counts what a try earned itself, so it is lower than in `versus.py`.
- Learning rate: after its first 150,000 steps, the included agent trained with `--learning-rate 0.0001`, so it changed less in every round of learning. With the usual 0.00025, an earlier agent with other rules forgot parts of the way again after about 3 million steps.
- Outside training, every try starts in the bedroom of the same new game and ends with the second badge or after 24,576 steps, which is 2 hours and 45 minutes in the game.
- The code checks that your copy of the game is the USA/Europe version.

## One against one

`boxing-1v1` `surround-1v1` `pong-1v1` ([`games/duel.py`](../games/duel.py)): one agent plays both players and learns by playing itself, and older versions of itself like in [the 2v2 games](#the-2v2-games). The agents for the solo games `boxing` and `pong` only ever met the computer. They know how to beat it, but not anybody else.

Surround works like Snake or Tron. The snakes never stop during a round, and both leave a trail. Whoever runs into a wall or a trail loses the round, and the other one gets a point. If both crash at the same moment, for example head-on, both get one. Nobody can turn straight back or go diagonally. The longer a round takes, the faster both get.

- Points: the game's own score. In Boxing, every punch that lands is worth 1 or 2 points. The score of a match is your own points minus the rival's.
- In training, a point in Surround and Pong counts +1 for one player and -1 for the other. Boxers learn only from the punches they land themselves. When punches they took counted too, they learned to stay away from each other.
- Buttons: in Boxing, every direction of the joystick, with or without a punch. In Surround, up, down, left and right. In Pong, up and down. The fire button is always held down there, because somebody has to serve. It also makes players hit harder: with each of the first three hits, the ball gets faster, until it flies four times as fast as at first.
- A step lasts 4 frames, so there are 15 a second. In Surround, a step is one move of the snakes: 4 a second at first, and up to 20 in a long round. After a crash there is a break of about 4 seconds, or 15 steps, in which the loser's head blinks and nobody can move.
- Start: always the same, without the random wait of the solo games. In Pong, the first ball comes after a second and flies to the left.
- Time: in Boxing, a match takes two minutes, or ends as soon as somebody has 100 points. In Surround, it ends when somebody has 10 points, so 10 to 10 is a draw. In Pong, the first with 21 points wins.
- Picture: the last two frames laid over each other, as in the solo games. The second player sees the screen mirrored and with both players' colours swapped. So all players see themselves as the white boxer, or with the paddle on the right, and there is only one thing to learn.
- Picture in Surround: only the last frame, and only the field, without the score. An agent's own head is always in the middle. So the way ahead looks the same wherever it is, and it learns much faster. Everything outside the field looks like a wall. Its own head is white and the rival's light grey, because in grey the real colours look almost like the trails. The second player sees all this mirrored too.

## The 2v2 games

- One agent plays all four players, and learns by playing against itself.
- In one of every four matches the rivals are an older version of it, so new tricks don't make it forget the old ones ([`games/past_selves.py`](../games/past_selves.py)). That needs at least 4 copies.
- The older version is picked at random from the last 10 saves. It is the same one in all of these matches, and each time one of them ends, a new one is picked. Until the first save, these rivals press random buttons. Their steps do not count.
- In the games that end in `-talk`, players say one of seven words with every step, or stay quiet. Only their teammate hears it, one step later. Which word stands for what is up to the players, and nobody tells the listener.
- While these teams train, points only teach them what to do, and speaking lessons only teach them what to say ([`games/speaking_lessons.py`](../games/speaking_lessons.py)). After every 128 steps, the agent goes through all the pictures it just saw once more. For each one, the code looks up where that player saw a rival, or in Pong the ball: on the left, in the middle, on the right or nowhere. For "nowhere", staying quiet becomes more likely. For each of the other three, the word that already stands for it most clearly becomes more likely.
- So the players decide which word means what. At first, the word for a place is just one that they happen to say there a bit more often than elsewhere. This is counted over about the last 500 steps of all matches, for both teams together. "Left", "middle" and "right" always get three different words. If one word is the clearest for two of them, left picks first, then the middle.
- In the lessons, pictures with a rival and pictures without count equally in total over about the last 500 steps, however many there are of each. Lessons also make players surer: where one word fits twice as often as another, they learn to say it eight times as often.
- The players are not told where the rival is while they play. Nobody gets points for clear words, nor the tiny bonus for unpredictable ones. In 2v2 Doom, points alone left the words [random](results.md#learning-to-talk).
- Teams that ping get the same lessons, but what a ping means is fixed. So they learn to ping when they see a rival, and not to when they see nobody. Points do not teach when to ping. While a team trains, nobody sees the pings. [Here is why](results.md#pings-in-2v2-doom).
- The included team for `pong-2v2-talk` had an older version of these lessons. In those, any word could come to stand for any of the four, and so could staying quiet. That is why it stays quiet when the ball is close to its own side.
- Talking only helps when your teammate knows something you don't, so teammates see different things.

### 2v2 Pong

`pong-2v2` `pong-2v2-talk` ([`games/team_pong.py`](../games/team_pong.py))

- Points: +1 for your team's points, -1 for theirs.
- Buttons: up and down. The fire button is always held down, because the game takes a point from a team that waits too long to serve. A step lasts 4 frames, so there are 15 a second.
- Every match starts in the same way.
- Time: until a team has 21 points.
- Picture: the scoreboard is blacked out and the left team sees the court mirrored. The second player of each team sees a white bar at the top, so it knows which of the two it is.
- One player of each team sees only the top half of the court and the other only the bottom half. Both always see their own team's paddles, and the ball when it is next to them.

The two versions only differ in the talking and the speaking lessons:

- `pong-2v2`: nobody says anything.
- `pong-2v2-talk`: players say one of seven words, or stay quiet. A word is a white block in a black strip across the top sixth of the teammate's picture, and each word has its own place. In the speaking lessons, the middle is the middle third of the court.

### 2v2 Doom

`doom-2v2` `doom-2v2-ping` ([`games/team_doom.py`](../games/team_doom.py) and [`games/doom_match.py`](../games/doom_match.py))

- Points: +1 for every 100 damage and +1 for every kill by your team, the same off for theirs. The team with more points wins, so one extra hit is enough.
- While they train, players learn from something simpler: +1 for every 100 damage they do themselves, and nothing else. The points of the team teach much more slowly, because most of them come from what the other three do. And when damage they took cost points, some teams learned to hide. Matches and scores always count the points of the team.
- Buttons: walk forward or back, step sideways, turn and shoot, all at the same time if they like. A step lasts 4 tics, so there are about 9 a second. Nobody can run or jump, and nothing helps them aim.
- Time: one minute.
- Start: everybody appears at a random place marked `S` in [the arena](#the-arena), facing the middle. So a player can start close to a rival.
- Everyone has a pistol that never runs out. Teammates cannot hurt each other. Players who die come back about a second later, as far from the others as possible and facing the middle. Until then they can still ping.
- Picture: rivals are painted white and the teammate black, because red and blue look the same in grey. The bar with health and ammunition is left out. Unlike in solo Doom, the red flash when a player gets hurt stays in. While a player is dead, Doom's list of kills covers part of the picture.
- Everyone only sees what is in front of them, and crates block the view. But a white marker at the top shows which way the teammate is, like in most team shooters. In the middle means straight ahead, left means to the left, and at either end means behind. It is gone while the teammate is dead.

Apart from the lessons, the two versions only differ in the pings. In both, a black strip with the marker covers the top seventh of the picture.

- `doom-2v2`: nobody pings.
- `doom-2v2-ping`: players ping, or stay quiet. A ping marks the place where the rival is at that moment. A white block at the left or the right edge of the teammate's view shows on which side of them that place is. If the player who pings sees two rivals, the ping means the one closest to the middle of their screen. If they see none, nothing happens.
  - The block stays for 3 seconds, or until that rival dies or the next ping comes. If the rival walks on, it still shows the old place.
  - There is no block while the teammate sees a rival themselves, or when that place is within 25 degrees of straight ahead. A crate in between makes no difference.
  - It is as white as the rivals, because agents turn to those anyway. So nobody has to learn what a ping means.

<table align="center">
<tr valign="top">
<td align="center" width="50%"><img src="../gifs/doom-2v2-ping.gif" width="300" alt="A map with yellow arrows from players to the rivals they ping, and the views of all four players"><br><b>doom-2v2-ping</b></td>
<td align="center" width="50%"><img src="../gifs/doom-2v2.gif" width="300" alt="The same kind of match without any arrows or words"><br><b>doom-2v2</b></td>
</tr>
</table>

The clips show the arena from above, with both teams' points and the time left. Every player lights up what they can see. A yellow arrow is a ping. Below are the views of all four players, the red team on the left. In a view, `ping` means that this player pings a rival. The white marker at the top shows which way the teammate is: the middle is straight ahead. A yellow block at the edge is a ping for this player. The agents see it in white, and they never see the map, the points or the time.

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

### Two in one fighter

`doom-crew` `doom-crew-talk` ([`games/crew.py`](../games/crew.py) and [`games/doom_match.py`](../games/doom_match.py))

Here only two fighters meet, and each of them is played by two players:

- **The lookout** sees what is in front of the fighter and walks: forward, back and sideways.
- **The gunner** turns and shoots, but sees nothing.

In `doom-crew-talk`, the lookout says one of seven words with every step, or stays quiet. The gunner's picture is black, and each word is a white bar at its own place in it. In `doom-crew`, nobody says anything. That version is there to see how much the words help.

- Both look the same way. So "on the left" means the same for both, and the gunner can just turn there. In normal 2v2 Doom, your teammate would not know where your left is.
- One agent plays all four players. It can tell from the picture whether it is a lookout or a gunner. It always chooses from all buttons, but those of the other player do nothing.
- Both players learn from the damage that their fighter does. Everything else is as in [2v2 Doom](#2v2-doom), except that the lookout's picture has no strip and no marker, and that the arena is smaller. Until a dead fighter is back, its lookout can still talk.
- In the speaking lessons, the middle is the middle quarter of the screen. Only lookouts get lessons, because gunners have nothing to say.

<p align="center">
<img src="../gifs/doom-crew-talk.gif" width="300" alt="A map from above with two fighters, below it what both lookouts see, and below that a number on black for each gunner"><br>
<b>doom-crew-talk</b>
</p>

The clip shows the arena from above, below it what both lookouts see, the red one on the left, and at the bottom the word that their gunner hears and what it means. The meaning is only there for you. It was noted in the speaking lessons, and the players never see it.

The arena is smaller, because two fighters would hardly ever meet in the one for four:

```
##########
#S......S#
#........#
#..#..#..#
#..#..#..#
#........#
#S......S#
##########
```

### Network ports

Doom runs a match as a small network game between several Doom programs, one for each fighter. While a match runs, each of these programs keeps a port open that other devices on your network could reach. So don't run any game that starts with `doom-2v2` or `doom-crew` on public Wi-Fi. No other game opens a port.

If a match ever freezes or crashes, training stops with an error instead of hanging, and the same command carries on from the last save.

## Playing it yourself

You play with your own agent if you have trained one, and otherwise with the one that comes with the project ([`agents/`](../agents)). The same goes for `watch.py`, `record.py`, `versus.py` and `words.py`.

**Levels:** the rivals start on level 1 of 5. Each time you win, they get one level better, and each time you lose, one worse. After a draw, they stay the same. On level 5 they choose what to press with every step, like in training. On level 4 they only choose with every second step, on level 3 with every third, and on level 1 with every fifth. Until then they hold their buttons, so they react more slowly. A slow snake would crash right away, so in Surround the rival is careless instead: on level 4, one of ten choices is a random button, on level 3 two of ten, and on level 1 four of ten. In Doom, your teammate always plays as well as they can. You can start on another level, for example with `--level 3`.

**One against one:** you are the second player: the black boxer, the snake with the orange head on the left, or the paddle on the left. You can press 60 times a second, and the agent only once per step. In Boxing, tap the punch key: if you hold it, the arm just stays out. In Surround, the arrow key you pressed last counts. One careless move loses the round there, so the agent draws its choice five times and takes the one that comes up most often. When a match is over, the window shows for two seconds who won, and the next one starts by itself. In Pong, the winner's last point is missing on the scoreboard, because the game stops as soon as it is made.

**2v2 Doom:** you are on the red team, and one agent plays your teammate and both rivals. Apart from the keys on the [front page](../README.md#play-it-yourself) no other key does anything, and neither does the mouse. So you have the same buttons as the agents. But you see and press 35 times a second, and they only about 9 times. You also know more: you get a large picture in colour, your health, both teams' points, the time left and Doom's sounds.

When the minute is over, the window shows for two seconds who won. The next match starts by itself, and everybody appears at a new place with full health.

The strip at the top of the window shows which way your teammate is, and the rival they ping. A ping lasts for 3 seconds, as for the agents. But for you, it is the word `rival` in the strip. It points exactly at the place, and it also shows while you see a rival yourself or already look that way.

**Two in one fighter:** you are the red lookout, and one agent plays your gunner and both players of the blue fighter. You walk with the arrow keys or `W` `A` `S` `D`. Left and right step sideways, because only your gunner can turn. Hold `1` to `7` to say a word. If you hold two, the one you pressed last counts. Your gunner has learned the words of its own team and does not learn yours. So the strip at the top of the window shows the three that its lookout uses for a rival on the left, in the middle and on the right. Your gunner turns to what you say, even if nobody is there. When you say nothing, the included one mostly turns to the right. Everything else is as in 2v2 Doom.

With `--gunner`, you are the red gunner instead, and your lookout is an agent. You turn with the arrow keys or `A` and `D`, and shoot with space or `Ctrl`. You see the word that your lookout says at this moment. No word means that it sees nobody. The dot on the circle shows which way you face, seen from above, and the circle is gone while you are dead. That is more than an agent gets as the gunner: it only sees the words. The strip shows what the words mean, and you also get both teams' points, the time left and Doom's sounds.

## Testing an agent

- `versus.py` compares your agent with random buttons and with the agent that comes with the project. In a solo game each of them plays on their own, and you get the average scores. In a match, your agent plays against them, half of the time on each side.
- It plays 8 tries, or 8 matches in a 1v1 or 2v2 game. That is a small sample, so luck plays a part. Add up a few runs before you believe a difference.
- A team that talks also plays against itself, with the other side misled: those players hear a word from another match instead of their teammate's. A team that pings also plays against itself, and on the other side, the ping button does nothing. That is fair: nobody sees pings in training, so nobody is used to them. Both also play the silent team, from `doom-2v2`, `doom-crew` or `pong-2v2`: the included team plays the included one, and your team plays yours, if you have trained both. They are never mixed, because one of them may have trained for much longer. The silent team hears nothing there, just as in its training.
- While an agent trains by playing itself, the average score only counts the matches against its older versions, so with fewer than 4 copies there is none. Above 0 means that it beats them. They get better too, so this score can fall while the agent gets better.
- Training also saves all its numbers, for `doom-basic` in `runs/doom-basic/log-from-0/progress.csv`.
- `record.py` saves a clip in `runs/`, named after the number of steps. A new one with the same number replaces it, unless you add for example `--out best.gif`. Add `--seconds 20` for a longer one. In the Doom matches it leaves out the first 2 seconds, when everybody arrives in a bright flash.
- `watch.py` shows any game in a window, as fast as a person would play it. Only Pokémon runs ten times as fast, because the agent just presses a button every 0.4 seconds there. And in Surround you always see 6 moves a second. `record.py` does the same, but with Pokémon twenty times as fast.
- The clips on these pages are picked: they show the liveliest seconds of a few tries or matches. Most of the time, less happens.

## Testing the words

What do the words of a team mean, and does anybody listen?

```bash
python words.py doom-crew-talk
```

This tests your own team if you have trained one, and otherwise the one that comes with the project. It watches the first 500 steps of 4 matches. For every word, it prints how often players say it, where they see a rival then, or in Pong the ball, and what their teammate presses right after hearing it. Words that are said less than 0.5% of the time are left out.

In `doom-crew-talk` the gunner sees nothing but the word. So if it does different things after different words, it listens. In Pong that proves nothing, because players also see the ball themselves.

It also prints how much a word tells: 0% is nothing, like random words, and 100% is everything. And it saves `words.png` in `runs/`, with one tile for every word. A tile is light where the speaker's screen is lighter than usual when they say that word, and dark where it is darker. The differences are drawn six times stronger than they are.

Does it matter in a match what they hear?

```bash
python versus.py doom-crew-talk
```

Here the team also plays against itself, with the other side misled. Both sides are equally good and hear equally much, but only one of them hears the truth. If that side wins more often, the team uses what it hears. That does not show yet that talking helps, because false words may only have hurt the other side. `versus.py` plays 8 matches at a time, so run it a few times and add them up. Muting the other side would be simpler, but [shows less](results.md#why-the-other-side-is-misled-and-not-muted).

Is a team that talks better than one that does not? For that, train `doom-crew-talk` and `doom-crew` for equally long. Then `versus.py` also lets your two teams play each other. But even two trainings of the same game can turn out very differently. So repeat this several times, each time in a new folder: add for example `--runs runs-2` to every command.
