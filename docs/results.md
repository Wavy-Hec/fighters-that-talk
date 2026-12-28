# The experiments

[Back to the front page](../README.md)

Can teammates help each other by talking, if nobody tells them what a word means? To find out, talking teams and ping teams played silent teams. Talking teams say words, ping teams point at rivals, and silent teams never say anything.

- **In [2v2 Pong](rules.md#2v2-pong), yes.** All four talking teams won most of their matches against silent teams, 75% in total.
- **In [2v2 Doom](rules.md#2v2-doom):** not yet. Teams with pings won 46% of their matches against silent teams, and teams with words 36%. That can still be luck. [More about why](#why-does-talking-not-help-in-doom)

## How it was tested

In Pong, one teammate sees only the top half of the court, the other only the bottom half. Words are about where the ball is.

In Doom, players see only what is in front of them. Words are about where the speaker sees a rival: left, middle, right or nowhere. A ping shows which way the rival is from where the teammate stands.

There were two tests:

- **Against silent teams:** who is better? Every talking and every ping team played every silent team.
- **Against itself, but [misled](rules.md#testing-the-words):** does a team use what it hears? The players on one side heard words or pings from another match instead of their teammate's. If the side with the truth wins clearly more than half, the team uses what it hears. That does not show that talking helps: the misled side may lose only because false words hurt it.

| | Pong | Doom |
|---|:-:|:-:|
| Teams | 4 talking, 4 silent | 4 talking, 6 ping, 6 silent |
| Training per team | 1,000,000 steps | 300,000 steps |
| Matches per pair, half on each side | 32 | 8 |

A step is one choice of what to press.

## Results

| | Won against silent teams | Range | Won with the truth |
|---|:-:|:-:|:-:|
| Pong, words | 75% (383 of 512) | 60% to 90% | 106 of 128 |
| Doom, pings | 46% (129 of 288) | 21% to 71% | 29 of 48 |
| Doom, words | 36% (69 of 192) | 19% to 54% | 15 of 32 |

The range is where the share would probably be with many more teams. If it includes 50%, nobody can say yet who is better. In the percentages, a draw counts as half a win.

The last column shows that the Pong teams use what they hear. In Doom, nobody can say yet.

In Doom, only talking teams have a grey marker at the top of their picture. It shows which way their teammate looks. So a difference can come from the words, the marker or both.

## How sure it is

The same training turns out very differently each time. So the number of teams matters more than the number of matches.

An older test showed how easy it is to be fooled. Three ping teams won 122 and lost 91 matches against three silent teams. With three more of each kind, trained in the same way, it was only 462 of 864.

For experts: the range is a 95% interval from a model with random effects for both teams.

### Why one side is misled, not muted

Hearing nothing can confuse a team that is used to words. Older talking teams in Doom won 306 and lost 256 matches against their muted selves, which looked as if talking helped. Against their misled selves, they won 269 and lost 295.

## Why does talking not help in Doom?

Not because pings are worthless. Scripted players follow fixed rules, and go where a ping points. They won 42 of 56 matches against the same players without pings.

But the agents make little use of them. When a player sees nobody, a ping comes only about a third of the time, because their teammate often sees nobody either. And when it comes from the side, the player turns the right way only about half of the time, and the wrong way more than a quarter of the time.

Even always knowing where the nearest rival is helped less than you would think. In older tests, three teams that [the game itself told this](rules.md#2v2-doom) won 126 of 216 matches against silent teams, and one of the three lost more than it won.

So some teams also got lessons in following pings, on top of the [lessons in when to ping](rules.md#the-2v2-games). That did not help. They won even fewer matches, though with so few teams that can be luck, too:

| Players practised | Won against silent teams |
|---|:-:|
| only when to ping (6 teams) | 46% |
| also which way to turn (3 teams) | 22% |
| also to turn and to walk there (2 teams) | 27% |

- **They did learn it.** About 9 out of 10 of their turns went the right way. But it hardly helped them: against their misled selves, these five teams won only 22 of 40 matches.
- **The first version taught them to turn, and they turned all the time.** Silent teams choose not to turn about a quarter of the time. These teams almost never did, so they could hardly aim. The versions in the table no longer have this mistake.
- **Learning to fight first did not help either.** Four silent teams were trained further, each in two ways: without pings as before, and with pings and these lessons. The versions with pings won only 22 of 88 matches against the versions without.

So there are no such lessons in the project. Players learn from their points what to do with a ping or a word.

## What was changed, and why

The Doom teams in the results trained after all these changes. The older tests are on [a longer page](https://github.com/Wavy-Hec/fighters-that-talk/blob/c764782/docs/results.md).

### Words meant nothing

Players learn from points, but points alone never made their words clear. Bonus points for clear words did, but the teams did not get better. With three times the bonus, they lost 189 of 216 matches against silent teams.

Now points teach only what to press, and [speaking lessons](rules.md#the-2v2-games) teach what to say: words become more likely if they tell where the speaker sees a rival or the ball. Which word means what is still up to each team.

At 100%, the word alone would always tell where the speaker sees the rival or the ball:

| | How much a word tells, per team |
|---|:-:|
| Doom, points alone | 1%, 0%, 0% |
| Doom, bonus points | 45%, 28%, 36% |
| Doom, speaking lessons | 26% to 41% (6 teams) |
| Doom, after all changes | 65% (after 1,000,000 steps), 49%, 46%, 45% |
| Pong, speaking lessons | 68%, 58%, 68%, 51% |

This is what players in the [included talking team](../agents/README.md#what-the-words-mean) see when they say each word. Each tile shows what is lighter or darker than usual on the screen then. The white patches left of the gun at `3`, right of it at `4` and in the middle at `6` are rivals. `1` is white because players say it in the bright flash when they appear.

<p align="center">
<img src="words-clear.png" width="560" alt="Eight tiles. The tile of 3 has a white patch left of the gun, 4 right of it and 6 in the middle. The tile of 1 is almost all white, and the ones that are never used are plain grey">
</p>

### Pings came at random

Three teams pinged 53%, 45% and 52% of the time, whether the player saw a rival or not. With lessons in pinging, it was 70% to 86% when they saw one and 10% to 16% when they did not.

### Words said too little in Doom

"On the left" says little if you do not know which way the speaker is looking. So the teammate knew that there was a rival, but not where.

A test used 12,094 moments from real matches in which only the speaker saw the rival. A small learning program guessed which way the rival was:

| What the teammate knows | Off by, on average |
|---|:-:|
| Where the speaker is | 41 degrees |
| The same, plus a word that is always right | 41 degrees |
| Where the speaker is and which way they look | 20 degrees |
| Both, plus a word that is always right | 19 degrees |
| A ping | 13 degrees |

That is why talking teams now have the grey marker. But there is no sign yet that the words make a difference in a match: with the truth, these teams won only 15 of 32.

### Players got points for what others did

In Doom, each player got points for what all four players did, so they could not tell what they did well themselves. And damage they took cost points. When that counted as much as the damage they did, some teams learned to walk backwards and hide. Now each player learns only from the damage they do.

After 300,000 steps, the six silent teams won 139 of 144 matches against three older silent teams with equally long training, and 117 of 144 against older ones with a million steps.

[Boxing against each other](rules.md#boxing-and-pong-one-against-one) had the same problem. When punches they took cost points, both boxers stayed away from each other: after 1,200,000 steps, they made only 3 points together in a whole match. Now that only the punches they land count, it was 161 after 250,000 steps.
