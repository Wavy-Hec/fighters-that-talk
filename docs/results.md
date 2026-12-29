# The experiments

[Back to the front page](../README.md)

Can teammates help each other by talking, if nobody tells them what a word means? To find out, talking teams and ping teams played silent teams. Talking teams say words, ping teams point at rivals, and silent teams never say anything.

- **In [2v2 Pong](rules.md#2v2-pong), yes.** All four talking teams won most of their matches against silent teams, 75% in total.
- **In [2v2 Doom](rules.md#2v2-doom), pings help a little, and words don't yet.** Teams with pings won 57% of their matches against themselves without pings. Against silent teams, they won 58%, and teams with words 36%. Both can still be luck. More about [pings](#why-pings-help-in-doom-and-why-not-more) and [words](#words-that-show-up-like-a-ping).

## How it was tested

In Pong, one teammate sees only the top half of the court, the other only the bottom half. Words are about where the ball is.

In Doom, players see only what is in front of them. Words are about where the speaker sees a rival: left, middle, right or nowhere. A ping shows the teammate on which side of them the rival is.

There were two tests:

- **Against silent teams:** who is better? Every talking and every ping team played every silent team.
- **Against itself:** does a team use what it hears? Of a ping team, one side saw no pings, just as in training. So if it loses, pings help. Of a talking team, one side was [misled](rules.md#testing-the-words): its players heard words from another match instead of their teammate's. If the misled side loses, that does not show yet that talking helps, because false words may only have hurt it.

| | Pong | Doom |
|---|:-:|:-:|
| Teams | 4 talking, 4 silent | 4 talking, 6 ping, 6 silent |
| Training per team | 1,000,000 steps | 300,000 steps |
| Matches per pair, half on each side | 32 | 8 |

A step is one choice of what to press.

## Results

| | Won against silent teams | Range | Won against itself |
|---|:-:|:-:|:-:|
| Pong, words | 75% (383 of 512) | 60% to 90% | 106 of 128 |
| Doom, pings | 58% (165 of 288) | 37% to 79% | 216 of 384 |
| Doom, words | 36% (69 of 192) | 19% to 54% | 15 of 32 |

The range is where the share would probably be with many more teams. If it includes 50%, nobody can say yet who is better. In the percentages, a draw counts as half a win.

The last column counts the wins of the side with the real words or with pings. For Doom pings, its range is 53% to 60%. So the Pong teams use the words they hear, and the Doom teams their pings. With words in Doom, nobody can say yet.

In Doom, only talking teams have a grey marker at the top of their picture. It shows which way their teammate looks. So a difference can come from the words, the marker or both.

## How sure it is

The same training turns out very differently each time. In an older test, six ping teams were trained in the same way, and each played 144 matches against silent teams. One won 99 of them, another only 41. So the number of teams matters more than the number of matches.

For experts: the range is a 95% interval from a model with random effects for both teams. Where teams play against themselves, it is a t-interval over the teams.

### Why one side is misled, not muted

Hearing nothing can confuse a team that is used to words. Older talking teams in Doom won 306 and lost 256 matches against their muted selves, which looked as if talking helped. Against their misled selves, they won 269 and lost 295.

## Why pings help in Doom, and why not more

At first there was no sign that they help. A ping was a small white block in the strip at the top of the picture. It had seven places for seven directions, and it was only there while the teammate held the button. Agents had to learn what it means, and hardly did. Six teams won only 46% of their matches against silent teams, and lessons in following pings made it worse. [An older version of this page](https://github.com/Wavy-Hec/fighters-that-talk/blob/054fb02/docs/results.md#why-does-talking-not-help-in-doom) has the numbers.

Now a ping is a white block at the edge of the view, on the side where the rival is, and it stays for 3 seconds. Rivals are painted white too, and agents learn to turn to them, because that is how they get points. So nobody has to learn what a ping means: silent teams that had never seen such a block turned towards it about 9 out of 10 times.

So a first test needed no training at all. Each of the six silent teams played against itself, and only one side saw blocks. In the first two rows, the game pinged every rival that a player saw:

| What the block shows | Won by that side | Range |
|---|:-:|:-:|
| The rival their teammate sees | 61% (233 of 384) | 52% to 71% |
| A rival from another match | 50% (191 of 384) | 45% to 56% |
| The nearest rival, even if nobody sees them | 86% (164 of 192) | 78% to 94% |

- **The second row** is there because turning more often might already help. But it won only half of the matches.
- **The last row** shows what perfect directions are worth. No teammate can tell that much. When a player sees nobody, there is no ping 38% of the time: their teammate has seen nobody for 3 seconds, or the rival they saw died. And when a block shows, a crate is in between 84% of the time, so turning alone does not show the rival.

**Why nobody sees pings in training:** two teams saw them while they trained, and hardly learned to follow them. After 300,000 steps, they turned towards a block only 58% of the time and away from it 20%. The likely reason is that most pinged rivals are behind a crate, so turning seldom led to points. So now, players learn to fight like a silent team and practise when to ping. They see pings only after their training, as in the tests above.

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

Three teams pinged 53%, 45% and 52% of the time, whether the player saw a rival or not. With [lessons in when to ping](rules.md#the-2v2-games), it was 70% to 86% when they saw one and 10% to 16% when they did not.

### Words said too little in Doom

"On the left" says little if you do not know which way the speaker is looking. So the teammate knew that there was a rival, but not where.

A test used 12,094 moments from real matches in which only the speaker saw the rival. A small learning program guessed which way the rival was:

| What the teammate knows | Off by, on average |
|---|:-:|
| Where the speaker is | 41 degrees |
| The same, plus a word that is always right | 41 degrees |
| Where the speaker is and which way they look | 20 degrees |
| Both, plus a word that is always right | 19 degrees |
| One of seven directions, as in the first version of pings | 13 degrees |

That is why talking teams now have the grey marker. But there is no sign yet that the words make a difference in a match: against their misled selves, these teams won only 15 of 32.

### Words that show up like a ping

The white block works for pings, so words got a try with it too. The six silent teams learned only to speak, and their words told how far away the rival was: nearby, further away or far away. The game noted for every word how often the speaker saw a rival, and how far away. If it was more than half of the time, the teammate saw a block on the side where the rival should be, as long as the word was said.

Then each of them played against itself, and the other side stayed quiet:

| Who picks the words | Won by the side with words | Range |
|---|:-:|:-:|
| The players | 103 of 208, then stopped | |
| The game, and always the right one | 54% (204 of 384) | 46% to 62% |

- **The players repeated each other.** To them, a white block looks like a rival. So when they saw one, they said a word for a rival about half of the time, even if nobody was there. One word became a rumour. That is why this test was stopped early.
- **A word is less exact than a ping.** It only says "in front of me, about this far away". Even with the right words, there was no rival where one in ten blocks pointed. With pings, there almost always was.

If words cannot do more than this at their best, training new teams for them is not worth it. So this version is not in the project.

### Players got points for what others did

In Doom, each player got points for what all four players did, so they could not tell what they did well themselves. And damage they took cost points. When that counted as much as the damage they did, some teams learned to walk backwards and hide. Now each player learns only from the damage they do.

After 300,000 steps, the six silent teams won 139 of 144 matches against three older silent teams with equally long training, and 117 of 144 against older ones with a million steps.

[Boxing against each other](rules.md#one-against-one) had the same problem. When punches they took cost points, both boxers stayed away from each other: after 1,200,000 steps, they made only 3 points together in a whole match. Now that only the punches they land count, it was 161 after 250,000 steps.
