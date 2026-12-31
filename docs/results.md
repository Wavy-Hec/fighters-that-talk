# Experiments

[Front page](../README.md)

Do teammates win more when they can talk? To test it, teams that say words or ping rivals played silent teams, which do neither.

| | Won against silent teams | Range | Won against itself |
|---|:-:|:-:|:-:|
| 2v2 Pong, words | 75% (383 of 512) | 60% to 90% | 106 of 128 |
| Two in one fighter, words | 68% (344 of 512) | 61% to 76% | 126 of 128 |
| 2v2 Doom, pings | 58% (165 of 288) | 37% to 79% | 216 of 384 |
| 2v2 Doom, words | 36% (69 of 192) | 19% to 54% | 15 of 32 |

Words help in 2v2 Pong and when two players share one Doom fighter. In 2v2 Doom, pings help a little. There is no sign that words do, so that version was taken out.

In the percentages, a draw counts as half a win. The range is where the percentage would probably be with many more teams. If it includes 50%, the test does not show who is better.

"Won against itself" tests whether a team uses its words or pings. The same team plays both sides, but only one side gets the words or pings of its own teammates. On the other side, a talking team is [misled](rules.md#testing-the-words): its players hear words that are meant for another match. A ping team sees no pings there, as in training. The table counts the wins of the first side. For pings, that is 57% with a range of 53% to 60%, so they do help.

## Setup

In 2v2 Pong, one teammate sees the top half of the court and the other the bottom half. When two players share one Doom fighter, the lookout sees and walks, and the gunner turns and shoots but sees nothing. In 2v2 Doom, all four have a fighter of their own and see what is in front of it.

Talking teams get [lessons](rules.md#the-2v2-games): the code looks up where a player sees the ball or a rival and teaches them to say it. Which word means what depends on the team.

| | 2v2 Pong | Two in one fighter | 2v2 Doom |
|---|:-:|:-:|:-:|
| Talking teams | 4 | 4 | 4 |
| Ping teams | | | 6 |
| Silent teams | 4 | 4 | 6 |
| Steps of training | 1,000,000 | 1,000,000 | 300,000 |
| Matches between two teams | 32 | 32 | 8 |

Every team was trained from zero. Every talking or ping team played every silent one, half of the matches on each side.

The same training turns out very differently each time. In an older test, one of six ping teams won 99 of 144 matches against silent teams, and another one 41. So the number of teams matters more than the number of matches, and the ranges take that into account. They are 95% intervals from a model with random effects for both teams, or t-intervals where teams play themselves.

### Why the other side is misled and not muted

Hearing nothing can confuse a team that is used to words. Older talking teams in Doom won 306 and lost 256 matches against their muted selves, which looked as if talking helped. Against their misled selves, they won 269 and lost 295. But wrong words can hurt, so beating a misled side does not prove that talking helps. That is what the silent teams are for.

## Two in one fighter

Words probably work here because both players look the same way: when the gunner hears "on the left", it can turn there. It also sees nothing else, which is a good reason to listen. This is a guess, since the arena, the lessons and the length of training were different from 2v2 Doom, too. In research, such a pair is called speaker and listener ([Lowe et al. 2017](https://arxiv.org/abs/1706.02275)).

The page about the included agents has [the words of one team](../agents/README.md#what-the-words-mean) and what its gunner does when it hears them.

Two things changed after the first trials. The arena became smaller, because two fighters hardly ever met in the one for four. And each place now has a word of its own in the lessons. Before, one word for "there is a rival" was as good as three for left, middle and right, and a trial team stopped at that.

## Pings in 2v2 Doom

There was no sign that the first version of pings helped. A ping was a small white block in the strip at the top of the picture, with seven places for seven directions, and it was gone as soon as the teammate let go of the button. Six teams won 46% of their matches against silent teams. Teams with lessons in following pings [won even fewer](https://github.com/Wavy-Hec/fighters-that-talk/blob/054fb02/docs/results.md#why-does-talking-not-help-in-doom).

Now a ping is a white block at the edge of the view, on the side where the rival is, and it stays for 3 seconds. Rivals are painted white as well, and agents learn to turn to them to earn points. Silent teams that had never seen such a block turned towards it about 9 times out of 10.

So pings could be tested without any training. Each of the six silent teams played itself, and only one side saw blocks:

| What the block shows | Won by that side | Range |
|---|:-:|:-:|
| The rival their teammate sees | 61% (233 of 384) | 52% to 71% |
| A rival from another match | 50% (191 of 384) | 45% to 56% |
| The nearest rival, even if nobody sees them | 86% (164 of 192) | 78% to 94% |

The second row shows that turning more often is not what helps. The third is what perfect directions would be worth. Pings give less: in 38% of the moments in which a player sees nobody, there is no ping either, because their teammate has not seen anybody for 3 seconds or the rival has died. And 84% of the time, a crate stands between the player and the pinged rival.

While a team trains, its players do not see the pings. Two teams that did see them hardly learned to follow them. After 300,000 steps, they turned towards a block 58% of the time and away from it 20%, probably because turning to a rival behind a crate seldom earns points.

## Words in 2v2 Doom

"On the left" does not say where to look if you don't know which way the speaker is looking. To measure this, a small learning program had to guess where a rival was that only the speaker saw, in 12,094 moments from real matches:

| What the teammate knows | Off by, on average |
|---|:-:|
| Where the speaker is | 41 degrees |
| The same, plus a word that is always right | 41 degrees |
| Where the speaker is and which way they look | 20 degrees |
| Both, plus a word that is always right | 19 degrees |
| One of seven directions, as in the first version of pings | 13 degrees |

That is why the talking teams in the results also had a marker that shows which way their teammate looks. There was still no sign that words help: against their misled selves, they won 15 of 32 matches. The silent teams did not have this marker, so the 36% is not a test of the words alone.

Showing words like pings did not work either. Six silent teams learned to say how far away a rival was, and as long as a word was said, a white block showed on which side of the teammate that rival should be. Each team then played itself, and the other side stayed quiet:

| Who picks the words | Won by the side with words | Range |
|---|:-:|:-:|
| The players | 103 of 208, then stopped | |
| The game, always the right one | 54% (204 of 384) | 46% to 62% |

The first test was stopped because players took the block for a rival: with nobody in view, they still repeated the word about half of the time. Even with the right words, one block in ten pointed to a place without a rival: a word only says "in front of me, about this far away".

## Learning to talk

In 2v2 Doom, points alone did not give the words a meaning. Bonus points for clear words did, but those teams did not win clearly more, and with three times the bonus they lost 189 of 216 matches against silent teams. Now points only teach what to press, and lessons teach what to say.

This is how much a word tells about where the speaker sees the ball or the rival, for each team. 0% is nothing and 100% is everything:

| | A word tells |
|---|:-:|
| 2v2 Doom, points alone | 1%, 0%, 0% |
| 2v2 Doom, bonus points | 45%, 28%, 36% |
| 2v2 Doom, first lessons | 26% to 49% (9 teams), and 65% for one after 1,000,000 steps |
| 2v2 Pong, first lessons | 68%, 58%, 68%, 51% |
| Two in one fighter, one word for each place | 67%, 68%, 68%, 66% |

It is the mutual information of the word and the place, divided by the entropy of the place.

Pings need lessons, too. Without them, three teams pinged 53%, 45% and 52% of the time, whether they saw a rival or not. With them, it was 70% to 86% with a rival in view and 10% to 16% without.

## Learning to fight

Each player in 2v2 Doom used to get points for what all four players did, and damage they took cost points. Some teams learned to walk backwards and hide. Now players learn only from the damage they do themselves. After 300,000 steps, the six silent teams won 139 of 144 matches against three older ones with the same length of training, and 117 of 144 against older ones with a million steps.

[Boxing](rules.md#one-against-one) had the same problem. After 1,200,000 steps, the two boxers made only 3 points together in a whole match. With points only for the punches they land, it was 161 after 250,000 steps.

In [Pokémon](rules.md#pokémon-red), three rules went wrong before the agent won the second badge. Each row is one training:

| Rule | What the agent did |
|---|---|
| Only steps closer than ever before pay | It never learned the way back after a lost fight. After 5,000,000 steps, all of 12 whole games ended on the wrong road out of Pewter City. |
| Wild Pokémon pay nothing | It ran away from 59 of 61. After 1,000,000 steps, 5 of 10 games ended in front of Brock, at level 6 or 7. |
| A lost fight takes points away | As soon as its Pokémon had fainted, it stopped pressing A and B, so the fight never ended. After 1,000,000 steps, 8 of 10 games stopped like that. |
| Steps back cost points, losing does not, and every beaten Pokémon pays | After 2,000,000 steps, it won both badges in 31 of 32 games. These are the [rules](rules.md#pokémon-red) now. |

An [older version of this page](https://github.com/Wavy-Hec/fighters-that-talk/blob/c764782/docs/results.md) has more of the earlier tests.
