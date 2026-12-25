# The experiments

Can teammates help each other by talking, in [2v2 Doom](rules.md#2v2-doom)? [Back to the front page](../README.md).

All teams train for 300,000 steps, which takes about 17 minutes each on a 4-core machine. That is short: with more training, everything here could change. Three teams of each kind were trained from nothing. Each of them plays red in half of its matches and blue in the other half.

## The same team, with and without talking

Each team played 64 matches against itself, with one side muted. Both sides are equally good, so the talking is the only difference:

| Against itself, but muted | Won, drawn, lost | Won by each team |
|---|:-:|:-:|
| Pings when it likes | 104, 0, 88 | 38, 34, 32 |
| Pings all the time | 108, 7, 77 | 38, 41, 29 |
| Says words | 94, 5, 93 | 27, 36, 31 |

So pings seem to help a little, at least when a team never misses one. For "pings all the time", the test presses the button for the same teams with every step. If that made no difference, a result as uneven as 108 to 77 would come up about 1 time in 37. The other two rows are too close to tell.

**Do they listen?** To pings, yes. To words, hardly. The test swaps what players hear for something from another moment, and counts how often they would then choose different buttons. For the three teams that ping, that is 10.9%, 9.1% and 10.6%. The silent teams never hear anything, but any change in a picture matters a bit, so they react to the same pictures 3.7%, 2.9% and 2.9% of the time. For the teams that say words it is 4.7%, 3.9% and 4.9%, against 3.7%, 2.7% and 2.8%.

**When do they ping?** 53%, 45% and 52% of the time, whether they see a rival or not.

**Do the words mean anything?** Hardly. Take 4,000 moments per team, and look at which word a player says and where they see a rival: on the left, in the middle, on the right or nowhere. Knowing the word tells you less than 1% of what there is to know about that. [`listen.py`](rules.md#testing-the-words) draws it as a picture, here for the team that comes with the project. Each tile shows what is lighter or darker than usual on the screen when a player says that word. The differences are drawn six times stronger than they are, so even the clearest patches are faint in the game:

<p align="center">
<img src="words.png" width="560" alt="Eight grey tiles, one for staying quiet and one for each word, with a few light and dark patches">
</p>

## Against teams that never talk

Does a team become better if it trains with pings or words? Each team also played each of the three silent teams (`doom-2v2`) 24 times:

| Against the silent teams | Won, drawn, lost | Won by each team |
|---|:-:|:-:|
| Is told where rivals are | 126, 2, 88 | 54, 29, 43 |
| Pings rivals | 112, 2, 102 | 40, 39, 33 |
| Says words | 69, 2, 145 | 22, 26, 21 |

- **Pings:** no clear difference.
- **Words:** clearly worse, all three teams. Probably because they have more to learn: with every step they also choose one of eight things to say, and that choice goes into the same training as the buttons.
- **Told:** in `doom-2v2-told`, the game itself always tells every player which way the nearest rival is. No teammate could tell them that much. It seems to help, but one of the three teams still lost more than it won.

## A bug that spoiled the first results

There were earlier tests, without the marker for the teammate and with fewer teams. Their numbers are not here, because a bug got in the way. On a busy computer, one of the four Doom programs in a match could put players on the wrong team while they joined. Then a hit counted in one program and not in another, and the four programs drifted apart. Training always keeps the computer busy, so it happened in up to half of the matches.

What gave it away was a clip in which Doom itself wrote "out of sync" at the top of the screen. Now the teams are announced after everybody has joined, and training prints a warning if the four programs ever count different kills.
