# The experiments

Can teammates help each other by talking? Everything here is about [2v2 Doom](rules.md#2v2-doom), except the part about [2v2 Pong](#2v2-pong). [Back to the front page](../README.md).

All 2v2 Doom teams train for 300,000 steps, which takes about 17 minutes each on a 4-core machine. That is short: with more training, everything here could change. Three teams of each kind were trained from nothing. Each of them plays red in half of its matches and blue in the other half.

## Do the words mean anything?

Not by themselves. In the first experiment, nobody earned anything for speaking clearly, and the words stayed random. Knowing the word told almost nothing about where the speaker saw a rival: on the left, in the middle, on the right or nowhere.

So these teams now earn a [bonus](rules.md#the-2v2-games) for clear words while they train. How large it has to be took a few tries:

| Bonus | A word tells |
|---|:-:|
| none | 1%, 0% and 0% |
| 0.1 | 45%, 28% and 36% |
| 0.3 | 61%, 61% and 56% |

100% would mean that you always know it from the word alone. The numbers are for the three teams of each kind. A bonus of 0.01 did nothing.

This is what players see when they say each word. Each tile shows what is lighter or darker than usual on the screen then, drawn six times stronger than it is. Without a bonus:

<p align="center">
<img src="words-random.png" width="560" alt="Eight grey tiles, one for staying quiet and one for each word, with only faint light and dark patches">
</p>

With a bonus of 0.3. The white patches are rivals:

<p align="center">
<img src="words-clear.png" width="560" alt="Eight tiles. Quiet and 6 have a white patch in the middle, 2 on the left and 3 on the right. The other four are grey">
</p>

This is the team on the [front page](../README.md). [`listen.py`](rules.md#testing-the-words) draws such a picture for any team, and prints a small dictionary.

## The same team, with and without talking

Each team played 64 matches against itself, with one side muted. Both sides are equally good, so the talking is the only difference:

| Against itself, but muted | Won, drawn, lost | Won by each team |
|---|:-:|:-:|
| Pings when it likes | 104, 0, 88 | 38, 34, 32 |
| Pings all the time | 108, 7, 77 | 38, 41, 29 |
| Says words, no bonus | 94, 5, 93 | 27, 36, 31 |
| Says words, bonus 0.1 | 93, 16, 83 | 29, 27, 37 |
| Says words, bonus 0.3 | 99, 18, 75 | 33, 34, 32 |

- **Pings** seem to help a little, at least when a team never misses one. For "pings all the time", the test presses the button for the same teams with every step. If that made no difference, a result as uneven as 108 to 77 would come up about 1 time in 37.
- **Words** that mean something may help a little too, but that is not certain. With a bonus of 0.1 it is too close to tell. With 0.3, a result this uneven would come up by luck about 1 time in 12. With random words there was no difference: 94 won, 93 lost.

**Do they listen?** To pings, yes. To words, only a little. The test swaps what players hear for something from another moment, and counts how often they would then choose different buttons:

| | They choose differently | The silent teams, for comparison |
|---|:-:|:-:|
| Pings | 10.9%, 9.1% and 10.6% | 3.7%, 2.9% and 2.9% |
| Words, no bonus | 4.7%, 3.9% and 4.9% | 3.6%, 2.7% and 2.8% |
| Words, bonus 0.1 | 7.9%, 3.4% and 5.1% | 3.0%, 2.8% and 2.8% |
| Words, bonus 0.3 | 5.2%, 4.9% and 4.6% | 3.1%, 3.0% and 2.8% |

The silent teams never hear anything, but any change in a picture matters a bit to a trained agent.

**When do they ping?** 53%, 45% and 52% of the time, whether they see a rival or not.

## Against teams that never talk

Does a team become better if it trains with pings or words? Each team also played each of the three silent teams (`doom-2v2`) 24 times:

| Against the silent teams | Won, drawn, lost | Won by each team |
|---|:-:|:-:|
| Is told where rivals are | 126, 2, 88 | 54, 29, 43 |
| Pings rivals | 112, 2, 102 | 40, 39, 33 |
| Says words, no bonus | 69, 2, 145 | 22, 26, 21 |
| Says words, bonus 0.1 | 78, 5, 133 | 17, 22, 39 |
| Says words, bonus 0.3 | 25, 2, 189 | 16, 8, 1 |

- **Pings:** no clear difference.
- **Words:** worse, with and without a bonus. Probably because these teams have more to learn: with every step they also choose one of eight things to say, and that choice goes into the same training as the buttons. With a bonus of 0.1 it is about the same as without one, but the three teams are very different: one of them won more than it lost. With 0.3 it is much worse.
- **Told:** in `doom-2v2-told`, the game itself always tells every player which way the nearest rival is. No teammate could tell them that much. It seems to help, but one of the three teams still lost more than it won.

## How sure is this?

The matches with one side muted are a fair test, because a team plays against itself.

Matches between different teams tell much less, because the same training can turn out very differently each time. In a later experiment, six teams were trained in exactly the same way. The best of them won 59% of its matches against the silent teams, and the worst only 6%. Here it is just three teams of each kind. So smaller differences against the silent teams can be luck.

## 2v2 Pong

In `pong-2v2-talk`, each teammate only sees one half of the court, and the bonus is about where the ball is. One team of each kind was trained for a million steps, and played 24 matches against random buttons:

| Team | A word tells | Won, drawn, lost |
|---|:-:|:-:|
| Says words, bonus 0.1 | 1% | 15, 0, 9 |
| Says words, bonus 0.3 | 62% | 7, 0, 17 |

With the usual bonus, the team plays a little better than random buttons, but its words mean nothing. With three times as much, its words are clear, but it plays worse than random buttons. It is only one training each, so luck plays a part.

In `pong-2v2`, everybody sees the whole court and nobody talks. That team won all 16 of its matches.

## A bug that spoiled the first results

There were earlier tests, without the marker for the teammate and with fewer teams. Their numbers are not here, because a bug got in the way. On a busy computer, one of the four Doom programs in a match could put players on the wrong team while they joined. Then a hit counted in one program and not in another, and the four programs drifted apart. Training always keeps the computer busy, so it happened in up to half of the matches.

What gave it away was a clip in which Doom itself wrote "out of sync" at the top of the screen. Now the teams are announced after everybody has joined, and training prints a warning if the four programs ever count different kills.
