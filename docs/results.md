# The experiments

Can teammates help each other by talking? In [2v2 Pong](#2v2-pong) they can. In 2v2 Doom, pings probably help after a million steps, but words don't yet. Everything here is about [2v2 Doom](rules.md#2v2-doom), except the part about [2v2 Pong](#2v2-pong). [Back to the front page](../README.md).

Unless it says otherwise, all teams train for 300,000 steps, which takes about 17 minutes each on a 4-core machine. That is short: with more training, much of this could change. Three teams of each kind were trained from nothing, and six with speaking lessons. Each of them plays red in half of its matches and blue in the other half.

## Do the words mean anything?

Not by themselves. Points alone never taught anybody to speak clearly, and the words stayed random. Knowing the word told almost nothing about where the speaker saw a rival: on the left, in the middle, on the right or nowhere. Two things changed that:

- **A bonus:** while the teams trained, clear words earned extra points.
- **Speaking lessons:** after every 128 steps, the agent goes through everything it just saw once more, and only practises its words. This is [the rule now](rules.md#the-2v2-games).

| | A word tells |
|---|:-:|
| No help | 1%, 0%, 0% |
| Bonus | 45%, 28%, 36% |
| Speaking lessons | 37%, 26%, 32%, 39%, 41%, 34% |
| Speaking lessons, a million steps | 33%, 40%, 30% |

100% would mean that you always know it from the word alone. Each number is one team. The teams in the last row are the first three from the row above, after more training. These numbers can be off by several points: two longer tests of the team on the front page gave 32% instead of 40%.

This is what players see when they say each word. Each tile shows what is lighter or darker than usual on the screen then, drawn six times stronger than it is. Without any help:

<p align="center">
<img src="words-random.png" width="560" alt="Eight grey tiles, one for staying quiet and one for each word, with only faint light and dark patches">
</p>

With speaking lessons, after a million steps. The large white patches are rivals, and the small blocks at the top are words that this player hears:

<p align="center">
<img src="words-clear.png" width="560" alt="Eight tiles. Word 5 has a white patch on the right, and word 7 one in the middle. The others are grey">
</p>

This is the team on the [front page](../README.md). It is quiet most of the time and uses only two of its seven words. [`listen.py`](rules.md#testing-the-words) draws such a picture for any team, and prints a small dictionary.

## Do they use what they hear?

Each team played 64 matches against itself (the told teams 8), with one side misled: those players heard what was meant for the same players in another match. Both sides are equally good and hear equally much, but only one of them hears the truth. This is how often that side won:

| The side with the truth | Won | Drawn | Lost |
|---|:-:|:-:|:-:|
| Words, speaking lessons | 167 | 8 | 209 |
| The same, a million steps | 102 | 4 | 86 |
| Pings, no lessons | 107 | 1 | 84 |
| Pings all the time, no lessons | 123 | 1 | 68 |
| Pings, lessons | 112 | 7 | 73 |
| The same, a million steps | 115 | 2 | 75 |
| Told by the game | 24 | 0 | 0 |

If the side with the truth wins more often, the team relies on what it hears. That does not mean that it is better off than a team that never talks, because false words may hurt more than true ones help. That comparison is [further down](#against-teams-that-never-talk).

- **Words** don't help in 2v2 Doom yet. The players react to them, as you can see below, but that does not win them matches. Probably a word like "there is a rival in front of me" says too little to a teammate who can't see which way the speaker is looking. After 300,000 steps, the side with the truth even lost more often than it won. By luck alone, that would come up about 1 time in 29, and almost all of it comes from two of the six teams. After a million steps, it won a little more often, but that can be luck.
- **Pings** show the teammate which way the rival is from where *they* stand, so they can turn there right away. Without lessons, the truth won 107 to 84, but the whole lead came from one of the three teams. When the test pressed the ping button for both sides with every step, it was 123 to 68. So the pings were useful, but the teams did not send them when it mattered. That is why they get [lessons](rules.md#the-2v2-games) now, which teach them when to ping. With those, the truth won more often in all three teams, after 300,000 steps and after a million.
- **Told:** in `doom-2v2-told`, the game itself always tells every player which way the nearest rival is. No teammate could know that much. These teams rely on it so much that they won every match. So this test does notice when a team uses what it hears.

In [2v2 Pong](#2v2-pong), the misled side loses most of its matches, too.

### Why not just mute one side?

That was the first test, and it gave the wrong idea. Against their muted selves, the teams with speaking lessons won 306 matches and lost 256, so talking seemed to help. Together with all earlier versions it was 691 to 558, and by luck alone, that would come up only about 1 time in 5,400. But muted players hear nothing at all, and that can confuse a team that is used to words. Against their misled selves, the same teams won 269 matches and lost 295. So a win against muted players does not show that the words helped.

### Do they listen?

The test swaps what players hear for something from another moment, and counts how often they would then choose different buttons:

| | They choose differently | Teams that never talk, for comparison |
|---|:-:|:-:|
| Pings, no lessons | 10.9%, 9.1%, 10.6% | 3.7%, 2.9%, 2.9% |
| Pings, lessons | 10.6%, 8.6%, 9.1% | 3.1%, 2.9%, 2.5% |
| The same, a million steps | 17.0%, 13.4%, 14.9% | 5.0%, 6.5%, 5.3% |
| Words, no help | 4.7%, 3.9%, 4.9% | 3.6%, 2.7%, 2.8% |
| Words, bonus | 7.9%, 3.4%, 5.1% | 3.0%, 2.8%, 2.8% |
| Words, speaking lessons | 8.7%, 6.5%, 7.1%, 7.7%, 7.5%, 8.2% | 3.6%, 1.1%, 2.8%, 3.6%, 2.8%, 3.0% |
| The same, a million steps | 10.6%, 10.9%, 10.2% | 5.8%, 4.2%, 5.9% |

Those never hear anything, but any change in a picture matters a bit to a trained agent. So players do listen to pings, and to words from teammates who had speaking lessons.

**When do they ping?** Without lessons, 53%, 45% and 52% of the time, whether they see a rival or not. With lessons and after a million steps, 78%, 76% and 80% of the time when they see a rival, and 11%, 14% and 16% when they don't.

## Against teams that never talk

Does a team become better if it trains with pings or words? Each team also played each of the three silent teams (`doom-2v2`) 24 times:

| Against the silent teams | Won, drawn, lost | Won by each team |
|---|:-:|:-:|
| Is told where rivals are | 126, 2, 88 | 54, 29, 43 |
| Pings, no lessons | 112, 2, 102 | 40, 39, 33 |
| Pings, lessons | 88, 4, 124 | 28, 29, 31 |
| The same, a million steps on both sides | 122, 3, 91 | 45, 36, 41 |
| Words, no help | 69, 2, 145 | 22, 26, 21 |
| Words, bonus | 78, 5, 133 | 17, 22, 39 |
| Words, speaking lessons | 170, 6, 256 | 32, 44, 20, 30, 20, 24 |
| The same, a million steps on both sides | 85, 1, 130 | 39, 31, 15 |

- **Pings:** without lessons, there is no clear difference. With lessons, the teams first lost more often than they won. But after a million steps, all three won more often than they lost. By luck alone, 122 to 91 would come up about 1 time in 25, and three teams are not many. So pings probably help, but that is not certain.
- **Words:** worse on average, in every version, although in three of the four rows one team won more than it lost. Learning to talk seems to take something away from learning to fight. More training has not changed that: after a million steps, the first three teams with speaking lessons won 85 of 216 matches, after 96 of 216 before. With the bonus it got much worse: the one team that trained that long lost 60 of 64. A bonus three times as large made the words clearer (61%, 61% and 56%), but those teams lost 189 of 216 matches.
- **Told:** this seems to help, but one of the three teams still lost more than it won.

## How sure is this?

The matches of a team against its misled self are the fairest test: both sides are the same team.

Matches between different teams tell much less, because the same training can turn out very differently each time. An earlier version of the speaking lessons shows how much. The first three teams were as good as the silent ones, and it looked like a success. Then three more were trained in exactly the same way. Two of them were tested, and lost 35 of 40 matches. That is why there are now six teams with speaking lessons. But the other kinds only have three, so smaller differences against the silent teams can be luck.

## 2v2 Pong

One player of each team only sees the top half of the court and the other only the bottom half. In `pong-2v2-talk`, their words are about where the ball is. In `pong-2v2`, nobody says anything, and that is the only difference. Four teams of each kind were trained for a million steps, and then played each other:

| Won out of 32 matches against | Silent team 1 | 2 | 3 | 4 |
|---|:-:|:-:|:-:|:-:|
| Talking team 1 | 24 | 23 | 25 | 25 |
| Talking team 2 | 15 | 22 | 24 | 25 |
| Talking team 3 | 24 | 21 | 22 | 21 |
| Talking team 4 | 29 | 29 | 25 | 29 |

Altogether, the talking teams won 383 of 512 matches, and each of the four won clearly more than it lost. So here, talking helps.

They really use what they hear. A word tells 68%, 58%, 68%, 51% of where the ball is, one number for each team. And against themselves, but misled, they won 106 of 128 matches.

Before the speaking lessons, two teams were trained with the bonus. The words of one meant nothing (1%). The other spoke clearly (56%), but neither was better than random buttons: they won 16 and 11 of 32 matches. The four teams with speaking lessons won 126 of 128.

## A bug that spoiled the first results

There were earlier tests. Their numbers are not here, because a bug got in the way. On a busy computer, one of the four Doom programs in a match could put players on the wrong team while they joined. Then a hit counted in one program and not in another, and the four programs drifted apart. Training always keeps the computer busy, so it happened in up to half of the matches.

What gave it away was a clip in which Doom itself wrote "out of sync" at the top of the screen. Now the teams are announced after everybody has joined, and training prints a warning if the four programs ever count different kills.
