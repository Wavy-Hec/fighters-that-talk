# Trained agents

There is one for every game, and all scripts use it until you have trained your own. These are small copies, about 4 MB instead of 22, which can only play and not train further.

This is how many points they get per try, compared with random buttons. Both are averages over at least 32 tries:

| Game | Agent | Random buttons |
|---|--:|--:|
| `doom-basic` | 78 | -158 |
| `doom-defend` | 13.5 | -3.0 |
| `doom-health` | 2,532 | 458 |
| `doom-corridor` | 1,809 | -40 |
| `doom-deathmatch` | 10.1 | 2.9 |
| `pong` | 18.7 | -20 |
| `boxing` | 82 | -0.8 |
| `space-invaders` | 567 | 138 |
| `breakout` | 43 | 1.1 |
| `ms-pacman` | 1,406 | 237 |
| `kung-fu-master` | 25,898 | 488 |
| `donkey-kong` | 3,553 | 106 |
| `mario-bros` | 600 | 500 |
| `frogger` | 42 | 8.4 |
| `pokemon` | 318 | 8.0 |

How long they trained is below the clips on the [front page](../README.md#the-other-games).

In the 1v1 and 2v2 games, they win nearly all matches against random buttons, but only about 9 of 10 in `pong-2v2` and `doom-crew`. They trained for 1,000,000 steps, except for the ones in `surround-1v1` with 2,000,000 and `boxing-1v1` with 3,000,000.

[`versus.py`](../docs/rules.md#testing-an-agent) measures this, 8 tries or matches at a time, and compares your own agent with the one here.

## What the words mean

The team in `doom-crew-talk` settled on these words in its [lessons](../docs/rules.md#the-2v2-games). This is where the lookout sees the rival when it says them, and what its gunner does when it hears them, counted over 84,000 steps:

| Word | Lookout sees the rival | Gunner turns left | Turns right | Shoots |
|---|---|:-:|:-:|:-:|
| `1` | on the left (88%) | 69% | 4% | 64% |
| `3` | in the middle (86%) | 13% | 20% | 69% |
| `4` | on the right (86%) | 12% | 60% | 67% |
| quiet | nowhere (95%) | 16% | 73% | 45% |

When the gunner hears nothing, it mostly turns to the right, so the lookout sees more of the arena. It shoots a lot even then, because that costs nothing.

Another team won a little more often, 73% of its matches against silent teams instead of 71%. But these words are easier to type when you play yourself: from left to right, they are `1`, `3` and `4`.

The words of `pong-2v2-talk` are explained on the [front page](../README.md#does-talking-help). [`words.py`](../docs/rules.md#testing-the-words) prints such a dictionary for any team that talks.
