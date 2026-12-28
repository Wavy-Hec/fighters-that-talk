# Trained agents

There is one for every game, and all scripts use it until you have trained your own. These are small copies, about 4 MB instead of 22, which can only play and not train further.

This is how many points they get per try, compared with random buttons. Both are averages over at least 32 tries:

| Game | Agent | Random buttons |
|---|--:|--:|
| `doom-basic` | 78 | -158 |
| `doom-defend` | 5.6 | 0.2 |
| `doom-health` | 2,532 | 458 |
| `doom-corridor` | 998 | -40 |
| `doom-deathmatch` | 9.3 | 3.1 |
| `pong` | 4.5 | -20 |
| `boxing` | 6.2 | 1.1 |
| `space-invaders` | 295 | 168 |
| `breakout` | 18.6 | 1.1 |
| `ms-pacman` | 592 | 237 |
| `kung-fu-master` | 15,528 | 488 |
| `donkey-kong` | 3,553 | 106 |
| `mario-bros` | 600 | 500 |
| `frogger` | 42 | 8.4 |
| `pokemon` | 59 | 15.2 |

How long they trained is below the clips on the [front page](../README.md#the-other-games).

In the 1v1 and 2v2 games, they won all 144 matches against random buttons. They trained for 1,000,000 steps, the one for Surround for 2,000,000 and the one for `doom-2v2-told` for 300,000.

[`versus.py`](../docs/rules.md#testing-an-agent) measures this, 8 tries or matches at a time, and compares your own agent with the one here.

## What the words mean

The players in `doom-2v2-talk` came up with these words themselves. This is where they see a rival when they say them, counted over 43,000 moments:

| Word | How often | Where they see a rival |
|---|:-:|---|
| `6` | 54% | in the middle (96%) |
| `2` | 33% | nowhere (91%), sometimes in the middle (5%) |
| `3` | 4% | on the left (83%), sometimes in the middle (14%) |
| `4` | 4% | on the right (69%), sometimes in the middle (27%) |
| `1` | 5% | nowhere (35%), on the left (30%) or on the right (30%) |

`1` seems to mean "I'm back": players mostly say it in the first second after they appear. They never stay quiet, and never use `5` and `7`.

The words of `pong-2v2-talk` are explained on the [front page](../README.md#does-talking-help). [`listen.py`](../listen.py) prints such a dictionary for any team that talks.
