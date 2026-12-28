# Trained agents

`play.py` and `watch.py` use these agents until you have trained your own. Each was trained for 1,000,000 steps, and the one for Surround for 2,000,000. These are small copies, about 4 MB instead of 22, which can only play and not train further.

To film or test them, add `--runs agents`, for example `python versus.py doom-2v2-ping --runs agents`. If you train an agent of your own, `versus.py` lets it play against the one here.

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

[`listen.py`](../listen.py) prints such a dictionary for your own team.
