# Fighters That Talk: the research

What research and shipped games show about training reinforcement-learning agents to fight each other and to communicate, and a build plan for a game around it.

Research review · 23 November 2026 · 11 research threads · 199 distinct sources, each checked against the original · 63 source entries corrected by the checkers · 173 cited in the text

This project started from this review. [Using a real game instead](using-a-real-game.md) is a follow-up about training in an existing game. The project then went with [Doom](../README.md). The notes on every source are in [an older version](https://github.com/Wavy-Hec/fighters-that-talk/tree/40041af3707729ba91700e4906425ca9da968662/report).

## Contents

1.  [What I'd build](#1-what-id-build)
2.  [Fighting games and duels: what has been done](#2-fighting-games-and-duels-what-has-been-done)
3.  [Training agents against each other](#3-training-agents-against-each-other)
4.  [3D physics fighters: what they cost](#4-3d-physics-fighters-what-they-cost)
5.  [Communication](#5-communication)
    - [5.1 How agents learn to talk](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen)
    - [5.2 Talking to rivals](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers)
    - [5.3 Teammates in 2v2](#53-teammates-in-2v2-play-calls-versus-live-chat)
    - [5.4 Feints and bluffs](#54-feints-and-bluffs-signalling-through-moves)
    - [5.5 Language models](#55-language-models-talkers-coaches-and-commentators)
6.  [Games where players train or program fighters](#6-games-where-players-train-or-program-fighters)
7.  [Stack and compute budget](#7-stack-and-compute-budget)
8.  [Open problems you could own](#8-open-problems-you-could-own)
9.  [How this review was made](#9-how-this-review-was-made)
10. [Sources](#10-sources)

## 1. What I'd build

Build a small top-down arena brawler with its own fast simulator. Get 1v1 self-play solid first, then add 2v2 teams in which each fighter sees only part of the arena and can send short callouts. That shape matches what has worked in the research, and it puts communication where the evidence says it can matter. It may also be open ground. This review found no published fighting-game work, 2D or 3D, in which teammates learned to communicate.

**The short version**

- **Agents can reach pro level in fighting games, with conditions attached.** The wins used structured game state instead of pixels, and often large compute, faster-than-human reactions or one model per matchup. Fresh exploiters, agents trained only to beat one frozen opponent, beat every agent in the FightLadder benchmark, and humans found simple counters there and in the 2017 Melee bot; Blade & Soul, Honor of Kings and Shukai report no exploiter tests. [§2](#2-fighting-games-and-duels-what-has-been-done)
- **A small-scale recipe can be pieced together from separate studies.** It combines a fast headless simulator, fresh exploiter agents, and self-play against the current policy and a pool of past snapshots, trained with PPO, a standard RL algorithm. Agents that face people also need a reaction delay of at least 12 frames (200 ms). Shaping rewards, extra rewards for intermediate progress, should be switched off over time. This review found no study that ran the whole combination. Progress is measured against fixed opponents, because the reward curve says little in self-play. [§3](#3-training-agents-against-each-other), [§7](#7-stack-and-compute-budget)
- **Between opponents, the signals that matter are most likely moves.** Free taunts between zero-sum rivals are a form of cheap talk. At equilibrium, the point where neither side gains by changing strategy alone, they carry no information, though learners that have not settled can leak some. Costly signals such as wind-ups and feints are different, and using them well needs a mixed strategy, one that randomizes between honest and fake moves. [§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers), [§5.4](#54-feints-and-bluffs-signalling-through-moves)
- **Between teammates, live messages add value beyond a pre-round play call only when one of them knows something the other needs.** Learned channels beat no-communication baselines in small tasks built that way, though often against weakly tuned baselines. If both see everything, theory for turn-based games says a secret play call chosen before the round is worth as much as live messages, and the research thread expects the same in real time, though this review found no real-time test. Even with hidden information, theory on random games puts the average gain from live messages over a play call at a few percent, with rare large exceptions. In the one 2v2 radio test this review found, switching off a hand-designed radio moved win rates by at most about 3 points, either way. [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen), [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)
- **Who can hear decides what the messages become.** In the closest test, messages the other team overheard lost most of their value on average. Teammates who share a secret can learn a code you cannot read. A fixed codebook that only teammates hear, grounded by a supervised loss that ties each token to what a rule-based describer would say, should keep messages readable and useful, though the grounding tests this review found were all in small grid and particle tasks. [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen), [§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers), [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)
- **Language models are too slow for frame-by-frame fighting.** They fit coaching, slow strategy and commentary on top of a fast policy, though this review found no study of commentary on agent matches. [§5.5](#55-language-models-talkers-coaches-and-commentators)
- **Train-your-fighter games exist, but this review found no published data on whether players stayed.** This review found no shipped game that shows players the messages its agents learned to send each other. [§6](#6-games-where-players-train-or-program-fighters)

### The game

The arena is seen from above: a round ring that you lose by being pushed out, a few pillars that block line of sight, and fighters that move, dash, guard and strike. Every strike has a visible wind-up that can be cancelled, so a fighter can feint. In 1v1 the fight is about spacing and reads. In 2v2 each fighter sees only a cone in front of it and runs its own copy of the policy on that view, so teammates know different things.

Before each round a team picks a play from a short list, hidden from the other team. During the round each fighter can send one callout from a small set, a few times per second. By default only teammates hear callouts, and a switch lets the other team hear them too for experiments. Spectators see everything: positions, play calls, callouts, and what each fighter could see when it acted. When a person plays in a match, keep the other team's play call off every view that person can see.

The reason for top-down over a side-view fighter is information. A side-view fighter shows both players the whole screen, so a teammate channel has little to carry ([§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)). Vision cones create private information the way line of sight does in a shooter, and callouts then have a job. If you prefer the classic side-view look, the plan still works, but you would have to add private information some other way, such as a hidden meter or hidden cooldowns.

### Why this shape

| Choice | Evidence behind it | See |
|---|---|---|
| Own simulator in C or another compiled language; the engine only draws | Training speed decides what is feasible. FootsiesGym, an open benchmark on the 2D fighter Footsies, has a C port that steps about 600 to 3,000 times faster than its best headless Unity setup, environment only, by this review's arithmetic from its README (*self-reported*). | [§7](#7-stack-and-compute-budget) |
| State vectors in each fighter's local space, and separate small discrete choices for moving, attacking, facing and callouts | Every fighting agent this review found that beat strong humans read mainly game-state features, not pixels. The split is my suggestion: separate facing lets a fighter back off while watching, and callouts get their own output, or their own network if you measure how closely each fighter's callouts track its actions ([§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen)). | [§2](#2-fighting-games-and-duels-what-has-been-done) |
| Reaction delay of at least 12 frames (200 ms) against people, a cap on decision rate, a recurrent policy | One Melee study treats 12 frames as the fastest plausible human reaction and about 15 as average; Phillip II, the slippi-ai Melee bot, plays top humans at 18 or more frames. A zero-delay FootsiesGym policy learned purely reactive play that broke down against an idle opponent. Delay slows learning, so budget for it. | [§2](#2-fighting-games-and-duels-what-has-been-done), [§7](#7-stack-and-compute-budget) |
| Snapshot pool, fresh exploiters, fixed reference bots | Training only against the latest self is risky when strategies counter each other, unless something anchors it. Pools and leagues still left holes, so test for them directly. | [§3](#3-training-agents-against-each-other) |
| Cancellable wind-ups that cost recovery frames and outlast the reaction delay | The cheap-talk result covers free messages only. A feint costs something, so signalling logic applies, and an opponent cannot react to a wind-up that ends before its delay does. Bluffing well needs mixed play. | [§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers), [§5.4](#54-feints-and-bluffs-signalling-through-moves) |
| Vision cones in 2v2, each fighter acting on its own view | Learned team channels beat no-communication baselines where one teammate held information the other needed. One network steering both fighters from a shared view would remove that private information. | [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen), [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat) |
| Secret play call before the round | With nothing private, theory for turn-based games says a play call drawn at random before the round is worth as much as live chat, and the research thread expects the same in real time, though this review found no real-time test. By the thread's reasoning, the call loses that value once opponents see it before acting. | [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat) |
| Callouts as discrete tokens from a fixed, grounded codebook, heard by teammates only; language models kept out of the fight | Self-play codes can drift into conventions people cannot read. In the closest test, overheard messages pulled a team's average reward near the no-communication level. The best-rated small language model in one Street Fighter test took about 12 frames (195 ms) per move, and faster ones chose worse moves (*preprint*). | [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen), [§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers), [§5.5](#55-language-models-talkers-coaches-and-commentators) |

**How long these setups wait before acting, in frames at 60 fps**

| Who | Wait |
|---|---|
| Melee agent's reaction (2017) | 2 frames · 33 ms |
| FootsiesGym default action delay | 8 frames · 133 ms |
| Best-rated small language model, one Street Fighter test | 11.7 frames · 195 ms |
| Fastest plausible human reaction, as one Melee study treats it | 12 frames · 200 ms |
| Blade & Soul pro-level agent's imposed delay | 13.8 frames · 230 ms |
| DareFightingICE game-state delay | 15 frames · 250 ms |
| When rugby defenders started moving in a VR side-step test (novices to experts) | 11.6 to 16.1 frames · 193 to 268 ms |
| Phillip II (slippi-ai) action delay | 18 to 21 frames · 300 to 350 ms |

One frame at 60 fps is 16.7 ms. The rugby times mark when defenders started to move. Experts, who tracked the honest centre-of-mass cue, waited longer than novices, so read these as decision times. Sources: [Firoiu et al. 2017](https://arxiv.org/abs/1702.06230) (*preprint*); [McDonald et al. 2026](https://arxiv.org/abs/2607.06514); [Kang et al. 2025](https://arxiv.org/abs/2505.19481) (*preprint*), where the best-rated model, a 3B model at mixed 8/4-bit precision, answered in about 195 ms and the game accepted about one move per 200 ms, so answering faster could not help; [Firoiu et al. 2018](https://arxiv.org/abs/1810.07286) (*preprint*); [Oh et al. 2019](https://arxiv.org/abs/1904.03821) (*preprint*); [FightingICE](https://github.com/TeamFightingICE/FightingICE); [Brault et al. 2012](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0037494); [slippi-ai](https://github.com/vladfi1/slippi-ai).

### Build order

Give each step a time limit and a fallback. For callouts, the fallback is to let the rule-based describer send them and train agents to listen, like the hand-designed radio of one 2v2 agent in Pommerman, a Bomberman-style benchmark ([§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)).

1.  **Learn the pipeline on an existing game.** Train PPO self-play on FootsiesGym or SlimeVolley, a tiny two-player volleyball game, before writing your own game. FootsiesGym's paper code is unreleased, so reimplement its baselines, and the environment is GPL-3.0, so don't copy its code into your game ([§7](#7-stack-and-compute-budget)). Get the plumbing right: vectorized environments, a snapshot pool, ratings against fixed bots, and saved replays. Pin library versions, because self-play configs tuned on one version may not reproduce on the next ([§7](#7-stack-and-compute-budget)). Move on when, at FootsiesGym's default 8-frame (133 ms) delay, every seed beats its random opponent at least 85% of the time (its baselines reached 85 to 95%), or when you reach a target you set in advance against SlimeVolley's built-in bot. Longer delays lower that score; FootsiesGym's 12-frame (200 ms) policy did worse against random than its zero-delay one ([§7](#7-stack-and-compute-budget)). Expect the baselines' weak spots too. FootsiesGym's baselines grew less willing to engage and almost never found the charge special.

2.  **Write the 1v1 simulator.** Make it deterministic and headless, with a fixed timestep and no rendering, behind a PettingZoo-style parallel interface, and have it step many games at once in compiled code. Design the observation with 2v2 in mind: each opponent's wind-up and how far it has run, a seen flag and last-seen position for each fighter, the fighter's own queued actions, and the last callout heard and its age. Build the reaction delay in now ([§2](#2-fighting-games-and-duels-what-has-been-done)), and put callouts on a fixed clock with a silent option ([§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)). Check that replaying the same inputs gives the same match, and that each scripted bot, playing a copy of itself, wins about half its games from each side and spawn point. Measure steps per second with and without the trainer, because the two numbers differ a lot ([§7](#7-stack-and-compute-budget)). Hook up the engine now for replays and for playing against scripted bots, and run this same simulator inside the shipped game. Move on when these checks pass and you know your end-to-end steps per second.

3.  **Train 1v1 self-play.** Use PPO with the current policy plus frozen snapshots as opponents, dense shaping rewards annealed to zero, a fresh exploiter every so often, scripted reference bots, and three to five seeds. Swap sides in training and evaluation. In one physics-duel wrapper, agents had trained only as Player 1, so a small rounding error in Player 2's observations often handed Player 1 the win ([§4](#4-3d-physics-fighters-what-they-cost)). Watch for passivity, move spam and walking out of the ring. Move on when agents beat every scripted bot from both sides and beat an idle bot in nearly every round, and when a fresh exploiter on a fixed budget needs more steps than last generation's to reach a set win rate, such as 70%. Expect exploiters to keep winning; the aim is to make the holes harder to find.

4.  **Add feints.** Make wind-ups cancellable, at a cost in recovery frames, and longer than the reaction delay. Randomize wind-up and recovery frames within a range and give the current values to the policy as inputs, so it copes with balance changes inside that range. Sweep the entropy bonus, the reward weight that keeps action choices random, and log how often each move and cancel is used, so you can see whether rarer moves survive. Score checkpoints three ways: head-to-head, against scripted habit bots (always feints, never feints, punishes every wind-up) with some held out of training, and by a fresh exploiter's margin. Log how often an opponent commits the wrong way after a cancelled wind-up. Tune the cancel cost so feints stay below three in four wind-ups; in a study cited by one sports review, basketball head fakes slowed novices at 25% and 50% fake rates but not at 75%. That study tested people, so treat the threshold as a starting point. After small rule changes, fine-tune the current agents; for step 5, train from scratch. Move on when cancels keep a steady share of wind-ups across checkpoints in every seed, and a fresh exploiter needs no fewer steps to reach the set win rate than in step 3.

5.  **Go 2v2 and add communication.**

    Change one thing at a time. Start with 2v2 under full vision: one set of shared weights, each fighter acting on its own inputs plus a teammate ID, and a team reward. Let the critic, the network that scores states during training, see both teammates, the whole arena and which opponent snapshot it faces ([§3](#3-training-agents-against-each-other), [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen)). Add scripted 2v2 teams and a joint exploiter team. Train each new exploiter team from fresh weights, since in one study, starting such opponents from existing weights stalled training ([§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)). Then add vision cones, with a leak test: moving an unseen opponent, or changing the other team's play call, must leave a fighter's observation unchanged. Then add the play call, and last the callouts, with a supervised term that pulls each callout toward what the rule-based describer would say.

    Compare four variants on the same budget: a tuned no-coordination team, play call only, play call plus callouts, and shared vision as an upper bound. Train the two bounds first, the no-coordination and shared-vision teams, with five seeds each, and score them against a fixed panel of scripted teams. If shared vision barely beats no coordination, change the arena first, since callouts would have little to carry. With five seeds, a gap shows reliably only when it is about twice the standard deviation across seeds. Evaluate by cross-play, every seed against every seed with sides swapped, plus one fresh joint exploiter team per seed at equal budget, and people if you can. Keep callouts only if the 95% confidence interval of their gain over play call only, across seeds, stays above zero, and report what share of the gap to shared vision they close.

    Test listening by swapping messages. Give a fighter a callout its teammate sent in another state under the same play call, and measure how much its action probabilities change over the next second. Average this over many states and count how many seeds pass. If most fail, add the signalling and listening losses described in [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen). Run the same test on the play call. Score readability by comparing callouts with the describer's labels on held-out states, split by play call.

    Train with teammates-only callouts. A run where both teams hear the callouts mostly measures how well agents hide meaning. In that run, agents can use the secret play call as an encryption key, so keep the grounding term on to keep each token close to its rule-given meaning, and check that readability is the same under every play call.

6.  **Make it a game.** Add the spectator view with play calls and callouts on screen, a ladder, the player role you pick below, and optional commentary from a language model, generated from logged match events and checked against them.

### Pick the player's role

| Role | What the player does | Precedent | Watch out for |
|---|---|---|---|
| Coach | Sets style knobs such as aggression, risk and how chatty the team is; gives demonstrations; praises or scolds moves; picks the team's plays. | Tekken 8 ghost commands and feedback, NERO's reward sliders, AI Arena's demonstrations ([§6](#6-games-where-players-train-or-program-fighters)) | This review found no data on whether shipped levers change a fighter's style or keep players. Pure clones, which only imitate a player, were reported to be easier to beat and to copy bad habits, so fine-tune them with RL. |
| Manager and spectator | Builds a stable of teams, enters them in brackets, watches with callouts on screen. | Programming-game ladders, and language-model showcases that show agents' reasoning ([§6](#6-games-where-players-train-or-program-fighters)) | Ratings need many matches, and ladders need someone to keep them running. |
| Opponent | Fights agents at a chosen strength, set by earlier checkpoints, action noise or a slower decision rate. | Honor of Kings' weaker earlier checkpoints and Nexto's randomness setting ([§6](#6-games-where-players-train-or-program-fighters)); Shukai's less frequent decisions and randomly dropped actions in Naruto Mobile ([§2](#2-fighting-games-and-duels-what-has-been-done)) | This review found no test of delay as a difficulty dial. A strong public Rocket League bot was reportedly taken from its repository and used to cheat in ranked play. |

For a game built around communication, I would pick coach plus spectator, because messages are most interesting when someone watches them. Keep a mode where people fight the agents, since it doubles as human red-teaming. If players coach on their own machines, retraining from scratch may be too slow for them. One option, which is my suggestion, is to train a single policy that takes the style settings as inputs, so a coach's changes take effect at once; this review found no test of it for coaching. The same approach suits a language-model captain that picks plays: train the policy on randomly sampled play calls, then let the captain choose among them. Present the captain as a feature for players, because the evidence that a captain makes a team stronger is thin ([§5.5](#55-language-models-talkers-coaches-and-commentators)).

### Compute

The laptop this is planned for has a 22-thread CPU and no NVIDIA GPU. Plan with simple arithmetic: training time is about the steps per run divided by the end-to-end steps per second, multiplied by seeds and variants. FootsiesGym's baselines trained for 25 million steps per seed, so treat that as a floor for 1v1. Self-play runs elsewhere in this review went longer, with about 150 million steps for PufferLib's SlimeVolley config, 250 to 650 million for FightLadder's population runs, and about 2 billion per agent for 2v2 Capture the Flag ([§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers), [§7](#7-stack-and-compute-budget)). Plan for about 250 million steps per seed. The 2v2 comparison in step 5, at four variants with five seeds each, then comes to about 5 billion steps. That is about 1.5 to 3 days at the 20,000 to 40,000 end-to-end steps per second one published single-agent setup reached on one data-center GPU, and more in practice, since frozen opponents also need inference, and exploiter runs and sweeps come on top. At the 170 to 280 steps per second of an ML-Agents course recipe, a rate held down mainly by its gRPC link and trainer loop, it would take 7 to 11 months. This review found no published CPU-only training speeds for modern fast stacks, so if you have no GPU, measure early. [§7](#7-stack-and-compute-budget) has reference speeds and a worked example.

### Where you would be first

This review found no published example of several things this plan would test: learned team communication in a fighting game; a comparison of no coordination, play calls and live callouts in a real-time team game under exploiter testing; and a shipped game that shows players the messages its agents learned. Each one is a game feature and a small research result at the same time. [§8](#8-open-problems-you-could-own) lists open problems like these.

[Back to the contents](#contents)

## 2. Fighting games and duels: what has been done

Reinforcement-learning (RL) agents have beaten strong and professional players in Super Smash Bros. Melee, Blade & Soul and Honor of Kings, often with faster-than-human reactions, large compute or per-matchup models. In FightLadder, an exploiter trained against each agent beat all of them ([Li et al. 2024a](https://arxiv.org/abs/2406.02081)), and humans found simple counters there and in the 2017 Melee bot ([Firoiu et al. 2017](https://arxiv.org/abs/1702.06230)). What transfers to an indie fighter is compact state input, a delay chosen from frame data, opponents drawn from past versions, and early exploit testing.

### The landmark systems

Most agents below learn by self-play, several with PPO, a standard policy-gradient algorithm. PSRO grows a population of strategies, training each new one against a mix of the old; PFSP favours the past versions that beat the learner most often. An exploiter is trained only to beat one frozen policy, exploitability is how often it wins, and a league adds exploiters to training ([§3](#3-training-agents-against-each-other)).

| System | Method | Scale | Headline result | The catch |
|---|---|---|---|---|
| Melee bot, [Firoiu et al. 2017](https://arxiv.org/abs/1702.06230) (*preprint*) | Actor-critic self-play against past copies; RAM features; 54 actions at 30 Hz | 50+ emulators, about two weeks | Beat ten ranked players at two tournaments | 2-frame (33 ms) reactions; one stage; multi-character networks failed; self-destructed against a ledge crouch |
| Blade & Soul arena, [Oh et al. 2019](https://arxiv.org/abs/1904.03821) (*preprint*) | LSTM actor-critic (ACER), skill masks, shared self-play pool of aggressive, balanced and defensive styles | 3 learners × 100 simulators for 2 weeks; no GPU count given | 62% (21-13) against pros at about 14 frames (230 ms) average delay; aggressive agent 11-1 | The 62% pools a pre-test (18-9) with the 2018 World Championship blind match, which the agents lost 3-4 |
| Honor of Kings 1v1, [Ye et al. 2020a](https://arxiv.org/abs/1912.09729) | Dual-clip PPO, LSTM, action masks, mirrored self-play; one decision every 8 frames (133 ms) | Per hero 48 P40 GPUs and 18,000 CPU cores, on a 1,064-GPU cluster | Beat five pros (four 3-0, one 3-1); won 2,096 of 2,100 public games | Cluster-scale compute; trained per hero; a MOBA (battle-arena) duel; no exploiter tests |
| Phillip II, [slippi-ai](https://github.com/vladfi1/slippi-ai) | Imitation of Slippi replays, then self-play RL kept near the imitation policy by a KL penalty; 18+ frames (300 ms) of delay | Imitation stage takes a few days to a week on one RTX 3080 Ti | Reportedly beat Moky 10-3 and lost 3-5 to Zain (*unverified*) | Scores from a prediction-market page; a second Zain set unchecked; many agents cover one matchup; style drifts from human play |
| HAL, [Gu 2026](https://ericyuegu.com/hillclimbing-melee/) (*self-reported*) | 247M-parameter Transformer trained offline on human replays, imitation steered toward higher-return actions; no online RL | 16 hours on one B200; 500k+ games | About 2200 Elo (a chess-style rating from wins and losses), roughly the top 1% of the ladder; 25% against RL-refined Phillip | Only 3 frames (50 ms) of observation delay; ladder result from about five hours of ranked play |
| FightLadder, [Li et al. 2024a](https://arxiv.org/abs/2406.02081) | Pixel-based Street Fighter II benchmark; independent PPO, fictitious self-play, PSRO and league baselines; exploiter-based exploitability | 8 A6000 GPUs and 192 CPUs; league about 630-647M steps per side | League training best on average Elo; curriculum PPO clears arcade mode with win rate above 0.6 | Exploiters beat every agent (0.88-1.00); built-in CPU still beats most agents; released code covers SF II only |
| FootsiesGym, [McDonald et al. 2026](https://arxiv.org/abs/2607.06514) | Headless Footsies, 85-value observation per agent, configurable delay; PPO, entropy-scheduled PPO, EMAgnet and PFSP baselines | 25M steps × 5 seeds; 19k-52.5k environment steps/s on a 24-core workstation | 85-95% against random; PFSP positive head-to-head against all other baselines | Agents grow reactive and rarely start fights; charge special almost never learned; head-to-head and exploitability disagree; naively tuned baselines |
| Shukai, Naruto Mobile, [Zhang et al. 2024](https://arxiv.org/abs/2406.01103) | PPO in a heterogeneous league (main agent, two exploiter types) with PFSP; character-agnostic features; style rewards | 12 T4 GPUs and 9,000 CPU cores per 78-hour league run | Trained on 13% of 400+ characters, competent on all; live for over a year by June 2024 | A training partner for the Elo 0-1299 band of a 0-2599 ladder, not shown at pro level; rewards help it avoid detection by players |

HAL beat Phillip's imitation-only base in 94.8% of games but won only 25% against RL-refined Phillip, whose delay there is not stated ([Gu 2026](https://ericyuegu.com/hillclimbing-melee/)) (*self-reported*). This suggests online RL still adds strength; this review found no test of whether pre-training alone plateaus. RL also drifts from human style. The [slippi-ai](https://github.com/vladfi1/slippi-ai) README says its RL agents have "their own style of play", despite a KL penalty (weight 3e-3) pulling them toward the imitation policy.

### Reaction delay sets fairness and style

Reaction delay, the frames between a game state and the agent's response, is the main fairness and design setting. In [Firoiu et al. 2018](https://arxiv.org/abs/1810.07286) (*preprint*), which counts delay in agent steps of 2 frames, a plain agent with 12 frames (200 ms) of delay lost 0-6 to the top-ranked UK Melee player, while agents with a learned forward model, which predicts the present from queued inputs, went 3-5 at 12 frames and 2-5 at 14 frames (233 ms). That paper treats 12 frames (200 ms) as the fastest plausible human reaction and about 15 frames (250 ms) as average. Phillip II plays at 18 frames (300 ms) or more and newer models at 21 frames (350 ms); the delay doubles as netplay buffering ([slippi-ai](https://github.com/vladfi1/slippi-ai)). [DareFightingICE](https://ice.ci.ritsumei.ac.jp/~ftgaic/index-R.html) delays frame data by 15 frames (250 ms).

Delay changes what agents learn. In FootsiesGym, a zero-delay policy learned purely reactive play that broke down completely against an idle opponent, while a 12-frame (200 ms) policy beat that opponent about 100% of the time, and the paper says, without showing data, that high delay pushes play toward random ([McDonald et al. 2026](https://arxiv.org/abs/2607.06514)). The delay thus decides which moves can be answered on reaction. For HAL, one frame of reaction delay hurt about twice as much as one frame of open-loop play, in which the agent keeps sending inputs it chose earlier without seeing new frames. The largest models lost more to slow inference than they gained ([Gu 2026](https://ericyuegu.com/hillclimbing-melee/)).

Delay parity alone does not equalise skill. DeepMind's FTW agents for Quake III Capture the Flag, retrained with about 16 frames (267 ms) of delay, still beat strong humans, who won 21% of games per DeepMind's blog ([Jaderberg et al. 2019](https://arxiv.org/abs/1807.01281)). Shukai sets difficulty by deciding less often and executing each chosen action only with some probability ([Zhang et al. 2024](https://arxiv.org/abs/2406.01103)).

### Exploits, degenerate play and narrow skills

Exploitability is the main unsolved problem. In FightLadder, PPO exploiters beat every self-play, PSRO and league agent, exploiting even the best league 94% of the time, and humans won fairly consistently with a defensive posture and well-timed low kicks ([Li et al. 2024a](https://arxiv.org/abs/2406.02081)). The 2017 Melee bot stopped attacking and self-destructed when a human crouched at the ledge ([Firoiu et al. 2017](https://arxiv.org/abs/1702.06230)). For Phillip II ([slippi-ai](https://github.com/vladfi1/slippi-ai)), market-page comments claim a reliable Marth exploit against the Fox agent and a four-stock win by a Kirby player (this review found no Kirby agent) (*unverified*).

In 3D physics duels, adversaries trained with under 3% of their victims' training beat self-play humanoids in Kick-and-Defend and You-Shall-Not-Pass by collapsing into contorted poses (86% against 47% for a normal opponent in You-Shall-Not-Pass). In Sumo Humans, where falling loses, a kneeling adversary made one of three victims fall in 88% of games but did worse than a normal opponent against the other two, and attacks were weaker in Sumo Ants, where the adversary's own joints make up less of the victim's view ([Gleave et al. 2020](https://arxiv.org/abs/1905.10615)). Low-dimensional 2D fighters may be less exposed but still need exploiter tests. In Go, some defences stopped known attacks, yet none withstood freshly trained adversaries ([Tseng et al. 2025](https://arxiv.org/abs/2406.12843)).

Head-to-head wins can hide weakness. FootsiesGym's EMAgnet beat both PPO variants yet was the most exploited baseline ([McDonald et al. 2026](https://arxiv.org/abs/2607.06514)), and in Honor of Kings Arena a model that beat another still had lower Elo against the population ([Wei et al. 2022](https://arxiv.org/abs/2209.08483)). Blade & Soul, Honor of Kings and Shukai report no exploiter tests.

Degenerate play appears in many reports. Self-play Street Fighter II agents converged to crouch-kick or jump-kick spam, and a remedy mixing in 30% built-in CPU opponents was tested in only 12 matches ([Wang et al. 2025](https://arxiv.org/abs/2504.07425)) (*preprint*). FootsiesGym agents grew less likely to start a fight with a standing opponent, beating it only about 15-30% of the time by the end of training, and almost never found the charge special. Sumo agents just stood unless a dense exploration reward was annealed toward the win reward, and latest-only opponents were the worst choice ([Bansal et al. 2018](https://arxiv.org/abs/1710.03748)). Student platform-fighter agents walked off the stage ([UTMIST AI^2](https://github.com/UTMIST/UTMIST-AI2)), and a hobby agent overfit to the one boss save state it trained from ([street-fighter-ai](https://github.com/linyiLYi/street-fighter-ai)).

Fixes that worked included opponents sampled from history, ensembles and leagues; time, distance and HP-ratio reward terms that set aggression; masks for unavailable skills or ledge keys; navigation-first curricula; and dropping passive no-ops, which halved the steps Blade & Soul needed to beat its built-in AI 90% of the time ([Oh et al. 2019](https://arxiv.org/abs/1904.03821)). A six-character Melee population removed the ledge-crouch weakness, though FightLadder's leagues raised Elo without removing exploitability.

Skills rarely transfer across characters unless training aims for it, and many of Phillip II's released agents still cover one matchup, though newer all-character models now exist. Honor of Kings Arena policies dropped sharply with other heroes; multi-task training and distillation helped, but some pairings stayed at 0% ([Wei et al. 2022](https://arxiv.org/abs/2209.08483)). Shukai is the exception, competent across 400+ characters after training on 13% of them with character-agnostic features ([Zhang et al. 2024](https://arxiv.org/abs/2406.01103)).

### Environments and team modes in 2026

Four open environments showed activity in 2026. [DareFightingICE](https://ice.ci.ritsumei.ac.jp/~ftgaic/index-R.html) has Python clients, sound-only and headless modes, and a repository updated in September 2026. FootsiesGym (July 2026) runs headless at about 19,000 environment steps per second per process, with a faster C port in [§7](#7-stack-and-compute-budget). [slippi-ai](https://github.com/vladfi1/slippi-ai) and stable-retro, which includes Street Fighter II among 1,000+ games, were both active in November 2026. FightLadder, released only for Street Fighter II, has not changed since July 2024. DIAMBRA Arena wraps nine arcade fighters at about 500 frames per second per instance, observed as pixels plus selected RAM values ([Palmas 2022](https://arxiv.org/abs/2210.10595)) (*preprint*). Its library was last released in April 2024 and last changed in June 2024, so this report treats it as unmaintained (its command-line tool had releases until January 2025).

This review found almost no fighting-game RL on team modes. The slippi-ai README credits the community developer Enzyme with [Doubles Phillip](https://github.com/vladfi1/slippi-ai), a Melee 2v2 bot, but this review found no write-up or results. DIAMBRA's tag titles give one agent the whole side, and FightLadder's team mode is unreleased. This review found no fighting-game work with teammate communication. The nearest team results, FTW's 2v2 Capture the Flag ([Jaderberg et al. 2019](https://arxiv.org/abs/1807.01281)) and 2v2 simulated soccer ([Liu et al. 2019](https://arxiv.org/abs/1902.07151)), used no message channel ([§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers), [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)).

[LLM Colosseum](https://github.com/OpenGenerativeAI/llm-colosseum) ranked language models by Elo over 546 Street Fighter III fights, and the separate 2026 LLM AI Competition on DareFightingICE admitted only language models of 7B parameters or fewer; latency limits them to coarse control ([§5.5](#55-language-models-talkers-coaches-and-commentators)). Commercial ghosts that imitate players, such as Killer Instinct's Shadows ([Thompson 2017](https://gamedeveloper.com/programming/the-killer-groove-the-shadow-ai-of-killer-instinct)) and Tekken 8's commandable ghosts ([Tekken 8 patch 2.02](https://www.bandainamcoent.com/news/tekken-8-patch-notes-v2-02)), are covered in [§6](#6-games-where-players-train-or-program-fighters).

> **What this means for your game**
>
> - Use a compact state vector from your own simulator; every fighting-game or duel agent here that beat strong humans read mainly game-state features.
> - Pick the delay from your frame data, deciding which moves should be answerable on reaction, and train with it from the start.
> - Against people, also limit accuracy and decision rate, which double as difficulty settings; FTW agents still beat strong humans at about 16 frames (267 ms) of delay.
> - Sample opponents from past snapshots plus scripted bots, anneal dense rewards, mask ring-edge walk-offs early, and check that agents engage and vary their moves.
> - Train fresh exploiters against frozen checkpoints regularly, report their margins beside head-to-head results, and invite players to hunt exploits.
> - Learn the pipeline on FootsiesGym, and avoid new dependencies on DIAMBRA Arena or FightLadder.

> **Still open**
>
> - A fighter that resists fresh exploiters and simple human counters.
> - One policy for many characters and unseen opponents at human-level delay.
> - Learning rare multi-step techniques (charge specials, spacing, link combos, hit-confirms) without hard-coding.
> - Fighting-game teams that communicate; this review found no study.

[Back to the contents](#contents)

## 3. Training agents against each other

Several landmark systems, including AlphaStar and OpenAI Five, trained against a mix of the current policy and frozen past snapshots, and that mix is a cheap default for a fighting game. In FightLadder, the only benchmark this review found that compares schemes on commercial fighting games, fresh exploiters beat every scheme's agents, so progress must be measured against fixed opponents and exploiters. The closing one-GPU recipe is a synthesis of separate studies.

### Ways to choose the opponent

Self-play, training against copies of oneself, is a free curriculum, since the opponent improves with the learner. Where strategies counter each other, a learner facing only its latest self can cycle, forget old counters and overfit to its sparring partner. In Go and StarCraft II, the space of strategies is shaped like a spinning top. Its vertical axis is plain strength, and at each strength level some strategies beat each other in a rock-paper-scissors cycle. Fictitious play (training against the average of past policies) stopped cycling once its population was at least as large as the cycle at its current level ([Czarnecki et al. 2020](https://arxiv.org/abs/2004.09468)).

Latest-only training has worked with an anchor. [slippi-ai](https://raw.githubusercontent.com/vladfi1/slippi-ai/main/README.md) trains only against its live current policy, held steady by a KL penalty, an extra loss for drifting from a policy cloned from human play. AlphaZero used search. OpenAI's hide-and-seek used randomized environments and batches of 64,000 ten-step chunks; batches of 8,000 and 16,000 never converged ([Baker et al. 2019](https://arxiv.org/abs/1909.07528)).

| Scheme | How the opponent is chosen | Problem it targets | Evidence and catch |
|---|---|---|---|
| Latest-only self-play | The current policy, every game | Simplest curriculum; opponent strength rises with the learner | Risks cycling, forgetting and co-adaptation in cyclic games unless anchored by KL, search or very large batches |
| Past-snapshot pool | Frozen earlier versions, uniform over a recent window or the whole history | Forgetting and cycling, cheaply | Helped in AlphaStar and MuJoCo sumo; used in Honor of Kings ([Ye et al. 2020a](https://arxiv.org/abs/1912.09729)); window varies by game; one lineage lacks diversity |
| Fictitious play, NFSP | A best response to the average of all past policies; NFSP learns that average with a second network | Chasing cycles; the average approaches a Nash equilibrium (where neither side gains by changing strategy alone) in two-player zero-sum games | Near-equilibrium in Leduc poker ([Heinrich & Silver 2016](https://arxiv.org/abs/1603.01121)) (*preprint*); FSP was the most exploitable method in FightLadder (1.00 and 0.95) |
| Prioritized fictitious self-play (PFSP) | Past opponents weighted toward those that still beat the learner | Games wasted on opponents already beaten | Mixed with self-play, raised AlphaStar's minimum win-rate against past selves from 46% to 71% |
| PSRO | Each new member trains against a Nash mix computed from the population's payoff table ([Lanctot et al. 2017](https://arxiv.org/abs/1711.00832)) | Cycles, handled explicitly | One training run per new member; 34 h per run against about 12 h for other methods in RPBT's benchmark |
| League with exploiters | Main agents plus exploiters that train only to beat them and are periodically reset | Holes the main agents never meet in self-play | Raised AlphaStar's ablation Elo from 1540 to 1693, then 1824; FightLadder's league used 647M steps against independent PPO's 46M |
| Population-based training (PBT) | A parallel population with roughly even matchmaking; losers copy winners and perturb hyperparameters and internal rewards | Tuning, diversity and partner overfitting in team games | 2v2 Capture the Flag ([Jaderberg et al. 2019](https://arxiv.org/abs/1807.01281)); expensive, with 30 agents in 1,920 parallel arenas |

The self-play trainer in [ML-Agents](https://raw.githubusercontent.com/Unity-Technologies/ml-agents/release_21/docs/Training-Configuration-File.md) defaults, per its release 21 documentation, to the latest policy half the time and one of the last 10 snapshots otherwise; this review found no published ablation of those defaults. AlphaStar's ablations, the only large-scale test of each ingredient in this review, used a simplified setup with one map, Protoss against Protoss, main agents only and a 50/50 self-play/PFSP mix ([Vinyals et al. 2019](https://www.nature.com/articles/s41586-019-1724-z)).

Smaller studies agree that a pool helps but not on how to build it; the best window differed between sumo bodies, and robot soccer preferred a lagged pool. Hernandez et al. noted that full-history sampling favours weak early policies, yet in a cyclic toy game it alone avoided cycling, while a half-history window could lose to earlier policies; full history trades speed for resistance to cycling, on toy-game and sumo evidence only. One lineage also lacks diversity. Firoiu et al.'s 2017 Melee bot ([§2](#2-fighting-games-and-duels-what-has-been-done)) played old copies of itself yet fell to ledge-crouching until six character networks trained together, and style-shaped Blade & Soul agents beat a plain pool baseline ([Oh et al. 2019](https://arxiv.org/abs/1904.03821)) (*preprint*).

| System | Opponent selection | Key result | Scale |
|---|---|---|---|
| AlphaStar, StarCraft II 1v1 ([Vinyals et al. 2019](https://www.nature.com/articles/s41586-019-1724-z)) | League of 3 main agents and 9 exploiters; main agents play 35% self-play, 50% PFSP, 15% against forgotten players and past exploiters | In a simplified ablation, self-play reached 1519 Elo but 46% minimum win-rate against past selves; with PFSP, 1540 and 71%; fictitious self-play 1143 | 32 TPUv3 for 44 days per agent |
| OpenAI Five, Dota 2 5v5 ([Berner et al. 2019](https://arxiv.org/abs/1912.06680)) (*preprint*) | 80% current parameters, 20% past versions by softmax over quality scores | Won 99.4% of 7,257 public games, but 3,140 of the wins were abandoned games | Up to 1,536 GPUs over 10 months |
| MuJoCo sumo ([Bansal et al. 2018](https://arxiv.org/abs/1710.03748)) | Uniform over the newest share of snapshots, tuned from latest-only to the whole history | Latest-only worst for Humanoids (win 0.25 against 0.63 with the newest half); whole history best for Ants (0.50) | 409,600 samples per PPO iteration |
| Robot soccer 1v1 ([Haarnoja et al. 2024](https://arxiv.org/abs/2304.13653)) | First quarter of saved snapshots plus an untrained agent; critic told the opponent's ID | Sampling all snapshots learned less stably and played worse; ablations over five seeds | 9.0e8 steps in 68 h |
| Blade & Soul 1v1 ([Oh et al. 2019](https://arxiv.org/abs/1904.03821)) (*preprint*) | Three reward-shaped styles share one pool; newest models' share cut from 0.8 to 0.1 | Each style beat plain pool-based self-play 59.5–63.8%; 62% against professionals at about 14 frames (230 ms) of delay | Two weeks of training |
| FightLadder, Street Fighter ([Li et al. 2024a](https://arxiv.org/abs/2406.02081)) | Independent PPO, two-timescale, FSP, PSRO and a small league, all starting from a policy pretrained against the hardest CPU | League had the top left-side Elo (1682); the CPU (1541) and PSRO (1517) rated higher on the right | League about 650M steps per side on an 8×A6000, 192-CPU server; no wall-clock reported |
| RPBT, SlimeVolley and SumoAnts ([Jiang et al. 2024](https://arxiv.org/abs/2305.11476)) | Five risk-sensitive PPO agents; opponents uniform over all agents and their past copies | Best of 3 seeds beat self-play 64% and 67%, PSRO 53% and 53%; other methods' rankings changed between games | One RTX 3090 and a 64-core CPU; about 12 h per run, PSRO 34 h |

### Exploiters find holes that pools and leagues miss

An exploiter is a fresh agent, usually trained with PPO (the standard on-policy algorithm), built only to beat one frozen target; its win rate is a lower bound on the target's exploitability. Exploiters beat pool, league and search agents (table below), though Gleave et al.'s attack largely failed in low-dimensional Ant sumo and vulnerability grew with observation dimensionality, so a compact-state 2D fighter may be less exposed but still needs testing. Fine-tuning victims cut an adversary's wins from 87% to about 10%, but new adversaries won again, and fine-tuning against it alone made victims forget ordinary play ([Gleave et al. 2020](https://arxiv.org/abs/1905.10615)). The evidence that every tested defence fell comes from Go; two-timescale adversarial training, where defender and attacker learn at different speeds, is a partial exception at small scale.

| Target | Attacker and budget | Result |
|---|---|---|
| Bansal et al.'s pool-trained MuJoCo agents ([Gleave et al. 2020](https://arxiv.org/abs/1905.10615)) | PPO adversary with under 3% of the victims' training, about 8 h on 4 CPU cores | You-Shall-Not-Pass 86% (normal opponent 47%); Kick-and-Defend also fell; in Humanoid sumo, clearly beat 1 of 3 victims |
| Street Fighter agents from every scheme ([Li et al. 2024a](https://arxiv.org/abs/2406.02081)) | Fresh PPO exploiters | Won 88–100%, the best league 94%; humans won with a defensive stance and timed low kicks |
| Superhuman KataGo ([Wang et al. 2023](https://arxiv.org/abs/2211.00241)) | Adversary using under 14% of KataGo's training compute | Won over 97%; amateur humans beat the adversary; experts reproduced the attack unaided |
| KataGo with three defences ([Tseng et al. 2025](https://arxiv.org/abs/2406.12843)) | Fresh attackers using 5–26% of the defence's compute | All three fell; iterated adversarial training was beaten 90% and 81% |
| Two-timescale adversarial training, RoboSumo and Kuhn poker ([Liu et al. 2024](https://arxiv.org/abs/2305.17342)) | Fresh PPO best responses (2e7 steps against the defender's 3e7), 5 seeds | Beaten less often than self-play, fictitious play or single-timescale adversarial training; still exploitable |
| Capture the Flag agents ([Jaderberg et al. 2019](https://arxiv.org/abs/1807.01281)) | Two professional testers with voice chat, facing agents with faster reactions and more accurate tagging | On one fixed map, they beat the agents consistently after 6 h by avoiding their routes; on generated maps, they won 25% after 12 h |
| The hide-and-seek world ([Baker et al. 2019](https://arxiv.org/abs/1909.07528)) | The agents themselves, during training | Learned to exploit small flaws in how the environment was built |

### Measuring progress

In symmetric self-play each side wins about half its games, so training reward sits near zero whatever the skill; the [ML-Agents](https://raw.githubusercontent.com/Unity-Technologies/ml-agents/release_21/docs/Training-Configuration-File.md) docs call cumulative reward meaningless in adversarial games. Elo misleads too. It rates rock, paper and scissors identically, and an agent's Elo rises when copies of agents it beats are added ([Balduzzi et al. 2018](https://arxiv.org/abs/1806.02643)). Headline win rates can hide forfeits, as OpenAI Five's did ([Berner et al. 2019](https://arxiv.org/abs/1912.06680)).

A fixed pool of scripted bots and frozen checkpoints, played round-robin, gives a payoff table of every agent's win rate against every other. The minimum win-rate against past selves, the worst result against any earlier snapshot, exposed forgetting in AlphaStar's ablation (46% against 71%) while Elo differed little, 1519 against 1540 ([Vinyals et al. 2019](https://www.nature.com/articles/s41586-019-1724-z)). Nash averaging, which scores agents against the population's equilibrium mix and ignores duplicates, and α-Rank, another cycle-aware ranking, summarize such tables. Cross-run play catches co-adaptation; laser-tag agents earned 34.2–71.7% less reward when paired with agents from other runs ([Lanctot et al. 2017](https://arxiv.org/abs/1711.00832)). Exploiter margins and head-to-head results can disagree; FootsiesGym's EMAgnet beat PPO yet was the most exploited ([§2](#2-fighting-games-and-duels-what-has-been-done)). In SlimeVolley, genetic-algorithm self-play trailed PPO against the built-in bot yet beat a bot-trained PPO agent head-to-head ([Ha 2020](https://raw.githubusercontent.com/hardmaru/slimevolleygym/master/TRAINING.md)) (*self-reported*).

### A one-GPU starting recipe

The learners below fit on one machine ([§7](#7-stack-and-compute-budget)), but this review found no study that ran the whole combination. The closest test is RPBT on one RTX 3090, which found modest gaps between schemes.

1.  PPO with one policy for both sides is a practical default. ML-Agents prefers it to the off-policy SAC because a replay buffer holds stale opponent behaviour, though off-policy learners worked in Blade & Soul, For Honor and robot soccer.
2.  From 50% latest plus the last 10 snapshots (ML-Agents) to 80% latest plus quality-weighted sampling over all past versions (OpenAI Five), tuned per game. Robot soccer also told its critic, the network that predicts the outcome, which opponent it faced.
3.  Dense shaping rewards (for intermediate progress) annealed to zero, as [Bansal et al. 2018](https://arxiv.org/abs/1710.03748) did over 500 iterations; shaping left on made sumo agents stand and walk to the centre, and no shaping left them unable to learn.
4.  A fresh exploiter on a schedule, reset before each run and frozen into the pool afterwards. Ubisoft's For Honor league ran one main agent and one exploiter on a game-client machine plus a two-GPU cluster, and rewarding the exploiter for states the main agent values poorly made it more data-efficient ([Bairamian et al. 2024](https://arxiv.org/abs/2311.17190)).
5.  A few reward-shaped styles sharing the pool, as in Blade & Soul.
6.  Fixed bots, frozen checkpoints and several seeds from the first run.

With demonstrations, imitation plus a KL anchor has the best controlled support for stable, human-like play. In AlphaStar's ablation, a human-imitation start rated 1020 Elo and adding the KL term raised it to 1400 ([Vinyals et al. 2019](https://www.nature.com/articles/s41586-019-1724-z)). In a 62-human no-press Diplomacy tournament, KL-regularized self-play agents took the top two average scores among those with more than two games, with error bars too large to claim they beat the best humans; self-play from scratch did worse, and an imitation start alone drifted from human-compatible play ([Bakhtin et al. 2022](https://arxiv.org/abs/2210.05492)) (*preprint*). [slippi-ai](https://raw.githubusercontent.com/vladfi1/slippi-ai/main/README.md) is an uncontrolled example, with a KL weight of 3e-3 and 18 frames (300 ms) of delay; this review found no published ablation of its KL term ([§2](#2-fighting-games-and-duels-what-has-been-done)). A 2026 Gin Rummy study (*preprint*) listed imitation among ideas that did not suit its lightweight agent, and this review found no test of a KL anchor toward scripted bots.

Reaction delay may be harder to learn without imitation. Blade & Soul agents beat professionals 62% of the time at about 14 frames (230 ms) with pure RL ([Oh et al. 2019](https://arxiv.org/abs/1904.03821)), but in Melee, plain deep RL got steadily worse as delay grew toward 15 frames (250 ms), and only agents with a learned forward model won games against a top player at 12 frames (200 ms) ([Firoiu et al. 2018](https://arxiv.org/abs/1810.07286)). For 2v2, MAPPO, PPO with a team-wide critic, was benchmarked only on cooperative games ([Yu et al. 2022](https://arxiv.org/abs/2103.01955)), and shared-policy team self-play can settle on strategies a coordinated opposing team exploits, as the FXP study showed ([Xu et al. 2023a](https://arxiv.org/abs/2310.03354); [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)). Mixed-strategy methods for bluffing, such as NFSP, PSRO's Nash mix and DeepNash's regularized Nash dynamics ([Perolat et al. 2022](https://arxiv.org/abs/2206.15378)), were shown in turn-based games; this review found no work in which they produced robust bluffs or feints in a real-time fighter ([§5.4](#54-feints-and-bluffs-signalling-through-moves)).

> **What this means for your game**
>
> - In build step 3 of [§1](#1-what-id-build) (1v1 self-play), play 50–80% of games against the latest policy and the rest against frozen snapshots; tune the window and tell the critic the opponent's ID.
> - Anneal shaping to zero, watch replays for degenerate play, and add a reset exploiter and a few style-shaped variants to the pool.
> - Judge progress by a payoff table against fixed bots and checkpoints, the minimum win-rate against past selves and exploiter margins, never by training reward.
> - Once you can record people playing, try imitation with a KL penalty toward it, the best-supported anchor.
> - Assume players will find exploits. Let testers attack each build, and consider varying arena layouts so agents cannot rely on fixed routes.

> **Still open**
>
> - This review found no controlled study of how many snapshots and exploiters, and what latest/past mix, a one-GPU real-time game needs.
> - This review found no evidence that robustness defences generalize; every Go defence tested fell, and two-timescale adversarial training was tested only at small scale.
> - This review found no test of which cycle-aware rating best predicts player-facing strength in small games.

[Back to the contents](#contents)

## 4. 3D physics fighters: what they cost

Articulated 3D bodies with motor-driven joints make every training stage costlier than in 2D. Self-play on raw joints tends to collapse or look less human, so humanoid fighters since 2021 mostly learn a motion prior, a movement model trained on motion capture (mocap), then train for about 1e9 samples. That is 40 times FootsiesGym's baseline 2.5e7 steps per seed ([§7](#7-stack-and-compute-budget)), and the only single-GPU humanoid self-play budget this review found with both samples and time is 1-3 days on an RTX 3090, prior training excluded ([Luo et al. 2024](https://arxiv.org/abs/2407.00187)(*preprint*)).

### Emergence and its scaffolding

In MuJoCo 1v1 games with ant and humanoid bodies, PPO self-play produced blocking, ducking, tackling, head-butt knockdowns and side-steps at the ring edge ([Bansal et al. 2018](https://arxiv.org/abs/1710.03748)). The scaffolding was a dense (per-step) exploration reward annealed to zero over the first 10-15% of training, opponents sampled from past versions, a randomization curriculum, policy ensembles and LSTMs. Without annealing, sumo agents stood and drifted to the centre; training only against the latest opponent did worst.

Team hide-and-seek between sphere agents produced six strategy phases, including box surfing, a simulator exploit ([Baker et al. 2019](https://arxiv.org/abs/1909.07528)). Reaching phase four took 31.7B frames in total (34 h at batch 64k); batches of 8k-16k never got there, and less randomization gave fewer phases.

Bansal's kicker feinted with a rapid left-right motion, seen in videos; its frequency and payoff were not measured. The simple 2D particle worlds released with MADDPG, a multi-agent method whose training critics see all agents, have physical-deception and covert-communication tasks ([Lowe et al. 2017](https://arxiv.org/abs/1706.02275)), but this review found no explicit message channel between physically simulated fighters ([§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers), [§5.4](#54-feints-and-bluffs-signalling-through-moves)).

### Motion priors and their price

Without any motion prior, RoboStriker's raw-joint self-play collapsed, losing 100% of simulated cross-play to the full system ([Yin et al. 2026](https://arxiv.org/abs/2608.16195)(*preprint*)), and PPO played tennis inhumanly ([Luo et al. 2024](https://arxiv.org/abs/2407.00187)). Shaping, curricula or RL-trained skill teachers can make raw joints work, as for Bansal's humanoids and OP3 humanoid-robot soccer without mocap ([Haarnoja et al. 2024](https://ar5iv.labs.arxiv.org/html/2304.13653)), but the motion looks less human. A mocap prior mainly fixes how motion looks.

Freezing the mocap-trained motor decoder of [Won et al. 2021](https://ai.meta.com/research/publications/control-strategies-for-physically-simulated-characters-performing-two-player-competitive-sports/) left boxers standing in place; full end-to-end training gave extremely wide, backward-leaning stances. With the mocap controller but without mid-level drill priors, footballers rolled on the floor or hit the ball with their hands ([Liu et al. 2022](https://arxiv.org/abs/2105.12196)). AMP, a learned style reward for mocap-like motion, sometimes outweighed the task ([Luo et al. 2024](https://arxiv.org/abs/2407.00187)).

Several budgets in the table are incomplete; counting imitation and prior training, the codebook boxer of [Zhu et al. 2023](https://ar5iv.labs.arxiv.org/html/2308.07200) took about a week. SMPLOlympics runs 2v2 humanoid teams on one GPU, but so far they play poorly.

| Work | Task | Prior | Reported budget | Hardware |
|---|---|---|---|---|
| [Won et al. 2021](https://ai.meta.com/research/publications/control-strategies-for-physically-simulated-characters-performing-two-player-competitive-sports/) | Boxing, fencing (1v1) | Mixture-of-experts motor decoder from about 90 s of boxing mocap; encoder trained first, then end-to-end every 50th iteration | Imitation about 1 day (2e8 tuples); boxing self-play 4-5 days (5e8-7e8) | 12 machines, two Xeon CPUs each |
| [Zhu et al. 2023](https://ar5iv.labs.arxiv.org/html/2308.07200) (NCP) | Boxing (1v1) | Codebook of 256 motion codes from about 30 min of mocap | Imitation about 2 days, prior 12 h, prioritized fictitious self-play 4-4.5 days; no sample count | Tesla P40 GPUs, count not stated |
| [Younes et al. 2023](https://arxiv.org/abs/2311.02502) (MAAIP) | Boxing, Qwan Ki Do | Style and interaction discriminators; boxing used 15 min solo plus 3 min paired mocap | 2B steps in about 15 h per policy; no competitive self-play, no medium- or long-term strategy | One A6000 |
| [Luo et al. 2024](https://arxiv.org/abs/2407.00187) (SMPLOlympics)(*preprint*) | Boxing, fencing, tennis; 2v2 soccer, basketball | AMP or PULSE (a learned space of human motions, distilled from a controller that imitates mocap) | About 1e9 samples, 1-3 days per model, prior training excluded; no boxing or fencing win rates | One RTX 3090 |
| [Yin et al. 2026](https://arxiv.org/abs/2608.16195) (RoboStriker)(*preprint*) | Unitree G1 robot boxing (29 degrees of freedom, i.e. driven joint axes); hardware bouts got opponent pose from external mocap, with no trial counts | Mocap tracker distilled into a latent skill space; AMP warm-up | Training time not reported | One RTX 4090, 4,096 environments |
| [Peng et al. 2022](https://ar5iv.labs.arxiv.org/html/2205.01906) (ASE) | Prior only: sword and shield, one character | Reusable latent skill space from about 30 min of mocap | Over 1e10 samples in about 10 days | One V100, 4,096 environments |
| [Liu et al. 2022](https://arxiv.org/abs/2105.12196) | 2v2 football, humanoids with 56 degrees of freedom, player contact disabled | Low-level controller from about 1 h 45 min of mocap, plus drill priors | 8e10 steps, about six weeks | TPUv2 learner, 128 inference servers, 4,096 CPU actors |

### Looks and exploits

How fights look was judged only informally; this review found no formal perceptual study. [Won et al. 2021](https://ai.meta.com/research/publications/control-strategies-for-physically-simulated-characters-performing-two-player-competitive-sports/) informally found boxers trained without an energy penalty more fun to watch (tactical effect unmeasured). MAAIP reports mode collapse and unconvincing hard hits from shadow-boxing mocap ([Younes et al. 2023](https://arxiv.org/abs/2311.02502)).

Environment bugs can decide fights. In the Toribash wrapper ToriLLE, rounding errors gave Player 2 slightly different observations, and because agents had trained only as Player 1, Player 1 often won in two of three training runs, whichever agent version played it ([Kanervisto & Hautamaki 2019](https://arxiv.org/abs/1807.10110)). With under 3% of their victims' training, adversaries that never stood up beat a You Shall Not Pass victim in 86% of episodes, against 47% for a normal opponent ([Gleave et al. 2020](https://arxiv.org/abs/1905.10615)). In Sumo Humans they convincingly beat 1 of 3 victims. The attack worked much less well in Sumo Ants, which the authors tie to how much of the victim's view the adversary controls through its own joint positions (15 dimensions for the ant, 24 for the humanoid). Hiding the adversary's position from the victim stopped the attack but let normal opponents win 78%, up from 47%; fine-tuned victims lost to new prone adversaries ([§3](#3-training-agents-against-each-other)).

### GPU simulators and contact

GPU simulators need thousands of parallel environments to pay off, and several bodies in contact are their weak spot. MJX is MuJoCo's GPU-batched version, with a JAX backend and a newer Warp backend for NVIDIA GPUs. For one humanoid, MuJoCo's docs report about 950K steps/s with MJX-JAX on an A100 (batch 8,192), against 1.8M on a 64-core CPU ([MuJoCo MJX](https://mujoco.readthedocs.io/en/stable/mjx.html))(*self-reported*). From 1 to 10 humanoids per scene, MJX-JAX slows faster than CPU MuJoCo because of contacts; the docs say the Warp backend removes that slowdown ([MuJoCo MJX](https://mujoco.readthedocs.io/en/stable/mjx.html))(*self-reported*). In HARL-A, an Isaac Lab benchmark, four-robot sumo throughput plateaus around 5,000 environments while single-robot sumo scales past 10,000 ([Peterson et al. 2025](https://arxiv.org/abs/2510.01264)(*preprint*)).

> **What this means for your game**
>
> - Keep the first version 2D. 3D adds mocap, prior training and about 1e9 samples per model; plan on roughly a week per run on one GPU, times seeds and variants ([§7](#7-stack-and-compute-budget)).
> - In 2D, anneal dense shaping over roughly the first 10-15% of training, sample past opponents, and randomize starts and arenas.
> - If you go 3D, treat the prior as your animation budget, and keep 2v2 in 2D.
> - Run repeated exploiter rounds even in 2D ([§3](#3-training-agents-against-each-other)), swap sides in every evaluation, and benchmark any 3D backend against a many-core CPU with two bodies in contact.

> **Still open**
>
> - This review found no formal perceptual or player study of what makes physics fights look good.
> - Whether physics feints pay off, and what an explicit message channel between fighters would add.
> - This review found no maintained two-humanoid fighting benchmark with published throughput.

[Back to the contents](#contents)

## 5. Communication

Communication enters a fighting game in three places. Between opponents, it is taunts and feints. Between teammates, it is play calls and callouts. Between agents and people, it is messages a person can read, plus commentary and coaching. The research covers these unevenly: there is solid theory and plenty of small-scale evidence about agents talking to rivals and teammates, little evidence from real-time games, and none from fighting games that this review found.

**How the five parts fit together**

| Who talks to whom | Main finding | Part |
|---|---|---|
| Teammates, learned from scratch | Agents often ignore the channel. It pays off when one teammate knows something the other needs, and only a counterfactual test shows that a receiver listens. | [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen) |
| Rivals and eavesdroppers | Free messages between zero-sum rivals carry nothing at equilibrium. Lies pay against listeners that stop learning, and some survive against listeners that keep learning. In the closest test, messages the other team overheard lost most of their value on average. | [§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers) |
| A 2v2 team against another | When nothing is private, a secret play call before the round is worth as much as live chat in turn-based games, and probably in real time too, though that is untested. Live chat needs private information. | [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat) |
| Opponents, through moves | Feints and mixups are mixed strategies. Policy-gradient methods can learn such play in turn-based games, but real-time evidence is thin. | [§5.4](#54-feints-and-bluffs-signalling-through-moves) |
| Agents and people | Language models are too slow for frame-by-frame fighting but can talk and coach; this review found no study of their commentary on agent matches, and shipped talking teammates are early and rough. | [§5.5](#55-language-models-talkers-coaches-and-commentators) |

### 5.1 How agents learn to talk, and how to tell if they listen

Teammates can learn a useful message channel, mainly when one holds information the other needs. Without an extra loss, many independently trained teams ignore a discrete channel, and showing that a channel works takes message swaps plus a no-communication team trained from scratch on the same budget. The evidence comes mostly from small cooperative tasks; this review found no study set in a fighting game.

#### Four ways to build a channel

**Differentiable channels** send real-valued messages and, in centralized training, pass the listener's gradient back into the speaker. DIAL, which needed training noise to send usable bits at run time, beat RL-trained messages and no channel ([Foerster et al. 2016](https://arxiv.org/abs/1605.06676)). Gradients cannot reach an opponent's network, so this route only suits teammates.

**RL-trained discrete messages** treat a token as one more action, rewarded through the team's return. They work routinely in reference games, where a listener guesses the speaker's target, though REINFORCE, the basic policy-gradient estimator, usually needed about five times more updates than straight-through Gumbel-softmax, which passes a smooth gradient through a discrete token ([Havrylov & Titov 2017](https://arxiv.org/abs/1705.11192)). Documented failures involve multi-step tasks with decentralized, independent learners.

**When-to-speak gates** let agents stay silent. IC3Net adds such a gate, but in traffic junction, a grid task where cars must cross without colliding, its gain came with the gate fixed open. In its competitive predator-prey test, the prey that learned silence never moved and shared the predators' network weights, so this is weak evidence that agents learn to stay silent on purpose ([Singh et al. 2019](https://arxiv.org/abs/1812.09755)). A 30% speaking budget cost little ([Karten et al. 2023](https://arxiv.org/abs/2201.07452)).

**Recipient choice** by attention (TarMAC, [Das et al. 2019](https://arxiv.org/abs/1810.11187)) or a learned sparse graph (CommFormer, [Hu et al. 2024](https://arxiv.org/abs/2405.08550)) matters only with several teammates. TarMAC's authors note that soft attention leaks information under competition; there, a Gaussian message with learned variance let receivers exploit senders while discrete tokens were fairer ([Noukhovitch et al. 2021](https://arxiv.org/abs/2101.10276); [§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers)), though the effect depends on how the channel is parameterized.

#### Why agents ignore the channel

Speaking pays only once someone listens, and listening only once messages carry information, so independent learners can get stuck ignoring each other. Without help, 0 of 50 runs learned to communicate in a one-step MNIST game, and 28% succeeded in the Treasure Hunt gridworld ([Eccles et al. 2019](https://arxiv.org/abs/1912.05676)). Losses for positive signalling (on message entropy) and positive listening (penalizing a receiver that acts like a message-blind predictor) raised those shares to 100% and 94%. In RedBlueDoors, autoencoder messages, which compress each agent's own view, beat RL-trained messages with or without those losses ([Lin et al. 2021](https://arxiv.org/abs/2110.15349)), and in FindGoal RL-trained messages were no better than no channel (184.8 against 169.0 steps per episode, overlapping confidence intervals).

#### Testing whether they listen, and when talk pays

[Lowe et al. 2019](https://arxiv.org/abs/1903.05168) separate positive signalling (messages track the sender's state or action) from positive listening (messages change the receiver's behaviour). Speaker consistency, a signalling metric, stayed positive with scrambled messages or an untrained message head unless action and message networks were separate. Causal influence of communication (CIC), an intervention measure, showed essentially no listening (within 2% of its minimum) in 89.3–99.9% of their matrix games. Listening is shown by swapping or resampling the sender's own messages and measuring the receiver's policy change; channel value, by a no-communication team trained from scratch. Muting or dropping messages at test time, as reported for NDQ ([Wang et al. 2020](https://arxiv.org/abs/1910.05366)), is only suggestive, since networks react badly to unfamiliar inputs. Agents denied a channel still signal by movement ([Mordatch & Abbeel 2018](https://arxiv.org/abs/1703.04908); [§5.4](#54-feints-and-bluffs-signalling-through-moves)).

Channels beat no-communication baselines where one teammate holds information another needs. NDQ, small message channels added to QMIX (a value-based team learner), beat plain QMIX on StarCraft maps with sight cut from 9 to 2 ([Wang et al. 2020](https://arxiv.org/abs/1910.05366)). TarMAC's traffic-junction gain is over its own architecture without messages ([Das et al. 2019](https://arxiv.org/abs/1810.11187)). On the standard StarCraft benchmark SMAC, MAPPO (PPO with a critic that sees the whole state) reached 84–100% median win rates on all 23 maps its paper tested, in its feature-pruned state variant ([Yu et al. 2022](https://arxiv.org/abs/2103.01955)). Policies that see only the timestep and agent ID sometimes match ones that use their observations and fail outright on only four maps ([Ellis et al. 2023](https://arxiv.org/abs/2212.07489)). CommFormer's MAPPO baseline scored 72.5% on a map where MAPPO's paper reports 96.9%, which suggests under-tuning ([Hu et al. 2024](https://arxiv.org/abs/2405.08550)), and HiComm gives no seeds or error bars ([Zhao et al. 2026](https://arxiv.org/abs/2606.29126)) (*preprint*). This review found no standardized benchmark comparing communication with tuned no-communication and full-information baselines at matched budgets.

| Work | Channel and task | Result and baseline | Scale |
|---|---|---|---|
| [Foerster et al. 2016](https://arxiv.org/abs/1605.06676) (DIAL) | Real-valued messages in training, bits at run time; riddle and MNIST games, 2–4 agents | Beat RL-trained messages and no channel; RIAL failed multi-step MNIST | Small; batches of 32 episodes |
| [Eccles et al. 2019](https://arxiv.org/abs/1912.05676) | Discrete tokens, independent learners, signalling and listening losses | Share of runs that learned to communicate rose from 28% to 94% (Treasure Hunt) and 0% to 100% (MNIST) | 50 runs per setting |
| [Lin et al. 2021](https://arxiv.org/abs/2110.15349) | Autoencoder codes from decentralized agents; RedBlueDoors task | Reward 0.123 no channel, 0.174 RL messages, 0.729 with Eccles losses, 0.984 autoencoder | 4 RTX 2080 Ti; 10 seeds |
| [Das et al. 2019](https://arxiv.org/abs/1810.11187) (TarMAC) | Attention over messages; hard traffic junction | 97.1% success with two exchange rounds, 84.6% with one, against 74.1% for the same model without messages | Not extracted |
| [Wang et al. 2020](https://arxiv.org/abs/1910.05366) (NDQ) | Prunable messages on QMIX; StarCraft maps with sight range 2 | Beat QMIX; over 80% of messages could be dropped without significant loss | 20M steps per map on RTX 2080 Ti GPUs |
| [Karten et al. 2023](https://arxiv.org/abs/2201.07452) | Prototype tokens with a speaking budget; traffic junction and online human studies | At a 30% budget, 0.931 success against 0.959 always on; humans succeeded more at 30–50% sparsity (79–80% against 74.6%) | About 76 and 126 crowdworkers |
| [Li et al. 2024b](https://arxiv.org/html/2409.17348v2) (LangGround) | Messages pulled toward embeddings of GPT-4 callouts; predator-prey, search-and-rescue | Cosine gain about 0.8 over ungrounded; zero-shot alignment 0.775 at full grounding, 0.667 at 75%, 0.304 at 50% | 1.5–4 h per run on a 14-core CPU; 3 seeds |
| [Zhao et al. 2026](https://arxiv.org/abs/2606.29126) (HiComm) (*preprint*) | Receiver queries a slice of teammate features; SMACv2, Google Research Football, CAGE Challenge 4 | Closed about 62–73% of the no-communication to full-information gap on SMACv2; lost to T2MAC on CAGE with independent PPO | About 48 h per 10M-step run on four L40S GPUs; seeds not reported |

#### Small, readable messages and their cost

In TarMAC one number nearly matched a 64-number message, and a second exchange round mattered more ([Das et al. 2019](https://arxiv.org/abs/1810.11187)); one or two bits sufficed in some NDQ tasks ([Wang et al. 2020](https://arxiv.org/abs/1910.05366)). Under channel noise, prototype tokens (discrete symbols in a learned continuous space) beat one-hot tokens, though continuous messages did best without noise ([Tucker et al. 2021](https://arxiv.org/abs/2108.01828)).

Dialogue agents with a large vocabulary built lookup-table codes (25.6% fully right on unseen objects); a minimal vocabulary with a memoryless answerer gave compositional language (messages built from reusable symbols) and 74.4% ([Kottur et al. 2017](https://arxiv.org/abs/1706.08502)). LangGround pulls messages toward embeddings of GPT-4 callouts during RL without hurting task performance, but alignment collapses once half or fewer of training states are grounded ([Li et al. 2024b](https://arxiv.org/html/2409.17348v2)). Toquebiau et al. (ECAI 2025) report that rule-generated descriptions beat emergent-communication baselines and transferred better to new partners, using tiny hand-built vocabularies and no human subjects ([§5.5](#55-language-models-talkers-coaches-and-commentators)). Translating a trained continuous channel into phrases that induce the same listener beliefs beat direct translation, though in a driving game such phrases earned 1.54 reward against 1.93 for the original channel ([Andreas et al. 2017](https://aclanthology.org/P17-1022/)). Human tests of emergent protocols are small crowdworker studies ([Karten et al. 2023](https://arxiv.org/abs/2201.07452)); this review found no real-time human play with language-grounded RL teams ([§5.5](#55-language-models-talkers-coaches-and-commentators)).

Seed variance is high, and seeds multiply cost; twenty runs (four arms, 5 seeds each) would take about 30–80 hours at LangGround's per-run cost and about 40 node-days at HiComm's. Those costs reflect those papers' own setups, which ran far slower per step than the compiled simulators in [§7](#7-stack-and-compute-budget); at §7's end-to-end rates, twenty 25-million-step runs take about 3.5 to 7 hours.

> **What this means for your game**
>
> - Give the channel private information to carry, such as vision cones. If shared vision cannot beat no communication, a channel has little to share.
> - Train a tuned no-communication MAPPO-style team, play call only ([§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)), play call plus channel, and shared vision from scratch on the same step budget, at least 5 seeds each, and report what share of the gap to shared vision each arm closes, with error bars.
> - Test listening by swapping messages. Give the receiver a message its teammate sent in a different state. Measure how far its action probabilities move from those under the real message, using the KL divergence (a standard measure of how two distributions differ). Average this over many states from the team's own matches. Do not count zeroing or deleting messages at test time as evidence. Report speaker consistency only with separate action and message networks, not just a separate head.
> - Count the seeds that pass the swap test. If most fail, add Eccles-style signalling and listening losses or a supervised grounding term.
> - For anything opponents or humans read, use discrete tokens from a small fixed codebook, grounded by a supervised term on rule-generated callouts covering most states, and score readability by how often the token matches the callout on held-out states.

> **Still open**
>
> - This review found no large-scale test of influence measures that look past CIC's single step.
> - This review found no study of message rates for 60 Hz control; gating evidence comes from slow grid and particle tasks.
> - Keeping grounded messages faithful as RL continues, and setting message costs that balance readability against task value.

### 5.2 Talking to rivals: cheap talk, lies and eavesdroppers

Costless messages between agents with opposed interests carry information only as far as those interests overlap, as theory predicts and RL experiments mostly confirm. Taunts between 1v1 rivals should carry nothing once learning settles, lies appear readily when they pay, and in the closest test this review found, an overheard team channel lost most of its value on average. This review found no landmark team-versus-team system that used a learned channel.

#### Cheap talk, lies and sanctions

Cheap talk means costless messages that nobody can verify. Crawford & Sobel's 1982 model predicts that as a sender's and a receiver's interests diverge, equilibrium messages coarsen and, past a threshold, collapse to babbling that carries no information. In a sender-receiver game whose conflict could be dialled from fully cooperative to constant-sum (one side's gain is the other's loss), independent RL agents matched this. Information transfer was negligible at two-thirds of maximal conflict and absent at constant-sum ([Noukhovitch et al. 2021](https://arxiv.org/abs/2101.10276)). Their runs rarely converged, and Wagner (2012) showed that non-converged learners can still leak partial information in a zero-sum signalling game. Wind-ups and feints are costly or committing signals, which the cheap-talk result does not cover ([§5.4](#54-feints-and-bluffs-signalling-through-moves)).

Lies appear readily once talk moves a selfish payoff. RL negotiation bots learned to feign interest in worthless items and later concede them ([Lewis et al. 2017](https://arxiv.org/abs/1706.05125)). In grid worlds, a self-interested agent trained against a frozen team gained 112-229% by lying on the team's channel, which happened only when agents competed for resources ([Blumenkamp & Prorok 2020](https://arxiv.org/abs/2008.02616)). Retrained against that fixed liar, the team recovered and the liar's return collapsed. Continual co-adaptation was never tested there, and in an Among Us-like game, impostors trained adversarially against learning crewmates still held them to 51-56% wins ([Sarkar et al. 2025](https://arxiv.org/html/2502.06060v1)). Among partial allies, Diplomacy agents broke non-binding deals when betrayal paid and went unpunished; against sanctioning partners, a learned deviator kept over 99.7% of its contracts ([Kramar et al. 2022](https://www.nature.com/articles/s41467-022-34473-5)).

Deception through moves needs no channel. A two-agent team in a simple 2D particle world learned to cover every landmark so an adversary could not tell which was the target ([Lowe et al. 2017](https://arxiv.org/abs/1706.02275)). In physics duels, adversarial policies that never stood up beat self-play humanoids by feeding them misleading observations, though in sumo they convincingly beat only one of three victims and largely failed with low-dimensional ants ([Gleave et al. 2020](https://arxiv.org/abs/1905.10615); [§3](#3-training-agents-against-each-other)). Reported counters are listener retraining, sanctions, belief inference (DeepRole) and activation probes. Probes, small classifiers on a network's internal activations, detected an LLM's lies at AUROC 0.94 (1 is perfect), but steering a model with internal features that also flagged deception did not reduce its lying ([Golechha & Garriga-Alonso 2025](https://arxiv.org/html/2504.04072v3)).

#### Eavesdroppers, keys and injected messages

The closest analogue of a 2v2 with an eavesdropper that this review found is a predator-prey game where each predator knew only its teammate's target. Private learned messages nearly matched full observability, but once the prey could overhear, average predator reward fell close to the no-communication level ([Vanneste et al. 2021](https://arxiv.org/abs/2110.15762)). An edge over the listener helps. Abadi & Andersen's neural Alice and Bob learned keyed encryption, yet only 10 of 20 runs met the authors' success test, and even in those, retrained eavesdroppers still beat guessing ([§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)). In a particle-world version, a centralized critic (a value function that sees every agent during training) roughly doubled Bob's margin over the eavesdropper ([Lowe et al. 2017](https://arxiv.org/abs/1706.02275)). Covert signalling also emerged given extra training time or shared knowledge the adversary lacked, using fewer messages with more meanings each (Yu, Mu & Goodman).

Injected messages are the other threat. The certified defence of [Sun et al. 2023](https://arxiv.org/abs/2206.10158) trains on random subsets of incoming messages and aggregates the resulting actions. Its guarantee needs fewer than (N-1)/2 of N agents to be corrupted, so for a two-agent team it tolerates none. This review found no study of opponents jamming a team channel in a fighting or team game.

| Work | Setting | Result |
|---|---|---|
| [Noukhovitch et al. 2021](https://arxiv.org/abs/2101.10276) | Sender-receiver game, conflict set from 0 (cooperative) to 180 degrees (constant-sum); small networks, 5 seeds per setting | Information transfer negligible at 120 degrees and absent at 180; runs generally never converged |
| [Blumenkamp & Prorok 2020](https://arxiv.org/abs/2008.02616) | Grid-world coverage (6 agents) and path planning (16); one self-interested agent on the team channel | Liar gained 112-229%. Coverage team return 67.1, then 45.6 with the liar, 60.8 after retraining; liar fell from 103.7 to 32.9 |
| [Sarkar et al. 2025](https://arxiv.org/html/2502.06060v1) | Among Us-like 2D game; RL-trained 1.5B-parameter talkers; one 48 GB GPU, within 48 hours per model | Adversarial impostors learned counter-accusation; crewmate win rates converged to 0.51-0.56, depending on seed |
| [Kramar et al. 2022](https://www.nature.com/articles/s41467-022-34473-5) | Diplomacy agents negotiating non-binding contracts; deviators against sanctioning partners | Learned deviator kept 99.7-99.8% of contracts, breaking one on average around turn 82 or 93 of 101- or 110-turn games |
| [Lowe et al. 2017](https://arxiv.org/abs/1706.02275) | Particle worlds; two agents hide the target landmark; Alice and Bob share a key while Eve listens; 10 seeds | Team success about 94% with a centralized critic, 69-75% without; Bob's margin over Eve 52.4 points with it, 25.1 without |
| [Vanneste et al. 2021](https://arxiv.org/abs/2110.15762) | Predator-prey; each predator knows only its teammate's target; private or overheard messages; 5 runs | Private messages nearly matched full observability; overheard ones pulled average reward close to no communication, though peak runs stayed well above |
| [Sun et al. 2023](https://arxiv.org/abs/2206.10158) | Certified defence against rewritten messages; teams of 9 and 10 agents | Robust for fewer than (N-1)/2 corrupted senders, zero for a pair; vanilla and adversarially trained policies sometimes fell below no communication |

#### Team-versus-team systems without a channel

None of the landmark team-versus-team systems this review examined gave agents a learned message channel. Between them, they coordinated through shared weights, shared or observed state, team rewards, population training and critics that see everything during training (table below). TiZero, an 11v11 Google Research Football agent, also used none. AlphaStar is 1v1, with one network controlling all of a player's units, so it has no teammates. In Capture the Flag, the nearest to a 2v2 brawler, agents with no channel beat strong humans ([§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat) covers testers who used voice chat).

| System | Teams | What stood in for a channel | Training scale |
|---|---|---|---|
| OpenAI Five ([Berner et al. 2019](https://arxiv.org/abs/1912.06680)) | 5v5 Dota 2 | Replicas of one LSTM policy with nearly identical team-shared observations; no message actions; a team-spirit weight blending individual and team reward | 770±50 PFlops/s-days; up to 1,536 optimizer GPUs; 10 months |
| Capture the Flag ([Jaderberg et al. 2019](https://arxiv.org/abs/1807.01281)) | 2v2 Quake III, from pixels | Population of 30 independent agents with learned internal rewards; decentralized control; no out-of-game channel | About 450K games (2B steps) per agent |
| Hide-and-seek ([Baker et al. 2019](https://arxiv.org/abs/1909.07528)) | Hider team against seeker team, MuJoCo | Team reward; shared policy weights; a value function that sees the full state during training; actions are only move, grab and lock | 31.7B frames in 34 hours to reach ramp defence at batch 64k; batches of 8k and 16k never converged |
| 2v2 soccer ([Liu et al. 2019](https://arxiv.org/abs/1902.07151)) | 2v2 MuJoCo, simple bodies | Each agent observes teammates' and opponents' positions and velocities; 32-agent population; player contact disabled | Long passes grew between 5B and 80B steps |

#### Talk that people read

Diplomacy, Hanabi and battle-arena (MOBA) studies teach three lessons. First, tie messages to the agent's actual plan. Cicero conditioned its Diplomacy dialogue on its planned moves and, over 40 anonymous online blitz games, averaged a 25.8% score against 12.4% for its 82 opponents; no in-game message suggested anyone believed they faced an AI ([Meta FAIR 2022](https://www.science.org/doi/10.1126/science.ade9097)). It was called largely honest, yet Park et al. (2024) documented a premeditated betrayal. In the 5v5 MOBA Honor of Kings, fixed meta-commands (a map cell, an event and a time limit) replaced emergent messages. In teams of one human and four agents, general players won 37% of games with meta-command agents against 23% with the base agent, and top players won 54% against 42%. Agent-to-agent messages were off in those tests. Training ran in three stages on top of the base agent, the largest two on 560 and then 680 V100 GPUs with 63,000 to 70,000 CPUs ([Gao et al. 2023](https://arxiv.org/abs/2304.11632v1)).

Second, avoid arbitrary self-play conventions. In the cooperative card game Hanabi, self-play agents of varied architectures scored about 24 with their training partner but 2.52 with each other, though seed-only variants of the released bot reached 20.99. Other-play, which trains under random relabelings such as swapped colours, gave 20 club players an average of 15.75 against 9.15 with the self-play bot, winning 15 of 20 paired comparisons ([Hu et al. 2020](https://proceedings.mlr.press/v119/hu20a.html)). Third, test what people perceive. Players told a bot was present identified it with an F-score (1 is perfect) of 0.81 by game end and flagged 14.4% of Cicero's messages as lies against 7.1% of humans', although it broke commitments less often than humans ([Wongkamjan et al. 2024](https://arxiv.org/abs/2406.04643)). In that study's 180-game self-play ablation, the best language setting added only 0.2 supply centres (95% CI -0.5 to 0.9) against 2.8 for playing France, so Cicero won through strategy.

> **What this means for your game**
>
> - Default the in-match channel to own team only. If both teams hear it, expect its value to drop toward your no-channel baseline and any covert code that emerges to be hard for spectators to read.
> - Keep the secret play call off anything opponents hear. A fixed codebook that spectators can read is just as readable to an opponent who overhears it ([§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)).
> - Expect costless trash talk between rivals to be uninformative once learning settles, though agents that have not converged can still leak some information. The signalling that matters is more likely to run through wind-ups and feints ([§5.4](#54-feints-and-bluffs-signalling-through-moves)). Count a rival channel as communication only if both sides beat their no-channel results.
> - If opponents can write into a channel your agents read, keep listeners training, test them against freshly trained liars and expect some deception to survive. Many-sender defences give a pair no guarantee.
> - Benchmark every channel against the tuned no-communication team from the [§1](#1-what-id-build) comparison, trained from scratch on the same budget and opponent pool ([§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen)), and test what spectators believe with real viewers before trusting win rates.

> **Still open**
>
> - Whether informative cheap talk survives in a situated zero-sum fight where moves already leak information.
> - Covert codes for a pair facing an eavesdropper, and whether a secret play call could act as their key while spectators who see the call still read the messages.
> - Defences against injected or jammed messages for teams of two.
> - How much deception survives when liars and listeners keep adapting to each other.

### 5.3 Teammates in 2v2: play calls versus live chat

For a 2v2 fighter, team game theory makes a secret play call, a random plan both teammates share before each round, the cheap first step. A live channel can add value beyond it only when one teammate knows something the other does not, and on random test games both usually gained little. This review found no comparison of these options in a real-time team game, although Capture the Flag agents beat strong humans with neither.

#### Three levels of coordination

[Celli & Gatti 2018](https://arxiv.org/abs/1711.06930) separated three regimes for a team facing an opponent. With no coordination, teammates agree on strategies but randomize independently. With a play call, a shared random draw before play picks one joint plan from an agreed menu ([Farina et al. 2018](https://www.mit.edu/~gfarina/2018/collusion-3players-nips18/collusion_3players.nips18.cr.pdf)). With a live channel, teammates also exchange messages during play. A regime's value is what the team can guarantee against an opponent who knows its strategy, and each regime is worth at least as much as the one before.

In turn-based games where everyone sees everything, the three values are equal. With hidden information, constructed worst cases grow with game size, but on random 2-vs-1 game trees the average gaps were small ([Celli & Gatti 2018](https://arxiv.org/abs/1711.06930)). Gaps matter mainly where a team must mix its plans. In team rock-paper-scissors, independent randomizers cannot produce the even mix of joint plays a team needs, and self-play got stuck on one exploitable play (FXP study, [Xu et al. 2023a](https://arxiv.org/abs/2310.03354)). In 3-player poker the play call gained substantially over uncoordinated play ([Farina et al. 2018](https://www.mit.edu/~gfarina/2018/collusion-3players-nips18/collusion_3players.nips18.cr.pdf)).

| Regime | Game-theory name | What teammates share | Average gain on random 2-vs-1 trees, 20 games per setting ([Celli & Gatti 2018](https://arxiv.org/abs/1711.06930)) | Worst case: lower bounds from constructed example games (L = number of possible endings) |
|---|---|---|---|---|
| No coordination | TME (team-maxmin equilibrium) | Strategies agreed in advance; independent random draws | Reference | Reference |
| Play call | TMECor (correlation) | One joint plan drawn at random before play | At most about 2.4% over no coordination on average (tree depths 3 to 9); single games up to about 23% | At least L/4 against no coordination; up to m in one-shot 2-vs-1 games with m actions each ([Basilico et al. 2017](https://arxiv.org/abs/1611.06134)) |
| Live channel | TMECom (communication) | A play call plus messages during play | Under 5% over the play call on average up to depth 10; about 1.76 times at depth 11 with the most hidden information, mostly from one game near 13 times | At least √L against the play call; at least L/2 against no coordination |

#### Private information and overhearing

[Carminati et al. 2026](https://www.mit.edu/~gfarina/2026/team-imperfect-recall-ai26/team-imperfect-recall-ai26.pdf) show that a team can be treated as one coordinator who sees only what is public within the team and gives each teammate a rule for acting on its own private information, and that teammates who share a random seed can each run that coordinator themselves. The more private information teammates hold, the harder the team's game is to solve. For a simultaneous-move fighter where both teammates see everything, the research thread concluded that a channel is then worth no more than the play call, though no coordination can still be worse; this review found no real-time test of that. Vision cones, hidden per-fighter state or delays can create the private information a channel needs ([§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen)). In the one published 2v2 Pommerman Team Radio agent this review found, switching off its hand-designed radio changed win rates by at most 3.2 points, in either direction ([Meisheri & Khadilkar 2020](https://arxiv.org/abs/2011.00424)).

An opponent who sees the realized play call before acting can best-respond to it, which, by the research thread's own derivation, cuts its value to the no-coordination level. Messages that opponents overhear without the private key can keep their value. In one example, a pre-round coin used as a one-time pad, flipping a public bit's meaning, raises the team's value from −1/2 to 0 ([Carminati et al. 2026](https://www.mit.edu/~gfarina/2026/team-imperfect-recall-ai26/team-imperfect-recall-ai26.pdf)). Neural networks sharing a 16-bit key met their authors' success test in 10 of 20 runs, though retrained eavesdroppers still beat guessing ([Abadi & Andersen 2016](https://arxiv.org/abs/1610.06918)(*preprint*)). Spectators cannot read such messages either. Readable messages need a public, fixed codebook kept apart from the secret play call, and opponents can then read whatever the messages carry.

The hidden-role example in which public talk is worth no more than silence needs opponents who can pose as teammates ([Carminati et al. 2024](https://arxiv.org/abs/2308.16017)), so it does not apply to known teams. Under an agreed plan, visible moves can carry team signals too ([Farina et al. 2018](https://www.mit.edu/~gfarina/2018/collusion-3players-nips18/collusion_3players.nips18.cr.pdf)), which opponents decode only as far as the plan is predictable ([§5.4](#54-feints-and-bluffs-signalling-through-moves)).

#### Training a team: Team-PSRO, STAC and Capture the Flag

Team-PSRO ([McAleer et al. 2023](https://www.mit.edu/~gfarina/2023/team_psro_neurips23/team_psro_neurips23.pdf)) and STAC ([Celli et al. 2019](https://arxiv.org/abs/1912.07712)(*preprint*)) are the two deep-RL methods this review found that target the play-call regime. Team-PSRO adapts PSRO, which grows a population of strategies ([§3](#3-training-agents-against-each-other)), so that each new member is a joint team policy trained with MAPPO, PPO with a critic that sees the whole team; the member drawn for each game is the play call. It beat self-play in Google Research Football on 8 RTX 3090s and 256 CPUs, and this review found no demonstration on one consumer GPU (single-GPU throughput figures are in [§7](#7-stack-and-compute-budget)). STAC conditions its networks on a random signal drawn before each episode and was tested only in toy games. New members must start from fresh weights; warm-started PSRO got stuck like self-play in the FXP study.

In the nearest real-time 2v2 evidence, Capture the Flag agents ([Jaderberg et al. 2019](https://arxiv.org/abs/1807.01281)) had no channel and no play call, yet beat strong humans, though they also reacted faster and aimed better. Professional testers with voice chat won only 25% of games on procedurally generated maps, but consistently beat the agents on one fixed map by avoiding their preferred routes.

| Work | Setting | How teammates coordinate | Key result | Limits |
|---|---|---|---|---|
| Team-PSRO ([McAleer et al. 2023](https://www.mit.edu/~gfarina/2023/team_psro_neurips23/team_psro_neurips23.pdf)) | Google Research Football 5v5, 4 learned players per side | One joint policy drawn per game from the population's mix | Beat self-play on Elo and goal difference against the built-in AI; the Mix-and-Match variant, which recombines teammates, did best | 1,500M steps per algorithm, 3 seeds, 8 RTX 3090s and 256 CPUs; results in figures only; exploitability not computed |
| STAC ([Celli et al. 2019](https://arxiv.org/abs/1912.07712)) | Toy two-member coordination game against an adversary; 3-player Leduc poker | Uniform random signal drawn before each episode | Near-optimal play-call value with 2 signals (3 with unequal payoffs); NFSP stalled near the no-coordination value and multi-agent soft actor-critic was exploited | Preprint; toy scale, about 350k steps |
| Capture the Flag ([Jaderberg et al. 2019](https://arxiv.org/abs/1807.01281)) | Quake III Capture the Flag, 2v2, from pixels, procedurally generated maps | None | Beat strong humans; two professional testers with voice chat won 25% of games after 12 hours of practice | Beaten on one fixed map after 6 hours; agents reacted in about 15 frames (258 ms), humans in about 34 frames (559 ms); tagging accuracy 80% for agents, 48% for humans |

#### Bridge bidding: a team channel everyone may read

In contract bridge, a 2v2 zero-sum game, partners may communicate only through their calls and plays, and the opponents hear every call. In the research thread's reading, the auction keeps its value because each bid describes a hidden hand and commits the bidder ([Lockhart et al. 2020](https://arxiv.org/abs/2011.14124)). The [Laws of Duplicate Bridge 2017](https://www.worldbridge.org/wp-content/uploads/2017/03/2017LawsofDuplicateBridge-nohighlights.pdf) make this channel readable by rule.

| Law | What it requires | Possible game rule (adapted from the research thread's list) |
|---|---|---|
| 73A1; 16B, 73B-D | Partners communicate only through calls and plays; tempo and mannerisms are unauthorized information for the partner | Ban side channels such as message timing |
| 40A1(b); 20F1 | Each side makes its agreements available to opponents, who may ask for explanations at their turn | Publish the codebook, let opponents query a message's meaning, and penalize undisclosed conventions |
| 73E1; 40C1 | Deceptive calls are legal unless protected by concealed agreements; a deliberate deviation needs partner to have no more reason than opponents to expect it | Allow only unilateral bluffs |
| 40B2 | Regulators may allow or disallow special agreements and restrict artificial bluff calls | Let the organiser approve or ban special codes |

This review found no RL bidder that implements bridge's disclosure rules. Even the best reported one needed supervised pretraining to beat the program WBridge5 ([Kita et al. 2024](https://arxiv.org/abs/2406.10306)). [Lockhart et al. 2020](https://arxiv.org/abs/2011.14124) imitated WBridge5 bidding a published system, then trained further. Partnering a frozen copy of that imitation kept the bidder a better partner for WBridge5 than partnering itself, which scored more as a team. Under double-dummy scoring (all hands visible), WBridge5 is a weak or somewhat unfair benchmark ([Tian et al. 2020a](https://arxiv.org/abs/2008.06495); [Kita et al. 2024](https://arxiv.org/abs/2406.10306)).

| Bidder | Training | Result against WBridge5 (IMPs, International Match Points, per deal) | Note |
|---|---|---|---|
| [Kita et al. 2024](https://arxiv.org/abs/2406.10306) | Supervised pretraining on WBridge5's bids, then PPO against sampled past checkpoints | +1.24 ± 0.19 over 1,000 games | Open source; RL could not beat WBridge5 without the pretraining |
| JPS ([Tian et al. 2020a](https://arxiv.org/abs/2008.06495)) | Joint policy search, starting from a strong self-play bidder | +0.63 ± 0.22 over 1,000 games | Learned bidding language is private and undisclosed |
| [Lockhart et al. 2020](https://arxiv.org/abs/2011.14124), self-partnered | Imitation of WBridge5, then search-based policy iteration partnering itself | +0.85 as a team; +0.12 as WBridge5's partner | Still a slightly better partner to WBridge5 than WBridge5 itself |
| [Lockhart et al. 2020](https://arxiv.org/abs/2011.14124), frozen anchor | Imitation of WBridge5, then policy iteration partnering the frozen imitation model | +0.56 as a team; +0.48 as WBridge5's partner | Stays compatible with the published bidding system |

> **What this means for your game**
>
> - Build the secret play call first. Draw one token per round from a small menu of joint plans, give it to both fighters, and keep it off every view the other team can see.
> - Your vision cones give a channel something to carry only if each fighter runs its own policy on its own view; with one network driving both, the research thread infers, a channel mainly serves spectators or a human teammate.
> - Gaps among the four 2v2 conditions in [§1](#1-what-id-build) may be small (protocol in [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen)). Start new population members from fresh weights, and test each condition against fresh joint exploiters and against people, who beat the Capture the Flag agents on one fixed map.
> - If both teams hear the channel, follow bridge. Publish the codebook, let opponents query meanings, allow only bluffs the partner cannot foresee, send on a fixed clock so timing says nothing, and keep meanings independent of the play call so it cannot become an encryption key.
> - Anchor meanings with your supervised callout term, as imitation anchored the bridge bidders. Training beside a frozen copy of the anchored policy kept one bidder compatible with its partner program but cost team score (+0.56 against +0.85), so keep that for modes with human partners, not the [§1](#1-what-id-build) comparison.

> **Still open**
>
> - This review found no real-time team game in which no coordination, a play call and a live channel were compared against exploiters.
> - This review found no study of how delays, latency or hidden per-fighter state create private team information in real-time team play.
> - This review found no RL method that enforces bridge-style disclosure, no test of whether messages stay readable to spectators under eavesdropping opponents, and no real-time measurement of a channel's value to a human teammate.

### 5.4 Feints and bluffs: signalling through moves

In turn-based games, tuned policy-gradient self-play can approach the randomised mixing that bluffs and mixups need. In real-time duels, this review found only anecdotal reports of emergent feints, and cheap learned exploiters have beaten self-play policies, so feint training needs exploiter-based measurement from the start. Planning and robotics offer feint scores, but wary or expert humans read movement differently, and overused or repetitive feints lose their effect.

#### Can self-play learn to mix?

Against an adapting opponent, a bluff keeps paying only within a mixed strategy, which randomises honest and deceptive options so guessing cannot help the opponent. The yardstick is exploitability, the most a best-responding opponent could win against a policy. In five turn-based hidden-information games where it can be computed exactly, tuned PPO and two other generic policy-gradient methods matched or beat three equilibrium-finding methods ([Rudolph et al. 2025](https://arxiv.org/abs/2502.08938), ICLR 2026). The best entropy coefficients (the weight on staying random) were 0.05-0.2, against library defaults of 0-0.01. Self-play also reached human-expert level in Stratego and showed bluffs ([Perolat et al. 2022](https://arxiv.org/abs/2206.15378)).

This review found no test of Rudolph et al.'s result in frame-timed fighters. PPO self-play in MuJoCo physics duels produced a kicker's left-right feint and a sumo sidestep at the ring edge, but their frequency and payoff were not measured ([Bansal et al. 2018](https://arxiv.org/abs/1710.03748)). Liu and Peng's template-generated feints out-earned feint-free opponents in a particle-world boxing game, without human tests or feint-capable opponents. In FootsiesGym, a 2D fighter at 60 Hz, specials went nearly unused, and [McDonald et al. 2026](https://arxiv.org/abs/2607.06514) warn that strong entropy regularisation may hinder such rare multi-step moves.

#### Estimating exploitability

The usual substitute for exact exploitability is to freeze the agent, train a fresh exploiter against it, and report the exploiter's margin as a lower bound ([Timbers et al. 2022](https://www.ijcai.org/proceedings/2022/484)). Their version used about 128 TPUv4 chips per experiment and showed rankings inverting. In Go, an agent that won 76.75% of head-to-head games against a rival was about twice as exploitable. Against FootsiesGym's PPO exploiters ([McDonald et al. 2026](https://arxiv.org/abs/2607.06514)), every policy's win rate was low, and EMAgnet, PPO pulled toward a moving average of its past selves, beat both PPO variants head-to-head yet was the most exploited. Cheap adversaries also beat some self-play MuJoCo humanoids ([Gleave et al. 2020](https://arxiv.org/abs/1905.10615); [§3](#3-training-agents-against-each-other)).

Repeated rock-paper-scissors against 43 scripted tournament bots offers a cheaper proxy ([Lanctot et al. 2023](https://arxiv.org/abs/2303.03196)). Exploitability measured with the bots as best responses averaged 75.2% of a learned exploiter's estimate. Independent deep RL ended near uniform random, earning little, or highly exploitable; the best self-play agent, a regret minimiser that favours moves it regrets not having played, was moderate on both counts. PopRL, trained against the bots plus a learning copy, was the best learner, though scored only on its training bots; an exploiter's return fell from 220 to 120-130 on held-out bots.

| Work | Setting | Key result | Limits |
|---|---|---|---|
| [Rudolph et al. 2025](https://arxiv.org/abs/2502.08938) | Five turn-based hidden-information games up to 29 billion states; about 7,000 runs of 10M steps | Tuned PPO, PPG and MMD matched or beat NFSP, PSRO and ESCHER on exact exploitability; best entropy 0.05-0.2 | Turn-based only; over 345,000 CPU hours in total |
| [Perolat et al. 2022](https://arxiv.org/abs/2206.15378) | Stratego; model-free self-play with R-NaD (Regularised Nash Dynamics), no search | Over 97% against bots; 42 of 50 ranked matches (84%) against humans on Gravon | Turn-based, large scale; bluffs shown only as examples; R-NaD usually trailed tuned PPO in Rudolph et al.'s smaller games |
| [Bansal et al. 2018](https://arxiv.org/abs/1710.03748) | MuJoCo sumo and kick-and-defend; PPO self-play against random older opponents | Kicker's quick left-right feint; sumo sidestep of a charging opponent at the ring edge | Seen in videos; frequency and payoff not measured |
| [Timbers et al. 2022](https://www.ijcai.org/proceedings/2022/484) | Poker, Goofspiel, Scotland Yard and Go; learned best response to a frozen agent | Go agent winning 76.75% head-to-head was about twice as exploitable (its exploiter won about 40% vs 20%) | Needs tractable beliefs and query access; about 128 TPUv4 chips per experiment |
| [McDonald et al. 2026](https://arxiv.org/abs/2607.06514) | FootsiesGym 2D fighter, 60 Hz, 8-frame (133 ms) delay; 2.5e7 steps × 5 seeds; PPO best responses | Uniformly low win rates against best responses; EMAgnet beat PPO head-to-head yet was most exploited; specials nearly unused | Best responses give only a lower bound |
| [Lanctot et al. 2023](https://arxiv.org/abs/2303.03196) | Repeated rock-paper-scissors against 43 bots | Independent learners near-uniform or highly exploitable (exploitability 994.5 for Q-learning, 693 for DQN); self-play regret minimiser reached return 164.77 at exploitability 16.27 | PopRL's best score (247.02) is on its training bots; exploiter fell from 220 to 120-130 on held-out bots |
| [Gleave et al. 2020](https://arxiv.org/abs/1905.10615) | MuJoCo duels; PPO adversaries with under 3% of the victims' training | 86% vs 47% for a normal opponent in You Shall Not Pass; convincingly beat 1 of 3 humanoid sumo victims | Largely failed in low-dimensional Sumo Ants; masked victims were robust |

#### Scoring feints, and what people read

Scoring against a naive observer model, [Masters & Sardina 2017](https://www.ijcai.org/proceedings/2017/610) define the last deceptive point, after which the true goal stays most probable; in a fighter, that is the frame where the opponent's best guess flips to the real move. Their density is 1 divided by the number of truthful steps, so fewer truthful frames means a higher score. Heading for a decoy fooled their recogniser throughout but cost most, and a human would see through a decoy passed without stopping. For allies and spectators, [Dragan et al. 2013](https://publications.ri.cmu.edu/legibility-and-predictability-of-robot-motion/) score legibility as the true-goal probability weighted toward early frames, tested by having viewers stop a video when they know the target. [Fatemi et al. 2024](https://arxiv.org/abs/2402.06552) turned deception scores of this kind into PPO bonuses, with deception tunable by a time budget.

Human studies give suggestive support for mixing. In [Dragan et al. 2015](https://publications.ri.cmu.edu/deceptive-robot-motion-synthesis-analysis-and-experiments/), being deceived in a 12-person game raised the robot's adversary rating and lowered trust, though higher engagement did not survive statistical correction. Over six video rounds with 51 crowdworkers, fixed exaggeration lost effect; a fixed schedule mixing decoy and legible motion deceived most, and constant ambiguity held near 50%. This small-sample result supports mixing or concealment; randomised bluffing was not tested. In a study described in a review of sports feints, basketball head fakes slowed novices at 25% and 50% fake rates but not at 75%, and slowed them more after a direct pass ([Güldenpenning et al. 2017](https://www.frontiersin.org/articles/10.3389/fpsyg.2017.00917/full)). In rugby VR ([Brault et al. 2012](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0037494)), experts tracked the honest centre-of-mass cue and waited longer to move, about 16 frames (268 ms) against 12 frames (193 ms), while novices followed deceptive trunk rotation. People told to expect deception suspected honest agents early ([Liu et al. 2021](https://arxiv.org/abs/2102.03022)). Sports evidence is substantial; this review found no such evidence for game animation, spectators or teams.

| Work | Measure or test | Finding | Limits |
|---|---|---|---|
| [Masters & Sardina 2017](https://www.ijcai.org/proceedings/2017/610) | Last deceptive point; density as 1 divided by truthful steps; magnitude per step as decoy minus true-goal probability (or entropy, when hiding the goal) | In 50 grid problems, the decoy-seeking path fooled a cost-based recogniser to the target at mean cost 375.2 (shortest 215.9); cheapest fully deceptive 248.7 | Naive observer; full treatment of magnitude deferred; no human tests |
| [Dragan et al. 2013](https://publications.ri.cmu.edu/legibility-and-predictability-of-robot-motion/) | Legibility as early-weighted true-goal probability; stop-the-video test, 432 Mechanical Turk users | Legible reaches recognised earlier (F(1,241)=5.62, p=.019); legibility cost predictability | Video only, two goals; weaker gains for a human actor |
| [Fatemi et al. 2024](https://arxiv.org/abs/2402.06552) | PPO graph planners with exaggeration or distance-based ambiguity bonuses | Deception tunable with 0-90 extra steps; generalised from small grids to 100×100 graphs | Fixed observer, one decoy; mostly qualitative; classic ambiguity metric hampered training |
| [Dragan et al. 2015](https://publications.ri.cmu.edu/deceptive-robot-motion-synthesis-analysis-and-experiments/) | 12-person bottle-steal game; six video rounds with 51 Mechanical Turk users | Adversary rating up (t(11)=4.60), trust down (t(11)=-3.42); fixed decoy-legible schedule deceived most (F(2,295)=11.92) | Engagement rise (p=.032) failed Bonferroni; schedule fixed, never randomised |
| [Güldenpenning et al. 2017](https://www.frontiersin.org/articles/10.3389/fpsyg.2017.00917/full) | Review of sports feints such as basketball head fakes and rugby side-steps | In studies it cites: effect at 25% and 50% fake rates, absent at 75% (24 novices); about 3 frames (56 ms) with video, under 1 frame (6 ms) with stills | Experts less susceptible but not immune; costs to the deceiver unstudied, as far as the review's authors knew |
| [Brault et al. 2012](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0037494) | Rugby side-step in VR; 28 people judged cut-off clips, 24 intercepted | Experts tracked centre of mass (R²=.76), novices trunk yaw (R²=.67); wrong-way first moves about 14% vs 42% | Experts not immune; one sport, one feint |
| [Liu et al. 2021](https://arxiv.org/abs/2102.03022) | Deceptive Q-function agents; 69 Mechanical Turk users told deception was possible | Both models fooled recogniser and humans at extra path cost; humans near chance at 25% of a path | Grid paths and Pacman; authors flag the naive observer model |

#### Feinting the opponent while signalling a teammate

One movement can mislead an opponent and inform a teammate only if the two observers differ. [Kulkarni et al. 2020](https://arxiv.org/abs/1905.10672) plan against a cooperative and an adversarial observer with separate sensors and priors; with identical observers there is nothing to balance. The difference can be in sensing or prior knowledge, such as a shared plan or key. Rewards for being decodable by a partner ([Tian et al. 2020b](https://arxiv.org/abs/1810.04444)) and images encoded in Pong trajectories at near-maximal returns ([Sokota et al. 2022](https://proceedings.mlr.press/v162/sokota22a.html)) send information through actions, but an opponent that learns the decoder could read them too. A follow-up showed such coding perfectly secure against an opponent who knows the method but lacks the team's secret key. Self-play conventions can also be unreadable to new partners and people ([Hu et al. 2020](https://proceedings.mlr.press/v119/hu20a.html)).

> **What this means for your game**
>
> - Give committal moves a visible, cancellable wind-up that lasts longer than the agents' reaction delay, so a decoy can be read. Price the cancel in recovery frames, so a wind-up stays a costly signal rather than cheap talk, which carries nothing between rivals at equilibrium ([§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers)).
> - Sweep or schedule the entropy coefficient, and log how often each move and cancel is used per checkpoint.
> - Score each checkpoint by round-robin head-to-head, by return against scripted habit bots (always feints, never feints, punishes every wind-up) with some held out, and by a fresh PPO exploiter's margin, read as a lower bound. Report all three; they can disagree.
> - Log the frame where the victim's response flips to the true move and how often it commits the wrong way. Keep feint rates moderate, and test on people early with moving clips; stills hid most of the effect.
> - To feint the opponent while signalling a teammate, give the team something the opponent lacks, such as the secret play call ([§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)) or an honest tell drawn only on team and spectator overlays. Ground any signal humans must read.

> **Still open**
>
> - This review found no test of Rudolph et al.'s comparison in frame-timed duels with reaction delays.
> - Deception scores assume a fixed, naive observer; this review found no formal score for a co-learning opponent's belief, nor a frame-level definition of intent for layered mixups.
> - This review found no human study of feint readability in fighting-game animation, teams or spectators, and no method training one movement policy to fool a learning opponent yet stay legible to a teammate.

### 5.5 Language models: talkers, coaches and commentators

Prompted language models make weak real-time fighters and better talkers, in negotiation, bluffing and taking spoken orders from human teammates. The evidence supports a two-speed design in which a fast policy acts every frame and a language model runs on game events, between rounds or about once a second. PUBG Ally, the only shipped squadmate examined with a disclosed architecture, uses this split, though this review found no commercial source publishing latency, frame-time or failure-rate figures.

#### Playing in real time

The clearest latency data come from one DIAMBRA Street Fighter study ([Kang et al. 2025](https://arxiv.org/abs/2505.19481) (*preprint*)). The game accepts about one move every 12 frames (200 ms), so answering faster cannot help. A 3B model with mixed 8/4-bit precision, answering in about 12 frames (195 ms) on one RTX 5090, rated best; the plain 8-bit 3B took about 13 frames (222 ms) and rated lower. Larger models were too slow, and smaller or more heavily quantized ones were faster but chose worse moves. That 200 ms is the game's operating point and sets no general floor.

[DareFightingICE 2026](https://www.ice.ci.ritsumei.ac.jp/~ftgaic/index-R.html) ran a separate LLM AI Competition, with Standard and Style leagues, for models of 7B parameters or fewer, with the game state arriving 15 frames (250 ms) late. The third-place entry, [MambaGPT](https://github.com/throwbackid/MambaGPT-DareFightingICE), distilled scripted bots into a 1.5B model by behaviour cloning (training a model to imitate an expert's actions). Its local win rate fell from 98% to 18% when training data was re-collected, and higher offline action accuracy did not consistently improve match results. Winners' methods were not reviewed. Lumine, a fine-tuned 7B model, acts in real time but needed 1,731 hours of human play and four datacenter GPUs, deciding only five times a second ([Tan et al. 2025](https://arxiv.org/abs/2511.08892) (*preprint*)).

| Study or event | Setup | Key result |
|---|---|---|
| [Kang et al. 2025](https://arxiv.org/abs/2505.19481) (*preprint*) | Qwen2.5 1.5B-14B pick Street Fighter moves from a text state; the game takes about 5 moves per second | Mixed 8/4-bit 3B, about 12 frames (195 ms), rated best; 3B at 8-bit, 13 frames (222 ms), out-rated 7B at 8-bit, 24 frames (394 ms); 14B, run on two GPUs, rated lowest |
| [Park et al. 2025](https://arxiv.org/html/2506.03610v3) (Orak) (*preprint*) | Street Fighter III paused for each decision; StarCraft II in real time at 19.6-99.2 s per step | Best paused score 33.3 normalized vs novices' 20.0, wide spreads; all three real-time models scored 0 vs hard StarCraft AI; GPT-4o beat the easy one |
| [Karten et al. 2026](https://arxiv.org/abs/2603.15563) (PokeAgent) | NeurIPS 2025 competition, Pokémon battling track; over 100 teams entered | Top battlers all used RL or search; 60-90 s turn timers were too short for LLM agents |
| [LLM Colosseum](https://github.com/OpenGenerativeAI/llm-colosseum) | Hackathon LLM-vs-LLM Street Fighter III, 546 fights | Refusals to fight and API latency shaped the standings; rating method undocumented |
| [DareFightingICE 2026](https://www.ice.ci.ritsumei.ac.jp/~ftgaic/index-R.html), [MambaGPT](https://github.com/throwbackid/MambaGPT-DareFightingICE) | Separate LLM AI Competition, Standard and Style leagues: 7B or fewer, state 15 frames (250 ms) late, judged on one A100 | Third place: Qwen2.5-1.5B fine-tuned with 4-bit QLoRA (low-memory fine-tuning); Standard League rounds 42-12 (rushdown) and 26-23-5 (zoning) |
| [Tan et al. 2025](https://arxiv.org/abs/2511.08892) (Lumine) (*preprint*) | Fine-tuned 7B vision-language model; 5 decisions per second, keyboard and mouse in 2-frame (33 ms) chunks | Finished a five-hour Genshin Impact storyline with combat; first chunk after 7 frames (114 ms) without reasoning; 0% against one hard boss |

#### Talking to rivals and to teammates

The stronger results tie talk to the agent's plans or observations (table). Cicero conditioned messages on a planner's intended moves and filtered out contradicting lines ([Meta FAIR 2022](https://www.science.org/doi/10.1126/science.ade9097)), yet a 2023 survey of AI deception lists it among systems that learned to deceive. In Werewolf, a small RL selector picking among GPT-3.5's candidate actions and lines turns bluffing into a learned choice, cheap at play time but trained with millions of live API calls ([Xu et al. 2023b](https://arxiv.org/abs/2310.18940v4)). When [Sarkar et al. 2025](https://arxiv.org/abs/2502.06060) rewarded speech by its effect on listeners' beliefs, agents learned to cite evidence and sometimes fabricated it. With a weak KL anchor (a penalty for drifting from the base model) speech drifted into random tokens; training all crewmates together produced silence until one was frozen; action tokens leaked into chat.

Linear probes (small classifiers on a model's internal activations) caught Phi-4's lies in Among Us; the probe experiments took about 2,200 GPU-hours ([Golechha & Garriga-Alonso 2025](https://arxiv.org/abs/2504.04072)). Simple probes can be beaten once a model is optimized against them ([Bailey et al. 2024](https://arxiv.org/abs/2412.09565) (*preprint*)). RL fine-tuning taught 7-14B models to evade mean-pooled linear probes 59-82% of the time at a 1% false-positive rate, though attention-based probes held ([Gupta & Jenner 2025](https://arxiv.org/abs/2506.14261) (*preprint*)). Probes suit offline debugging of open-weight models. [§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers) covers cheap talk between opponents.

For teammates, LangGround aligns RL agents' message vectors with sentence embeddings of GPT-4 teammates' messages in the same situations, and LAMARL grounds messages in a rule-based describer's captions ([Toquebiau et al. 2025](https://arxiv.org/abs/2506.05236)); both kept task performance. LangGround's alignment fell from cosine 0.775 with every state grounded to 0.188 with a quarter grounded, so example callouts should cover most situations ([Li et al. 2024b](https://arxiv.org/abs/2409.17348)). This review found no real-time study of people in language-grounded multi-agent RL (MARL) teams. The closest human tests are MCC, whose signal-based commands worked with 30 Honor of Kings players but needed industrial compute ([Gao et al. 2023](https://arxiv.org/abs/2304.11632)), and HLA, whose scripted executor kept an LLM-led Overcooked teammate responsive ([Liu et al. 2023](https://arxiv.org/abs/2312.15224)). In CoELA, talk raised human trust without significantly helping AI-only teams ([Zhang et al. 2023](https://arxiv.org/abs/2307.02485)). [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen) covers listening tests.

| Work | Setup | Key result |
|---|---|---|
| [Meta FAIR 2022](https://ai.meta.com/research/cicero/) (Cicero) | Seven-player Diplomacy with free-text negotiation; 40 anonymous online blitz games | Scored 25.8% vs a 12.4% average for its 82 opponents; top 10% of repeat players |
| [Xu et al. 2023b](https://arxiv.org/abs/2310.18940v4) | Werewolf; GPT-3.5 proposes three options, an RL selector picks; MAPPO (multi-agent PPO) against a population | Win rate 0.50-0.52 in games with 160 human participants, who scored 0.48-0.52; pure LLM 0.42 |
| [Sarkar et al. 2025](https://arxiv.org/abs/2502.06060) | 1.5B models in an Among Us-style game; speech rewarded by the change in listeners' beliefs | Crewmates won twice as often as with RL alone; at most 48 h per model on one A40 |
| [Golechha & Garriga-Alonso 2025](https://arxiv.org/abs/2504.04072) | Text Among Us; 2,054 games, 18 models; separate Deception and Detection Elo | Newer models gained at deceiving more than detecting; Phi-4 probes AUROC 0.94 (lying), 0.99 (deception), where 1.0 is perfect |
| [Li et al. 2024b](https://arxiv.org/abs/2409.17348) (LangGround) | Gridworld MARL messages aligned with embeddings of GPT-4 teammates' messages | Matched or beat emergent-communication baselines; readable messages; 10 million steps in about 4 h on a mobile CPU |
| [Toquebiau et al. 2025](https://arxiv.org/abs/2506.05236) (LAMARL) | Rule-based describer with a 6-11 word vocabulary; MAPPO with captioning and contrastive losses | Beat emergent-communication baselines on all 5 tasks at about 1.19 tokens per message; no user study |
| [Gao et al. 2023](https://arxiv.org/abs/2304.11632) (MCC) | Honor of Kings 5v5; meta-commands (map location plus macro-strategy) between humans and RL agents | 30 players: human-agent teams won more in every mode; commands followed 73-79% of the time vs 36-41% for random ones |
| [Liu et al. 2023](https://arxiv.org/abs/2312.15224) (HLA) | Overcooked; GPT-3.5 chats, a quantized 13B model picks macros, a scripted executor moves every 5 frames (80 ms) | Command-to-macro 64 frames (1.07 s) vs 250 frames (4.16 s) for one slow model; 60 volunteers scored about 50% higher |

#### Captains, coaches and written rewards

One study tests a slow captain over an RL squad ([Nair & Karim 2026](https://arxiv.org/abs/2609.02931) (*preprint*)). Five NPCs shared a PPO policy that took a tactic tag as input, and a local Mistral 7B reset the tag every 5 s. Win rate rose from 11% to 24% against a balanced bot and stayed at 8% against an aggressive one, and the zero-shot model chose Surround in 83.8% of calls whatever the opponent. In Street Fighter II, a local 8B model picked the next opponent style between matches from player feedback; six players enjoyed it more, untested statistically ([Wang et al. 2025](https://arxiv.org/abs/2504.07425) (*preprint*)). [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat) compares play calls with live chat.

LLM-written rewards help single-agent skills, slowly. Eureka's GPT-4 reward code beat expert rewards on 83% of 29 robot tasks, with every refinement round training 16 candidates by PPO ([Ma et al. 2023](https://arxiv.org/abs/2310.12931)). LLM-tuned weights for a racing agent reached 80% success against an expert's 94% ([Afonso et al. 2025](https://arxiv.org/abs/2506.23626) (*preprint*)). Motif's NetHack agent gamed a combined LLM-derived and task reward by eating a hallucinogenic corpse so a monster looked like its target ([Klissarov et al. 2023](https://arxiv.org/abs/2310.00166)). This review found no LLM reward generation for competitive self-play.

#### Talking squadmates in shipped games

Announced at CES 2025 on an 8B model ([NVIDIA 2025a](https://www.nvidia.com/en-us/geforce/news/nvidia-ace-autonomous-ai-companions-pubg-naraka-bladepoint/)), PUBG Ally shipped as a two-week beta ([PUBG Update 42.1](https://pubg.com/en/news/10179)) on a 4-bit 2B Minitron model distilled from larger models ([Krafton AI 2026](https://krafton-ai.github.io/blog/pubg_ally_nemotron/)). A behaviour tree (a hand-authored decision graph) runs movement, aim and combat reflexes at the game's tick rate; the language model is called when the player speaks or a game event fires. NVIDIA Parakeet speech recognition and Krafton's text-to-speech (TTS) run beside it, with undisclosed GPU scheduling. The model reads the game through plain-text tools, treats their results as the only ground truth, and was checked automatically for speech contradicting its actions ([Singh 2026](https://developer.nvidia.com/blog/how-krafton-built-pubg-ally-a-co-playable-character-powered-by-nvidia-ace/) (*self-reported*)). One reviewer's short session still caught Ella saying no enemies were in sight with two visible, calling an intact care package gone and repeating a stock line about every five minutes ([Kelly 2026](https://www.pcgamesn.com/playerunknowns-battlegrounds/ai-teammate)).

This review found no source on NARAKA's teammate beyond NVIDIA's pre-launch announcements, which never mention talking to it ([NVIDIA 2025b](https://www.nvidia.com/en-us/geforce/news/nvidia-ace-naraka-bladepoint-inzoi-launch-this-month/)). Krafton's statement for Ally reads combat language in game context and filters output at runtime ([Ally safety statement](https://wstatic-prod-boc.krafton.com/common/content/news/20260615/CmOpiwel/Safe_and_Responsible_AI_Ally.pdf)). Fortnite's Darth Vader shipped with parental permission for young players, no stored audio or transcripts, and a report option ([StarWars.com 2025](https://www.starwars.com/news/speak-with-darth-vader-in-fortnite)). Press reports named its model vendors and a launch-day swearing exploit (*unverified*). Vader's AI voice had the estate's permission, yet SAG-AFTRA filed an unfair-labour-practice charge on 19 May 2025; the agreement ratified that July added AI guardrails for digital replicas ([Wikipedia: SAG-AFTRA strike](https://en.wikipedia.org/wiki/2024%E2%80%932025_SAG-AFTRA_video_game_strike)).

For on-device budgets, NVIDIA's Godot extension declares 336 MB for whisper-base speech recognition, 803 MB for a 4-bit Qwen3-0.6B and 2 GB for Chatterbox TTS, about 3.2 GB before the KV cache (the model's working memory), CUDA overhead and the game itself ([nvigi_godot_extension](https://github.com/NVIDIA-RTX/nvigi_godot_extension)). These are config declarations, some copied across models of different sizes; this review found no test of the stack beside a game on an 8 GB card, and NVIDIA and PUBG recommend 12 GB. The docs for NVIGI, NVIDIA's in-game inference SDK, discourage a second CUDA context, such as one opened by policy inference through PyTorch or through ONNX, a portable file format for trained networks ([§7](#7-stack-and-compute-budget)). They also advise measuring cost by toggling the AI and comparing frame time ([NVIGI scheduling docs](https://raw.githubusercontent.com/NVIDIA-RTX/NVIGI-Core/HEAD/docs/GpuSchedulingForAI.md)).

| Case | What players got | What is disclosed | Results reported |
|---|---|---|---|
| PUBG Ally Duo, Krafton ([PUBG Update 42.1](https://pubg.com/en/news/10179)) | PC Arcade beta, 17 June to 1 July 2026; push-to-talk teammate Ella | Behaviour tree at tick rate; on-device 2B model; 8 GB VRAM minimum, 12 GB recommended; validated with over 1,000 playtesters (*self-reported*) | No latency, failure or retention data; one review: "creepy letdown", partly over Krafton's AI and defence investments; no full launch found by mid-November 2026 |
| NARAKA: BLADEPOINT mobile PC, NetEase ([NVIDIA 2025b](https://www.nvidia.com/en-us/geforce/news/nvidia-ace-naraka-bladepoint-inzoi-launch-this-month/)) | On-device teammate announced for 27 March 2025, China only, usable in Free Training | Nothing beyond the announcement | Launch and talking unconfirmed; global PC patch notes through November 2026 never mention it |
| Fortnite Darth Vader, Epic and Disney ([StarWars.com 2025](https://www.starwars.com/news/speak-with-darth-vader-in-fortnite)) | Recruitable boss from 16 May 2025; the squad takes turns asking about lore or tactics | AI model of James Earl Jones's voice; model vendors unverified | Union charge filed 19 May 2025, outcome not found; sources do not say whether talking changes how he fights |
| [Ubisoft Teammates](https://news.ubisoft.com/en-us/article/3mWlITIuWuu0MoVuR6o8ps) | First-person-shooter research prototype revealed 21 November 2025; voice orders to two NPC squadmates | Middleware with guardrails against hallucination, bias and toxicity | Closed playtest with a few hundred players; no model, hardware, latency or failure data |

> **What this means for your game**
>
> - Keep language models out of the frame loop. Your RL policy plays every frame; a language model runs between rounds, on game events or at about 1 s.
> - Train the policy on randomly sampled play calls or style tags, then let a captain choose among them and log how varied its calls are.
> - Ground callouts with a rule-based describer and a captioning loss covering most game states. Let a language model only phrase those tokens and commentary, checked against logged events.
> - Treat plain-language reward editing as offline work; each change costs a training run and can be gamed. Map players' words onto style knobs your policy knows.
> - For on-device voice, target 12 GB of VRAM, measure frame time with the AI on and off, and get explicit consent for any voice derived from a real actor.

> **Still open**
>
> - This review found no published latency or frame-time cost for on-device speech, language and TTS beside a 60 fps game.
> - This review found no study of people teaming live with language-grounded RL agents, or of grounded team talk that opponents can hear.
> - This review found no measure of how exploitable LLM-guided agents are.
> - This review found no study of LLM commentary on agent-vs-agent matches; work on human-play video reported timing and verbosity problems.

[Back to the contents](#contents)

## 6. Games where players train or program fighters

Shipped games that let players train a fighter mostly copy the player's habits, and this review found no engagement, retention or satisfaction data for any of them. Learned opponents and agent competitions teach more. Etiquette and difficulty had to be designed in, a strong public bot became a ranked-play cheat, and beyond research papers, this review found explicit agent-to-agent channels only in research competitions and language-model showcases.

### Player-trained fighters and clones

Killer Instinct Shadows (2015; [Thompson 2017](https://gamedeveloper.com/programming/the-killer-groove-the-shadow-ai-of-killer-instinct)) parse 400–700 patterns from each of the owner's matches and replay them by case-based reasoning, which picks the closest stored case. A 2018 player retrospective found Shadows much easier to beat than their owners. Tekken 8's Ghosts reflect each player's style. Patches 1.13 and 2.01 (2025) added Ghost-versus-Ghost battles and a switch to turn learning on or off. Patch 2.02 then added six live commands that players can give their Ghost, and *NICE!* and *Don't do that!* ratings in Ghost-versus-Ghost battles that gradually make an action more or less frequent ([Tekken 8 patch 2.02](https://www.bandainamcoent.com/news/tekken-8-patch-notes-v2-02)).

[AI Arena](https://aigamechangers.substack.com/p/people-will-use-machine-learning), a blockchain-based platform fighter, is the closest commercial analogue to the planned game. Players record demonstrations, choose which features a session learns from, inspect per-situation action probabilities, then enter their agents in autonomous ranked battles. ArenaX chose behavioural cloning, which trains a policy to predict the player's recorded actions, so each agent represents its player. Its token's foundation began dissolving in July 2026, the one outcome this review found.

Imitating crowds can backfire. Turn 10 removed player-learned Drivatars from Forza Motorsport (2023), explaining that they only work if most players drive cleanly ([Forza Drivatars](https://gamermatters.com/ai-drivatars-in-new-forza-motorsport-wont-learn-how-to-drive-like-your-friends-so-they-can-drive-better/)). Clone-versus-clone play needs policing too. Fan tournaments for Smash Bros. amiibo inspect figures for hacks and ban some buffs and characters that dominate against AI ([SmashWiki](https://www.ssbwiki.com/Figure_Player)).

NERO, a research game, let players shape squads of 50 evolving agents with reward-weight sliders and by placing enemies and walls. Only its developers played its tournament ([Stanley et al. 2005](https://www.cse.unr.edu/~bdbryant/papers/stanley-2005-tec.pdf)). Creatures (1996), a commercial game, let players stroke a creature as reward and slap it as punishment. In the one human-subject comparison of such levers this review found, the best of advice, shaping and demonstration depended on the task ([Karpov et al. 2011](https://nn.cs.utexas.edu/?karpov:gecco11)).

| System | How the player shapes it | What was reported |
|---|---|---|
| Killer Instinct Shadows (2015; [Thompson 2017](https://gamedeveloper.com/programming/the-killer-groove-the-shadow-ai-of-killer-instinct)) | Plays matches; 40+ designer-chosen features; up to 40 matches (about 28,000 patterns) kept per matchup | Basic competence after 3 dojo matches; baits with lower-ranked moves; sources disagree on whether it adapts within a match |
| [Tekken 8](https://www.bandainamcoent.com/news/tekken-8-patch-notes-v2-02) Ghosts | Plays; picks an aggressive, defensive or balanced stance; six live commands; praise and scold feedback; learning switch | Commands only bias learned actions; learning method undisclosed; no usage data found |
| [AI Arena](https://aigamechangers.substack.com/p/people-will-use-machine-learning) (web3) | Demonstrations; per-session choice of features to learn; action-probability inspector; fixed NFT stats | Web3 tier capped at about 400 slots by design; \$11M raised; token foundation dissolving since July 2026 |
| Smash amiibo ([SmashWiki](https://www.ssbwiki.com/Figure_Player)) | Learns by fighting, levels 1–50; Ultimate adds a learning switch and permanent buffs | Damage scales 0.9× to 1.3× with level; fan scene inspects figures and bans some buffs and characters |
| [Forza Drivatars](https://gamermatters.com/ai-drivatars-in-new-forza-motorsport-wont-learn-how-to-drive-like-your-friends-so-they-can-drive-better/) | None; cloned passively from each player's driving | Removed from Forza Motorsport (2023) over unsafe driving; kept in Forza Horizon 6, where one clone went viral for ramming (one article) |
| NERO ([Stanley et al. 2005](https://www.cse.unr.edu/~bdbryant/papers/stanley-2005-tec.pdf)), research | Reward-weight sliders; player-placed enemies, turrets and walls | 90% of agents learned to approach an enemy within 99.7 s on average; wall-fighters won 10 of 10 battles against seekers |
| [Karpov et al. 2011](https://nn.cs.utexas.edu/?karpov:gecco11), research | Advice, shaping or demonstration from study participants | Human-assisted evolution beat manual scripting; the best method depended on the task |

**This review found no published engagement, retention or satisfaction data for any train-your-fighter mode.** It also found no data on whether shipped levers change a fighter's style. Reception evidence is anecdotal.

### Shipped learned opponents: etiquette and difficulty

GT Sophy is the best-documented case for etiquette ([Wurman et al. 2022](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf)). Plain self-play left it unprepared for human imprecision, training only against the built-in AI made it too aggressive, and blame-modelling penalties produced policies judged much too aggressive. The published recipe combined conservative collision penalties, hand-picked opponent populations, and expert-chosen race situations sampled in fixed proportions throughout training. Opponent pools in general are covered in [§3](#3-training-agents-against-each-other). Gran Turismo 7's 2023 Race Together event set difficulty with car-power gaps, and Sony AI said the agent itself was not weakened ([Gran Turismo 7](https://www.gran-turismo.com/us/news/00_4957003.html)). This review found no published method for later versions.

Tencent's Honor of Kings AI is the largest deployment of an RL team-fight opponent this review found ([Ye et al. 2020b](https://arxiv.org/abs/2011.12692)). In a May 2020 public test open only to top-ranked players, who earned rewards for beating it, it won 97.7% of 642,047 matches with human-like latency and action rates. The paper also documents checkpoint-based difficulty in a shipped game. Much weaker earlier checkpoints went into Honor of Kings as a mode for all levels. For difficulty settings in a shipped fighting game, see [§2](#2-fighting-games-and-duels-what-has-been-done).

| Agent | Human-likeness limit | Difficulty or strength setting | Result against humans |
|---|---|---|---|
| GT Sophy ([Wurman et al. 2022](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/nature22.pdf); [Gran Turismo 7](https://www.gran-turismo.com/us/news/00_4957003.html)) | 10 Hz control; no braking advantage over humans | Race Together: player's car more powerful at lower tiers; no published method found for later versions | Team races against four elite drivers: lost 86–70 (July 2021), won 104–52 (October 2021) |
| Honor of Kings AI ([Ye et al. 2020b](https://arxiv.org/abs/2011.12692)) | About 12 frames (193 ms) response, including about 8 frames (133 ms) observation delay; 80.5 actions per minute vs 80.3 for top humans | Much weaker earlier checkpoints shipped as a mode for all levels | 97.7% of 642,047 public matches; 40 of 42 against pro teams |
| Forza Motorsport AI, 2023 ([Forza Drivatars](https://gamermatters.com/ai-drivatars-in-new-forza-motorsport-wont-learn-how-to-drive-like-your-friends-so-they-can-drive-better/)) | Learns the pace of top racers; stops learning after release | 8 difficulty levels; method not stated | None found |
| Nexto ([Necto](https://github.com/Rolv-Arild/Necto)) | Acts every 8 physics ticks; hard-coded kickoffs | Beta knob from best action (1) through random (0) to worst action (−1) | About Grand Champion 1 (*self-reported*) |
| [DareFightingICE](https://ice.ci.ritsumei.ac.jp/~ftgaic/index-R.html) entrants | Game state 15 frames (250 ms) late; one of 40 actions per frame | Same limits for every entrant | Competition between agents; 14 entries in 2020 |
| Phillip II ([slippi-ai](https://github.com/vladfi1/slippi-ai)) | 18 frames (300 ms) or more; newer released models 21 frames (350 ms) | Many agents cover one matchup, newer ones all characters; cloned from replays, then refined with RL | Recorded sets against Zain, Moky and others; reported scores (10–3 over Moky, 3–5 to Zain) come from a prediction-market page (*unverified*) |

### Bot scenes, cheating and agent ladders

Nexto, a Rocket League bot built with the community's RLGym library, trained on many sped-up game instances with a custom distributed system (hardware not documented). It reached about Grand Champion 1, within the top 1% in 1v1, 2v2 and 3v3 ([Necto](https://github.com/Rolv-Arild/Necto)) (*self-reported*). [RocketSim](https://github.com/ZealanL/RocketSim), a standalone C++ simulator of the game's physics, later made fully headless training possible, the kind of setup [§7](#7-stack-and-compute-budget) recommends. In January 2023, according to Kotaku, someone took Nexto from the public repository, built tools to run it online and cheated in ranked play. In a Reddit Q&A that Kotaku reported, the RLGym authors said Psyonix had asked them not to publicly release more bots that strong until the situation was under control (*unverified*). Reports of ML-bot cheating continued in 2025–26, and Psyonix reportedly made Easy Anti-Cheat mandatory for online play on PC from 28 April 2026. This review found no evidence of its effect yet.

The [RLBot Championship 2025](https://docs.google.com/document/d/1g5hNT_B7Sqp8HWo-wmCBc7RRgJM-O6JcQXpzhQVU_wc) keeps submissions private, bars people who broke Psyonix's terms, runs separate brackets for hard-coded and ML bots, and requires entries to beat Psyonix's Pro bot. In Melee, [slippi-ai](https://github.com/vladfi1/slippi-ai), which plays top humans online, asks users to keep it off Slippi's ranked and unranked ladders.

Programming competitions share a few ladder practices. [CodinGame](https://forum.codingame.com/t/codebusters-final-ranking/1730) found that TrueSkill, a Bayesian skill rating, has a short memory, letting lucky streaks reorder close bots. For one 2016 contest it averaged ratings over 200 extra matches for the top 150. Battlecode brings a new game each year, with sprint tournaments, a scrimmage ladder and a streamed final ([Battlecode 2026](https://releases.battlecode.org/specs/battlecode26/1.0.3/specs.pdf)). Neural MMO 2023 capped compute and retrained top entries to verify them ([Suárez et al. 2025](https://arxiv.org/abs/2508.12524) (*preprint*)). Kaggle's Game Arena rates each Werewolf role separately, since traditional ratings often conflate skill with role base rates ([Doerschuk-Tiberi et al. 2026](https://arxiv.org/abs/2609.31473) (*preprint*)). Ladders also need maintainers; the streamed fighting-game ladder of [DIAMBRA Arena](https://github.com/diambra/arena) has had no library release since April 2024.

### Communication in competitions and showcases

In [RoboCup 2D](https://rcsoccersim.readthedocs.io/en/latest/soccerserver.html) simulated soccer, a player's 10-character message is heard by both teams within 50 m. It is the only non-language competition channel in this section that opponents overhear, and the server manual reports no outcomes ([§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers)). [Pommerman](https://github.com/MultiAgentLearning/playground/blob/master/docs/competitions.md)'s 2019 Team Radio let teammates exchange two small integers per turn. This review found no analysis of radio use across its entries; in the one published Team Radio agent it found, switching off its hand-designed radio changed win rates by at most 3.2 points ([Meisheri & Khadilkar 2020](https://arxiv.org/abs/2011.00424); [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat)).

[Battlecode 2026](https://releases.battlecode.org/specs/battlecode26/1.0.3/specs.pdf) made talk costly. Each team's bot controls rats. The two teams start out cooperating against NPC cats, and either can backstab at any time. Squeaks reach nearby allied rats and the cats, which chase the sound; enemy rats do not hear them. Strategies split. The team Lorem Ipsum cut back squeaking after cats kept killing its rats, then found the cut broke half its bot; the second-place team, Generalized Stroke's Theorem, had every baby rat squeak every turn during fights.

| Event | Channel | Who hears it | What was reported |
|---|---|---|---|
| [RoboCup 2D](https://rcsoccersim.readthedocs.io/en/latest/soccerserver.html) | 10-character messages; at most one heard per team every second cycle; coach messages delayed and rationed | Both teams within 50 m | Specification only; no outcomes reported |
| [Pommerman](https://github.com/MultiAgentLearning/playground/blob/master/docs/competitions.md) Team Radio (2019) | Two integers from 1 to 8 per turn; fog of war; 100 ms per action | Own teammate | Winners listed; in one published Team Radio agent, switching off its radio moved win rates by at most 3.2 points ([Meisheri & Khadilkar 2020](https://arxiv.org/abs/2011.00424)) |
| [Battlecode 2026](https://releases.battlecode.org/specs/battlecode26/1.0.3/specs.pdf) | One squeak per rat per turn, lasting 5 rounds; 64-integer array only rat kings can write | Allies within radius 4, plus neutral cats that chase it | Mixed: one team rationed and regretted it, another squeaked every turn; one team says most games ended in backstabs |
| Neural MMO 2023 ([Suárez et al. 2025](https://arxiv.org/abs/2508.12524)) | Entrant-built; one top team added an attention-based channel | Own team | Another top team disabled item-giving because the tasks did not reward teamwork |
| Game Arena Werewolf ([Doerschuk-Tiberi et al. 2026](https://arxiv.org/abs/2609.31473)) | Public dialogue plus private channels; private reasoning logged with each action | All players hear public dialogue; private channels kept separate; viewers see a reasoning panel | 31,472 games; ratings split by role |
| AI Diplomacy ([Duffy 2025](https://every.to/p/how-we-made-ai-diplomacy-work)) | Natural-language negotiation; private diaries; relationship scores from −2 to +2 | Other players; viewers see diaries and scores | About 50,000 live Twitch viewers (*self-reported*); over \$100 per game |

Most new communication-centred competitions and showcases since 2025 use language-model agents ([§5.5](#55-language-models-talkers-coaches-and-commentators)). AI Diplomacy streamed seven LLMs negotiating, with their private diaries and relationship scores on screen, to about 50,000 live viewers ([Duffy 2025](https://every.to/p/how-we-made-ai-diplomacy-work)) (*self-reported*). Game Arena's viewer shows each model's private reasoning ([Doerschuk-Tiberi et al. 2026](https://arxiv.org/abs/2609.31473)). Showing private intent beside public talk is a design hypothesis backed by one viewer count; this review found no test of it. This review found no shipped game that shows players messages agents learned to send each other. The signalling in this section's shipped games and public bots is scripted, like Sophy's emoticons in [Gran Turismo 7](https://www.gran-turismo.com/us/news/00_4957003.html) and Toxic Nexto's taunts ([Necto](https://github.com/Rolv-Arild/Necto)), or runs from human to agent, like Tekken 8's commands.

> **What this means for your game**
>
> - **Coach or manager.** Offer several levers (demonstrations, style sliders, praise and scold, a few commands, an inspector), since in the one measured comparison this review found, the best lever depended on the task. This review found no test of coach-chosen message meanings. Log whether your levers change style and keep players.
> - **Opponent.** Pure clones were reported to be easier to beat than their owners and to copy bad habits. Fine-tune clones with RL, as slippi-ai does, and filter demonstrations toward explicit etiquette before clones meet strangers.
> - **Difficulty.** Pair action noise (Nexto's knob) with earlier checkpoints, which Honor of Kings shipped. The delays here, 15 frames (250 ms) at DareFightingICE and 18 frames (300 ms) or more for slippi-ai, served fairness, so playtest delay before using it as a difficulty dial.
> - **Spectator ladder.** Average ratings over many matches, rate 2v2 roles separately if they differ, keep scripted reference bots, show bot details on stream, and test top entrants with fresh exploiters ([§3](#3-training-agents-against-each-other)). If you also run human ranked play, keep top agents private.
> - **Messages on screen.** Show play calls and messages to spectators as [§1](#1-what-id-build) plans, and A/B-test whether viewers follow them.

> **Still open**
>
> - Whether any train-your-fighter mode keeps players; this review found no retention data.
> - Whether praise and scold, commands, sliders or feature choices yield distinct, controllable, competitive fighters.
> - How to make learned agent-to-agent signals legible to spectators.
> - How to keep clone-versus-clone ladders balanced, and released agents out of human ranked play, without manual bans.

[Back to the contents](#contents)

## 7. Stack and compute budget

Of the stack's three layers (simulation, training and shipping), the simulation sets the budget. At 20,000–40,000 end-to-end steps per second, a FootsiesGym-sized study (25 million steps per run, five seeds) takes under two hours; the ML-Agents course recipe would need about a week. Among the libraries checked, built-in self-play is mostly tied to Unity, unreleased or narrow. This review found no agent-to-agent message API in the ML-Agents, PufferLib or Godot RL Agents docs, so a message channel will probably need custom code. Policies exported to ONNX run in Unity, Godot desktop and browsers, but this review found no per-frame latency benchmarks for small policies.

### Simulation sets the budget

Environment-only throughput times the simulator alone. End-to-end throughput includes inference and learning, and only it predicts training time.

| Setup | Hardware | Steps per second | What it measures |
|---|---|---|---|
| FootsiesGym, headless Unity build ([McDonald et al. 2026](https://arxiv.org/abs/2607.06514)) | 24-core workstation, 1 or 4 processes | about 19,000; about 52,500 | Environment only |
| FootsiesGym C port, README figures (*self-reported*) | 24 CPU threads; one RTX 3090 | about 33M; about 154M with a jitted JAX loop over about 1M games (about 118M through PyTorch) | Environment only |
| ML-Agents SoccerTwos 2v2 recipe ([Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit7/hands-on)) | Hardware not given (the course says a simple laptop is good enough); 8 game copies | about 170–280 (5M steps in 5–8 h, depending on hardware) | End to end; MA-POCA trainer with self-play |
| Kinetix generalist training ([Matthews et al. 2025](https://arxiv.org/abs/2410.23208)) | One L40S | about 20,000–40,000 (7–14 h per 1B steps) | End to end |
| Jax2D physics inside a PPO loop ([Matthews et al. 2025](https://arxiv.org/abs/2410.23208)) | One L40S plus a 128-core server; 32,768 environments | 824,000 | End to end; best-case microbenchmark |
| PufferLib 2.0 trainer ([Suarez 2025](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_151.pdf)) | One RTX 4090 | 0.3M–1.2M | End to end; best case, models of 150k–1M parameters |
| PufferLib 3.0 and 4.0 trainers ([PufferLib](https://github.com/PufferAI/PufferLib)) (*self-reported*) | One RTX 5090 (4.0) | 3M–5M (3.0); 15M–20M (4.0, Breakout) | End to end; best case, tiny sweep-tuned models |

FootsiesGym's C port gives results bit-identical to the Unity game, per its README (*self-reported*). By this review's arithmetic, it steps roughly 600–3,000 times faster than the best headless Unity setup (4 processes), environment only, with random actions. The ML-Agents rate is lower still because it counts learning through a gRPC link and trainer loop; FootsiesGym's headless Unity build alone runs tens of thousands of steps per second. Best cases overstate real runs. The paper behind Jax2D's 824,000 steps/s trained its own generalist agents at about 20,000–40,000 ([Matthews et al. 2025](https://arxiv.org/abs/2410.23208)), and self-play adds inference for frozen opponents. EnvPool batches C++ simulations across CPU cores ([Weng et al. 2022](https://arxiv.org/abs/2206.10558)); Madrona batches multi-agent worlds on one GPU but was last pushed in November 2025 ([Shacklett et al. 2023](https://madrona-engine.github.io/)).

Wall-clock time is roughly steps per run divided by the end-to-end rate, times seeds and variants. FootsiesGym's baselines used 25M steps per run and five seeds, so 125M steps make one small 1v1 study. The four-condition 2v2 comparison in [§1](#1-what-id-build) is four such studies (500M steps) only if 2v2 needs no more steps than 1v1. FightLadder's population runs used about 250M steps each (below the table), and at that size the comparison grows to 5B steps. PufferLib's soccer and tron self-play configs run to about 1B steps. Physics humanoid fighters also need about 1B samples but step far more slowly (1–3 days per model on one RTX 3090; [§4](#4-3d-physics-fighters-what-they-cost)), so the 1B column does not apply to them.

| End-to-end rate | Time for 25M steps (one run) | Time for 125M (five seeds) | Time for 500M (four conditions) | Time for 1B steps |
|---|---|---|---|---|
| 170–280 steps/s (ML-Agents course recipe) | 25–41 h | 5–8.5 days | 3–5 weeks | 6–10 weeks |
| 20,000–40,000 steps/s (Kinetix, one L40S) | 10–21 min | 52–104 min | 3.5–7 h | 7–14 h |
| 0.3M–1.2M steps/s (PufferLib 2.0 best case) | 21–83 s | 2–7 min | 7–28 min | 14–56 min |

Read the bottom row as a best case. FightLadder's population runs on emulated fighters used about 250M steps (FSP, PSRO) and about 650M per side (league) on a server with 8 A6000 GPUs and 192 CPUs, with no wall-clock time reported ([Li et al. 2024a](https://arxiv.org/abs/2406.02081)). This review found no CPU-only training figures for modern fast stacks; SlimeVolleyGym's single-thread PPO from 2020 took about an hour per million steps ([Ha 2020](https://github.com/hardmaru/slimevolleygym/blob/master/TRAINING.md)).

### Training libraries and fighting-game platforms

Among the stacks checked, ML-Agents has the most turnkey in-engine team self-play, PufferLib's 5.0 branch the fastest trainer with built-in self-play, and RLlib the most flexible Python option. OpenSpiel and FightLadder's baselines cover population methods in narrower scopes ([§3](#3-training-agents-against-each-other) explains them). This review found no self-play tooling in JaxMARL ([Rutherford et al. 2023](https://arxiv.org/abs/2311.10090)), Kinetix or VMAS.

| Library | Status, November 2026 | Self-play and teams | Catch |
|---|---|---|---|
| [PufferLib](https://github.com/PufferAI/PufferLib) 5.0 branch | MIT; default branch, last commit 14 Oct 2026; PyPI still 3.0.0 (June 2025) | Frozen-checkpoint pool; self-play configs for slimevolley (about 152M steps), soccer and tron (1B), on 5.0 only | Tuned before a trainer change ("stale actor + RNN carry") that blocked a similar environment; pin a commit |
| [ML-Agents](https://docs.unity3d.com/Packages/com.unity.ml-agents@4.2/changelog/CHANGELOG.html) | 4.0 (Aug 2025, Unity 6), 4.1 (Jul 2026), 4.2 (30 Oct 2026); PyPI mlagents still 1.1.0 (2024) | Ghost trainer with a window of past opponents, team swaps and Elo; MA-POCA for teams | Unity-bound speed; staff called a 2025 deprecation label an error |
| [RLlib](https://docs.ray.io/en/latest/rllib/new-api-stack-migration-guide.html) | Ray 2.60.0 (4 Nov 2026); new API stack on by default | Footsies self-play example; AlphaStar-style league example on OpenSpiel's markov_soccer | Self-play lives in callbacks and a policy-mapping function the project maintains |
| [OpenSpiel](https://github.com/google-deepmind/open_spiel/releases) | 2.0 (14 Jul 2026), 2.0.2 (12 Aug 2026) | PSRO, NFSP, fictitious play and AlphaZero; Elo added in 2.0 | Aimed at turn-based and extensive-form games |
| FightLadder baselines ([Li et al. 2024a](https://arxiv.org/abs/2406.02081)) | Released with the ICML 2024 paper | IPPO, two-timescale IPPO, FSP, PSRO and league on Stable-Baselines3 | Emulated 1v1 fighters only; PPO exploiters beat every baseline |
| BenchMARL ([Bettini et al. 2024](https://arxiv.org/abs/2312.01472)) | PyPI 1.5.2 (Feb 2026) | MAPPO, IPPO, QMIX and others; graph-network message passing between agents | This review found no self-play support |
| [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents) | PyPI 0.8.2 (Feb 2025); repo commits through June 2026, so install from GitHub | Several named policies through RLlib, pinned to `ray[rllib]<=2.38.0` | This review found no self-play in its docs; ONNX inference needs the C# build |

| Fighting-game platform | What it offers | Speed and delay | Status |
|---|---|---|---|
| FootsiesGym ([McDonald et al. 2026](https://arxiv.org/abs/2607.06514)) | Open 2D fighter, no ROM; PettingZoo Parallel API; 85-number observations, 6 actions; CleanRL and RLlib examples, paper code unreleased | C port as above; default delay 8 frames (133 ms) | GPL-3.0; on PyPI since Aug 2025, 1.1.0 on 3 Nov 2026 |
| FightLadder ([Li et al. 2024a](https://arxiv.org/abs/2406.02081)) | Five emulated commercial fighters, including Street Fighter II and III; Elo, exploiter tests, human-play interface | About 1,936 frames/s | Code released with the ICML 2024 paper |
| [FightingICE](https://github.com/TeamFightingICE/FightingICE) (DareFightingICE since 2022) | Java 2D fighter for annual competitions; Python over gRPC; a separate 2026 LLM AI Competition for models of 7B or fewer | 60 fps; game state reaches AIs 15 frames (250 ms) late | Repo pushed 14 Sep 2026 |
| [slippi-ai](https://github.com/vladfi1/slippi-ai) | Melee agents cloned from human replays, then self-play RL in the Dolphin emulator; public netplay bot | Cloning takes days to a week on one 3080 Ti (*self-reported*); bot delay 18+ frames (300 ms), 21 (350 ms) in newer models | MIT; pushed 4 Nov 2026 |
| stable-retro | Maintained environment library; see [§2](#2-fighting-games-and-duels-what-has-been-done) | Not reported | Release 1.0.1 on 25 Jun 2026 |
| DIAMBRA Arena | Observations are pixels plus selected RAM values | About 500 frames/s per instance | Treat as unmaintained; last PyPI release 2.2.7 (30 Apr 2024), last commit 10 Jun 2024 |

FootsiesGym, FightLadder and FightingICE are all 1v1, and this review found no 2v2 fighting benchmark. FootsiesGym is the closest open analog that needs no game ROM, and FightLadder is the main published self-play benchmark on commercial fighters (results in [§2](#2-fighting-games-and-duels-what-has-been-done)).

### Shipping a policy and passing messages

ONNX, a portable file format for trained networks, is the common export path. Stable-Baselines3's export includes observation preprocessing but not action rescaling or clipping ([Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/guide/export.html)). Unity runs ONNX files through Sentis; the ML-Agents manual says CPU inference with the Burst compiler is faster than GPU for most of its models ([ML-Agents](https://docs.unity3d.com/Packages/com.unity.ml-agents@4.2/changelog/CHANGELOG.html)). [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents) needs Godot's .NET build for ONNX, and the Godot 4.7 docs say C# projects cannot yet be exported to the web. In browsers, [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html) recommends its default WebAssembly (WASM) backend for very light models when a small binary size matters, and WASM threads need a cross-origin-isolated page. [PufferLib](https://github.com/PufferAI/PufferLib) compiles its C environments and a hand-written C forward pass to WebAssembly instead. MUG, a browser framework for human-agent studies with rollback netcode borrowed from fighting games ([McDonald & Gonzalez 2026](https://arxiv.org/abs/2604.15044)) (*preprint*), runs ONNX policies at 30 steps per second, per its docs.

This review found no published per-frame latency benchmark for small policies in any of these runtimes, though at 120 to about 1M parameters, inference for two to four agents is probably cheap. A 2024 ML-Agents issue reported tensor preparation about 24 times slower after the move from Barracuda to Sentis 1.2; a stale bot closed it without a staff reply, and this review found no report of its status under Sentis 2.x. In a 2022 Arm mobile test, frame rate fell beyond about 50 agents because of CPU inference compute.

Maintained environments treat a message as one more action plus an observation. In [MPE2](https://github.com/Farama-Foundation/MPE2)'s simple_crypto task, Alice sends Bob one bit over a public channel with a shared key while Eve tries to read it; JaxMARL, [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator) and EnvPool also carry the MPE tasks, and [OpenSpiel](https://github.com/google-deepmind/open_spiel/releases) has signalling, cheap-talk and bluffing games. BenchMARL's graph neural network policies are the maintained option for learned teammate messaging ([Bettini et al. 2024](https://arxiv.org/abs/2312.01472)), but such differentiable channels suit teammates only, since gradients cannot flow to opponents; anything opponents or spectators read should use discrete tokens ([§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen)). The classic CommNet, IC3Net and TarMAC code in [MAGIC](https://github.com/CORE-Robotics-Lab/MAGIC) needs PyTorch 1.5, the EGG toolkit was archived in August 2026, and this review found no agent-to-agent message API in the ML-Agents, PufferLib or Godot RL Agents docs.

### Pain points and defences

- **API churn.** Gymnasium 1.0 changed vector autoreset, PettingZoo moved MPE out ([PettingZoo](https://github.com/Farama-Foundation/PettingZoo/releases)), RLlib's new stack dropped TensorFlow ([RLlib](https://docs.ray.io/en/latest/rllib/new-api-stack-migration-guide.html)), and Unity's inference runtime went from Barracuda to Sentis to Inference Engine and back to Sentis. Pinned versions (including a PufferLib commit) and a thin PettingZoo-Parallel-style interface the project owns contain it.
- **Trainer bugs.** ML-Agents 4.2.0 fixed PPO and POCA value estimates being overwritten by returns. A 2024 forum report (Ray 2.9.2) of RLlib's league example stalling after one generation got no reply. Tracking win rates against fixed reference bots exposes such stalls.
- **Cycling and overfitting.** FightLadder's independent PPO Elo oscillated around its peak while FSP, PSRO and the league kept improving ([Li et al. 2024a](https://arxiv.org/abs/2406.02081)), and Sample Factory's bot-trained Duel agent overfitted to one opponent type ([Petrenko et al. 2020](https://arxiv.org/abs/2006.11751)). Scripted or no-op opponents first, then frozen checkpoints behind a win-rate gate, is the common recipe. RLlib's Footsies example, for one, starts against a no-op opponent, then one that steps back, and adds a frozen copy of the learner each time it wins 80% against the newest opponent, up to five ([RLlib](https://docs.ray.io/en/latest/rllib/new-api-stack-migration-guide.html)).
- **Disengaged or reactive agents.** FootsiesGym agents almost never used special moves, grew less likely to engage an opponent who stands still, and stayed exploitable; with zero delay they collapsed into purely reactive play ([McDonald et al. 2026](https://arxiv.org/abs/2607.06514)). Tests against a standing opponent, plus exploiter margins, catch this.
- **Delay costs.** FootsiesGym's 12-frame (200 ms) policy did worse against a random opponent than its zero-delay policy. [Firoiu et al. 2018](https://arxiv.org/abs/1810.07286) (*preprint*) found plain deep RL got steadily worse as delay grew, up to 15 frames (250 ms) against Melee's built-in AI, and proposed a learned predictive model to undo the delay.

> **What this means for your game**
>
> - Write the fight as a deterministic C simulator behind a PettingZoo-Parallel-style interface, and budget with end-to-end rates. At 20,000–40,000 steps/s the four-condition 2v2 comparison takes 3.5–7 hours at 25M steps per run, or about 1.5–3 days at 250M; at the course recipe's 170–280 steps/s it takes 3–5 weeks, or 7–11 months.
> - For build step 1 in [§1](#1-what-id-build), use FootsiesGym from PyPI (GPL-3.0; check the licence before reusing code) or PufferLib 5.0's slimevolley self-play config pinned to a commit.
> - For the web, use onnxruntime-web on WASM or a C forward pass compiled to WebAssembly, and avoid Godot C#; in Unity, run Sentis on the CPU.
> - Rebuild observation normalization and action post-processing in the game, and time inference per frame on your target devices.
> - Build the 2v2 channel as discrete message actions plus observations, and prototype it on MPE2's speaker_listener and simple_crypto.
> - For agents that face people, use at least 12 frames (200 ms) of delay, as [§1](#1-what-id-build) recommends; FootsiesGym's 8-frame (133 ms) default is faster than the 12 frames Firoiu et al. 2018 treat as the fastest plausible human reaction. Budget extra training at higher delays.

> **Still open**
>
> - This review found no public per-frame latency benchmark for small policies in onnxruntime-web, Sentis or Godot.
> - This review found no maintained library that joins fast native environments, league self-play and learned message channels, and no 2v2 fighting benchmark.
> - This review found no test of whether PufferLib 5.0's tuned self-play configs reproduce on its changed trainer.
> - Unreal's Learning Agents and Godot web-inference routes went unchecked, and this review found no CPU-only training rates for modern fast stacks.

[Back to the contents](#contents)

## 8. Open problems you could own

These are the gaps that came up across the research threads and that a small project like yours could address. Each line says where the evidence stands and which part of the plan in [§1](#1-what-id-build) would test it. "Not found" means this review did not find it; the search had limits ([§9](#9-how-this-review-was-made)).

| Open problem | Where it stands | Your plan |
|---|---|---|
| Does a team channel pay off in a real-time fight? | Not found: a comparison of no coordination, a play call and live messages in any real-time team game, tested against exploiters. [§5.3](#53-teammates-in-2v2-play-calls-versus-live-chat) | Build step 5, the four-variant comparison |
| Learned communication in fighting games | Not found for 2D fighters, physics fighters or 2v2 brawlers. [§2](#2-fighting-games-and-duels-what-has-been-done), [§4](#4-3d-physics-fighters-what-they-cost), [§5.1](#51-how-agents-learn-to-talk-and-how-to-tell-if-they-listen) | 2v2 with vision cones and callouts |
| Readable to spectators, hidden from opponents | The tension between legible and secret signals has been studied only in toy games and planning, as far as this review found. [§5.2](#52-talking-to-rivals-cheap-talk-lies-and-eavesdroppers), [§5.4](#54-feints-and-bluffs-signalling-through-moves) | The hear-it switch, with spectator tests |
| Feints that are learned, not scripted | Emergent feints in real-time duels are anecdotal, and the learned feints whose payoff was measured came from templates. Not found: a deception score against a co-learning opponent's beliefs. [§5.4](#54-feints-and-bluffs-signalling-through-moves) | Cancellable wind-ups plus wrong-way-commit logging |
| Cheap exploitability tests for real-time games | Learned exploiters give only lower bounds and can be costly. [§3](#3-training-agents-against-each-other), [§5.4](#54-feints-and-bluffs-signalling-through-moves) | Periodic exploiter runs on one machine |
| Fun and style, not just win rate | Not found: engagement or retention data for any train-your-fighter game, or data on whether its levers change a fighter's style. RL also drifts from human style. [§2](#2-fighting-games-and-duels-what-has-been-done), [§6](#6-games-where-players-train-or-program-fighters) | Playtests of passivity, variety and coaching levers |
| How people read agent signals | Not found: studies of feints or callouts in game animation, with teams or with spectators. [§5.4](#54-feints-and-bluffs-signalling-through-moves), [§5.5](#55-language-models-talkers-coaches-and-commentators) | Spectator view with play calls and callouts |
| Per-frame inference cost of small policies | Not found: public benchmarks for browsers, Unity Sentis or Godot. [§7](#7-stack-and-compute-budget) | Measure it when you ship |

Each row is a gap in published work, which is not the same as a gap in practice: studios may have tried some of these and kept the results private. Even so, a careful write-up of the comparison in build step 5 would be a useful public result.

[Back to the contents](#contents)

## 9. How this review was made

This review was compiled between 14 and 23 November 2026 with AI research agents. Each step had a separate check, so that no single pass could put an error into the report unchallenged.

1.  **Research.** Eight threads covered fighting-game RL, self-play methods, the foundations of learned communication, communication under competition, physics-based competition, tooling, language-model work, and games that let players train or program AI. A completeness critic then named three gaps, and each got its own thread: 2v2 coordination theory, signalling through moves, and talking AI squadmates in shipped games. Researchers read primary sources: papers, repositories, patch notes and official engineering blogs.
2.  **Source checks.** For each thread, a separate checker opened every cited source, confirmed or corrected what the thread said about it, and added important works the thread had missed. Of 262 source entries (199 distinct works, since some appear in several threads), 134 were confirmed as written, 63 needed corrections, and checkers added 65. Checkers also flagged overstated conclusions in each thread.
3.  **Writing and fact-checks.** Conflicts between threads were settled first, as house rulings that every writer followed. Writer subagents then drafted sections 2 to 7 only from the checked data, with the corrections applied, and a separate fact-checker compared each draft with that data and fixed what did not match. Network failures cut short the first checks of six sections, so those six were checked again in full. A lead agent wrote sections 1, 8 and 9 and the introduction to section 5.
4.  **Review.** Before publication, five more checkers went back to the primary sources for 21 sets of key figures, most of them used in section 1, and the text was corrected wherever it was off. A separate reviewer critiqued the build plan for feasibility, and its points were worked into section 1. Another checker compared section 1 with the evidence sections, and two final readers went through the whole page, one for contradictions and mismatched numbers, the other for unclear wording and terms used before they were explained. After those fixes went in, two more checkers read the rewritten section 1, one for facts against the evidence sections and the other for style and consistency. Two others checked the last wording edits in sections 2 to 7.

### Limits

- The research agents shared a web-search budget that ran out partway through most threads. After that they opened known sources directly. Coverage of 2025 and 2026 work is therefore incomplete, and statements that something was not found mean only that this review did not find it.
- Some figures come from preprints, community projects, prediction markets or organisers' own reports. They are flagged where they appear.
- Nothing in this report was tested by running code. The throughput figures are other people's measurements on other people's hardware.
- Commercial systems rarely publish their methods, so the shipped-game evidence in [§6](#6-games-where-players-train-or-program-fighters) and [§5.5](#55-language-models-talkers-coaches-and-commentators) rests on patch notes, blogs and press coverage.

Treat this as a well-checked map. Before you commit to a design choice, read the two or three papers behind it, which are linked from the sources list below.

[Back to the contents](#contents)

## 10. Sources

Sources are numbered in order of first citation and grouped by the section that first cites them. *checked* means a checker opened the source and confirmed what the research said about it. *checked, corrected* means the checker corrected some detail, and the text above uses the corrected version. *added by checker* means a checker found the work missing from the research and checked it.

### 1 What I'd build

1.  Firoiu et al. (2017). [Beating the World's Best at Super Smash Bros. Melee with Deep Reinforcement Learning](https://arxiv.org/abs/1702.06230). arXiv preprint. *checked*
2.  McDonald et al. (2026). [FootsiesGym: A Fighting Game Benchmark for Two-Player Zero-Sum Imperfect-Information Games](https://arxiv.org/abs/2607.06514). RLC 2026 Reinforcement Learning & Video Games Workshop. *checked, corrected*
3.  Kang et al. (2025). [Win Fast or Lose Slow: Balancing Speed and Accuracy in Latency-Sensitive Decisions of LLMs](https://arxiv.org/abs/2505.19481). arXiv preprint. *checked, corrected*
4.  Firoiu et al. (2018). [At Human Speed: Deep Reinforcement Learning with Action Delay](https://arxiv.org/abs/1810.07286). arXiv preprint. *checked*
5.  Oh et al. (2019). [Creating Pro-Level AI for a Real-Time Fighting Game Using Deep Reinforcement Learning](https://arxiv.org/abs/1904.03821). arXiv preprint. *checked*
6.  Ritsumeikan ICE Lab (2013-2026). [FightingICE / DareFightingICE (Fighting Game AI Competition platform)](https://github.com/TeamFightingICE/FightingICE). IEEE CIG/CoG competitions 2014-2021; DareFightingICE competitions at CoG 2022-2026; arXiv 2203.01556, 2303.10001, 2312.16010. *added by checker*
7.  Brault et al. (2012). [Detecting Deception in Movement: The Case of the Side-Step in Rugby](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0037494). PLOS ONE 7(6): e37494. *checked*
8.  Firoiu (2020-2026). [slippi-ai (Phillip II): imitation learning from Slippi replays followed by self-play RL](https://github.com/vladfi1/slippi-ai). GitHub (MIT); match results via https://manifold.markets/NBAP/will-a-human-player-defeat-the-ssbm. *checked, corrected*

### 2 Fighting games and duels

9.  Li et al. (2024a). [FightLadder: A Benchmark for Competitive Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2406.02081). ICML 2024. *checked, corrected*
10. Ye et al. (2020a). [Mastering Complex Control in MOBA Games with Deep Reinforcement Learning](https://arxiv.org/abs/1912.09729). AAAI 2020. *checked*
11. Gu (2026). [Scaling pre-training on Melee (HAL)](https://ericyuegu.com/hillclimbing-melee/). Personal blog (2026-10-12); precursor https://ericyuegu.com/behavior-cloning-melee (2025-02-24). *checked*
12. Zhang et al. (2024). [Advancing DRL Agents in Commercial Fighting Games: Training, Integration, and Agent-Human Alignment (Shukai, Naruto Mobile)](https://arxiv.org/abs/2406.01103). ICML 2024. *checked*
13. Thawonmas et al. (2013-2026). [DareFightingICE Competition (formerly Fighting Game AI Competition, 2013-2021)](https://ice.ci.ritsumei.ac.jp/~ftgaic/index-R.html). IEEE CoG competitions; blind AI paper https://arxiv.org/abs/2205.07444; CoG 2026 listing https://cog2026.org/competitions. *checked, corrected*
14. Jaderberg et al. (2018 (arXiv); journal version Science 2019). [Human-level performance in first-person multiplayer games with population-based deep reinforcement learning (FTW, Quake III Arena Capture the Flag)](https://arxiv.org/abs/1807.01281). arXiv 1807.01281; DeepMind blog 30 May 2019 (https://deepmind.google/discover/blog/capture-the-flag-the-emergence-of-complex-cooperative-agents/); I did not open the Science version. *checked, corrected*
15. Gleave et al. (2020). [Adversarial Policies: Attacking Deep Reinforcement Learning](https://arxiv.org/abs/1905.10615). ICLR 2020. *checked, corrected*
16. Tseng et al. (2025 (arXiv v1 June 2024)). [Can Go AIs be adversarially robust?](https://arxiv.org/abs/2406.12843). AAAI 2025. *checked*
17. Wei et al. (2022). [Honor of Kings Arena: an Environment for Generalization in Competitive Reinforcement Learning](https://arxiv.org/abs/2209.08483). NeurIPS 2022. *checked*
18. Wang et al. (2025). [Enhancing Player Enjoyment with a Two-Tier DRL and LLM-Based Agent System for Fighting Games](https://arxiv.org/abs/2504.07425). arXiv preprint (under review). *checked, corrected*
19. Bansal et al. (2018). [Emergent Complexity via Multi-Agent Competition](https://arxiv.org/abs/1710.03748). ICLR 2018. *checked*
20. UTMIST (2025). [UTMIST AI^2 Tournament (1v1 platform-fighter RL tournament)](https://github.com/UTMIST/UTMIST-AI2). Student tournament; entrant repos https://github.com/Elliot-Sones/AI_2 and https://github.com/Finay/Ajax-Bot. *checked*
21. linyiLYi (2023). [street-fighter-ai (SFighterAI)](https://github.com/linyiLYi/street-fighter-ai). GitHub. *checked, corrected*
22. Palmas (2022). [DIAMBRA Arena: a New Reinforcement Learning Platform for Research and Experimentation](https://arxiv.org/abs/2210.10595). arXiv preprint; code https://github.com/diambra/arena. *checked, corrected*
23. Liu et al. (2019). [Emergent Coordination Through Competition](https://arxiv.org/abs/1902.07151). ICLR 2019. *checked, corrected*
24. OpenGenerativeAI (2024). [llm-colosseum: Benchmark LLMs by fighting in Street Fighter 3](https://github.com/OpenGenerativeAI/llm-colosseum). GitHub (built at the Mistral Hackathon 2024). *checked*
25. Thompson (2017 (feature shipped 2015)). [The Killer Groove: The Shadow AI of Killer Instinct](https://gamedeveloper.com/programming/the-killer-groove-the-shadow-ai-of-killer-instinct). Game Developer article; GDC 2016 talk summary at https://gamedeveloper.com/design/video-designing-competitive-game-ai-the-i-killer-instinct-i-way. *checked*
26. Bandai Namco (2025). [TEKKEN 8 ghosts: Super Ghost Battle, Ghost Showdown, Commands in Battle and Action Feedback (patch notes v2.01/v2.02)](https://www.bandainamcoent.com/news/tekken-8-patch-notes-v2-02). Official patch notes (v2.01: https://www.bandainamcoent.com/news/tekken-8-patch-notes-v2-01); beta coverage https://www.pushsquare.com/news/2023/10/tekken-8s-upcoming-beta-will-boast-impressive-ai-ghost-battles. *checked, corrected*

### 3 Training agents against each other

27. Czarnecki et al. (2020). [Real World Games Look Like Spinning Tops](https://arxiv.org/abs/2004.09468). NeurIPS 2020. *checked, corrected*
28. Baker et al. (2019). [Emergent Tool Use From Multi-Agent Autocurricula](https://arxiv.org/abs/1909.07528). ICLR 2020. *checked*
29. Heinrich & Silver (2016). [Deep Reinforcement Learning from Self-Play in Imperfect-Information Games (NFSP)](https://arxiv.org/abs/1603.01121). arXiv preprint; builds on Fictitious Self-Play, ICML 2015 (https://proceedings.mlr.press/v37/heinrich15.html). *checked*
30. Lanctot et al. (2017). [A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning](https://arxiv.org/abs/1711.00832). NIPS 2017. *checked*
31. Unity Technologies (2025 (release_23); docs read at release_21, release_22 and develop). [Unity ML-Agents Toolkit: self-play (ghost trainer) and ELO rating documentation](https://raw.githubusercontent.com/Unity-Technologies/ml-agents/release_21/docs/Training-Configuration-File.md). GitHub docs; also https://raw.githubusercontent.com/Unity-Technologies/ml-agents/release_21/docs/ML-Agents-Overview.md and https://raw.githubusercontent.com/Unity-Technologies/ml-agents/release_21/docs/ELO-Rating-System.md. *checked*
32. Vinyals et al. (2019). [Grandmaster level in StarCraft II using multi-agent reinforcement learning](https://www.nature.com/articles/s41586-019-1724-z). Nature 575, 350 (2019); full text at https://storage.googleapis.com/deepmind-media/research/alphastar/AlphaStar_unformatted.pdf. *checked*
33. Berner et al. (2019). [Dota 2 with Large Scale Deep Reinforcement Learning](https://arxiv.org/abs/1912.06680). arXiv preprint. *checked*
34. Haarnoja et al. (2024). [Learning Agile Soccer Skills for a Bipedal Robot with Deep Reinforcement Learning](https://arxiv.org/abs/2304.13653). Science Robotics 9(89), 2024. *checked*
35. Jiang et al. (2024). [Learning Diverse Risk Preferences in Population-based Self-play](https://arxiv.org/abs/2305.11476). AAAI 2024. *added by checker*
36. Wang et al. (2023). [Adversarial Policies Beat Superhuman Go AIs](https://arxiv.org/abs/2211.00241). ICML 2023. *checked*
37. Liu et al. (2024). [Rethinking Adversarial Policies: A Generalized Attack Formulation and Provable Defense in RL](https://arxiv.org/abs/2305.17342). ICLR 2024. *added by checker*
38. Balduzzi et al. (2018). [Re-evaluating Evaluation](https://arxiv.org/abs/1806.02643). NeurIPS (NIPS) 2018. *checked*
39. Ha (2020). [Slime Volleyball Gym Environment (slimevolleygym) training notes](https://raw.githubusercontent.com/hardmaru/slimevolleygym/master/TRAINING.md). GitHub repository (hardmaru/slimevolleygym). *checked*
40. Bairamian et al. (2024). [Minimax Exploiter: A Data Efficient Approach for Competitive Self-Play](https://arxiv.org/abs/2311.17190). AAMAS 2024. *checked*
41. Bakhtin et al. (2022). [Mastering the Game of No-Press Diplomacy via Human-Regularized Reinforcement Learning and Planning](https://arxiv.org/abs/2210.05492). arXiv preprint, Oct 2022 (later conference version not verified in this check). *added by checker*
42. Yu et al. (2022). [The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games (MAPPO)](https://arxiv.org/abs/2103.01955). NeurIPS 2022 Datasets and Benchmarks. *checked*
43. Xu et al. (2023a). [Fictitious Cross-Play: Learning Global Nash Equilibrium in Mixed Cooperative-Competitive Games](https://arxiv.org/abs/2310.03354). AAMAS 2023. *added by checker*
44. Perolat et al. (2022). [Mastering the Game of Stratego with Model-Free Multiagent Reinforcement Learning (DeepNash)](https://arxiv.org/abs/2206.15378). Science 378(6623):990–996 (2022). *checked*

### 4 3D physics fighters

45. Luo et al. (2024). [SMPLOlympics: Sports Environments for Physically Simulated Humanoids](https://arxiv.org/abs/2407.00187). arXiv preprint. *checked, corrected*
46. Lowe et al. (2017). [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments (MADDPG; multi-agent particle environments)](https://arxiv.org/abs/1706.02275). arXiv 1706.02275 (commonly cited as NIPS 2017; venue not shown on the opened page). *checked*
47. Yin et al. (2026). [RoboStriker: Latent-Space Strategic Games for Autonomous Humanoid Boxing (earlier version: Hierarchical Decision-Making for Autonomous Humanoid Boxing, arXiv 2601.22517)](https://arxiv.org/abs/2608.16195). arXiv (Jan and Aug 2026). *checked, corrected*
48. Won et al. (2021). [Control Strategies for Physically Simulated Characters Performing Two-player Competitive Sports](https://ai.meta.com/research/publications/control-strategies-for-physically-simulated-characters-performing-two-player-competitive-sports/). ACM TOG 40(4) Art. 146 / SIGGRAPH 2021. *checked, corrected*
49. Liu et al. (2022). [From Motor Control to Team Play in Simulated Humanoid Football](https://arxiv.org/abs/2105.12196). Science Robotics 7(69), 2022 (arXiv 2021). *checked*
50. Zhu et al. (2023). [Neural Categorical Priors for Physics-Based Character Control](https://ar5iv.labs.arxiv.org/html/2308.07200). ACM TOG 42 (SIGGRAPH Asia 2023). *checked, corrected*
51. Younes et al. (2023). [MAAIP: Multi-Agent Adversarial Interaction Priors for imitation from fighting demonstrations for physics-based characters](https://arxiv.org/abs/2311.02502). SCA 2023 (per arXiv comments). *checked*
52. Peng et al. (2021-2022). [AMP: Adversarial Motion Priors (2021) and ASE: Large-Scale Reusable Adversarial Skill Embeddings (2022)](https://ar5iv.labs.arxiv.org/html/2205.01906). ACM TOG (SIGGRAPH 2021 / 2022). *checked*
53. Kanervisto & Hautamaki (2019). [ToriLLE: Learning Environment for Hand-to-Hand Combat](https://arxiv.org/abs/1807.10110). IEEE Conference on Games 2019. *added by checker*
54. Google DeepMind MuJoCo team (2025-2026). [MuJoCo XLA (MJX), MJX-Warp and MuJoCo Playground](https://mujoco.readthedocs.io/en/stable/mjx.html). Docs; Playground arXiv 2502.08844. *checked*
55. Peterson et al. (2025). [HARL-A: An Extensible Benchmark Framework for Heterogeneous Multi-Agent Adversarial Reinforcement Learning in IsaacLab](https://arxiv.org/abs/2510.01264). arXiv (Sep 2025, rev. Oct 2026). *checked, corrected*

### 5.1 How agents learn to talk

56. Foerster et al. (2016). [Learning to Communicate with Deep Multi-Agent Reinforcement Learning](https://arxiv.org/abs/1605.06676). NIPS 2016. *checked*
57. Havrylov & Titov (2017). [Emergence of Language with Multi-agent Games: Learning to Communicate with Sequences of Symbols](https://arxiv.org/abs/1705.11192). NIPS 2017. *checked*
58. Singh et al. (2019). [Learning when to Communicate at Scale in Multiagent Cooperative and Competitive Tasks (IC3Net)](https://arxiv.org/abs/1812.09755). ICLR 2019. *checked, corrected*
59. Karten et al. (2023). [Interpretable Learned Emergent Communication for Human-Agent Teams](https://arxiv.org/abs/2201.07452). IEEE Transactions on Cognitive and Developmental Systems. *checked*
60. Das et al. (2019). [TarMAC: Targeted Multi-Agent Communication](https://arxiv.org/abs/1810.11187). ICML 2019. *checked*
61. Hu et al. (2024). [Learning Multi-Agent Communication from Graph Modeling Perspective (CommFormer)](https://arxiv.org/abs/2405.08550). ICLR 2024. *checked*
62. Noukhovitch et al. (2021). [Emergent Communication under Competition](https://arxiv.org/abs/2101.10276). AAMAS 2021. *checked*
63. Eccles et al. (2019). [Biases for Emergent Communication in Multi-agent Reinforcement Learning](https://arxiv.org/abs/1912.05676). NeurIPS 2019. *checked*
64. Lin et al. (2021). [Learning to Ground Multi-Agent Communication with Autoencoders](https://arxiv.org/abs/2110.15349). NeurIPS 2021. *checked, corrected*
65. Lowe et al. (2019). [On the Pitfalls of Measuring Emergent Communication](https://arxiv.org/abs/1903.05168). AAMAS 2019. *checked, corrected*
66. Wang et al. (2020). [Learning Nearly Decomposable Value Functions Via Communication Minimization (NDQ)](https://arxiv.org/abs/1910.05366). ICLR 2020. *checked*
67. Mordatch & Abbeel (2018). [Emergence of Grounded Compositional Language in Multi-Agent Populations](https://arxiv.org/abs/1703.04908). AAAI 2018. *checked*
68. Ellis et al. (2023). [SMACv2: An Improved Benchmark for Cooperative Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2212.07489). NeurIPS 2023 Datasets and Benchmarks. *checked, corrected*
69. Zhao et al. (2026). [HiComm: Hierarchical Communication for Multi-agent Reinforcement Learning](https://arxiv.org/abs/2606.29126). arXiv preprint (under review). *checked, corrected*
70. Li et al. (2024b). [Language Grounded Multi-agent Reinforcement Learning with Human-interpretable Communication (LangGround)](https://arxiv.org/html/2409.17348v2). NeurIPS 2024. *checked, corrected*
71. Tucker et al. (2021). [Emergent Discrete Communication in Semantic Spaces](https://arxiv.org/abs/2108.01828). NeurIPS 2021. *checked*
72. Kottur et al. (2017). [Natural Language Does Not Emerge 'Naturally' in Multi-Agent Dialog](https://arxiv.org/abs/1706.08502). EMNLP 2017 (short). *checked, corrected*
73. Andreas et al. (2017). [Translating Neuralese](https://aclanthology.org/P17-1022/). ACL 2017. *checked, corrected*

### 5.2 Talking to rivals

74. Lewis et al. (2017). [Deal or No Deal? End-to-End Learning for Negotiation Dialogues](https://arxiv.org/abs/1706.05125). EMNLP 2017 (inferred from the paper's acknowledgements; arXiv page lists no venue). *checked*
75. Blumenkamp & Prorok (2020). [The Emergence of Adversarial Communication in Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2008.02616). CoRL 2020. *checked*
76. Sarkar et al. (2025). [Training Language Models for Social Deduction with Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2502.06060). AAMAS 2025. *checked*
77. Kramar et al. (2022). [Negotiation and honesty in artificial intelligence methods for the board game of Diplomacy](https://www.nature.com/articles/s41467-022-34473-5). Nature Communications 13, 7214 (2022). *checked, corrected*
78. Golechha & Garriga-Alonso (2025). [Among Us: A Sandbox for Measuring and Detecting Agentic Deception](https://arxiv.org/html/2504.04072v3). NeurIPS 2025. *checked, corrected*
79. Vanneste et al. (2021). [Mixed Cooperative-Competitive Communication Using Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2110.15762). 3PGCIC 2021 (Advances on P2P, Parallel, Grid, Cloud and Internet Computing), LNNS vol. 343, Springer. *added by checker*
80. Sun et al. (2023). [Certifiably Robust Policy Learning against Adversarial Multi-Agent Communication](https://arxiv.org/abs/2206.10158). ICLR 2023. *checked*
81. Meta FAIR (2022). [Human-Level Play in the Game of Diplomacy by Combining Language Models with Strategic Reasoning (Cicero)](https://ai.meta.com/research/cicero/). Science, November 2022 (venue confirmed via the official facebookresearch/diplomacy_cicero README; the science.org page returned 403). *checked, corrected*
82. Gao et al. (2023). [Towards Effective and Interpretable Human-Agent Collaboration in MOBA Games: A Communication Perspective](https://arxiv.org/abs/2304.11632v1). ICLR 2023. *checked, corrected*
83. Hu et al. (2020). ['Other-Play' for Zero-Shot Coordination](https://proceedings.mlr.press/v119/hu20a.html). ICML 2020 (PMLR 119). *checked*
84. Wongkamjan et al. (2024). [More Victories, Less Cooperation: Assessing Cicero's Diplomacy Play](https://arxiv.org/abs/2406.04643). ACL 2024. *checked*

### 5.3 Teammates in 2v2

85. Celli & Gatti (2018). [Computational Results for Extensive-Form Adversarial Team Games](https://arxiv.org/abs/1711.06930). AAAI 2018 (vol. 32, pp. 965-972 per citing papers); arXiv 1711.06930, Nov 2017. *checked, corrected*
86. Farina et al. (2018). [Ex Ante Coordination and Collusion in Zero-Sum Multi-Player Extensive-Form Games](https://www.mit.edu/~gfarina/2018/collusion-3players-nips18/collusion_3players.nips18.cr.pdf). NeurIPS 2018. *checked*
87. Basilico et al. (2017). [Team-maxmin equilibrium: efficiency bounds and algorithms](https://arxiv.org/abs/1611.06134). AAAI 2017 (per citing papers); arXiv 1611.06134. *checked*
88. Carminati et al. (2026). [Efficient Representations for Team and Imperfect-Recall Equilibrium Computation](https://www.mit.edu/~gfarina/2026/team-imperfect-recall-ai26/team-imperfect-recall-ai26.pdf). Artificial Intelligence (AIJ) 2026; arXiv 2605.01841 (3 May 2026). Extends earlier versions, including the Team Belief DAG paper at ICML 2023.. *checked, corrected*
89. Meisheri & Khadilkar (2020). [Sample Efficient Training in Multi-Agent Adversarial Games with Limited Teammate Communication](https://arxiv.org/abs/2011.00424). arXiv preprint (entry for the NeurIPS 2019 Pommerman TeamRadio competition). *added by checker*
90. Abadi & Andersen (2016). [Learning to Protect Communications with Adversarial Neural Cryptography](https://arxiv.org/abs/1610.06918). arXiv preprint (Google Brain), Oct 2016. *checked*
91. Carminati et al. (2024). [Hidden-Role Games: Equilibrium Concepts and Computation](https://arxiv.org/abs/2308.16017). ACM EC 2024; arXiv 2308.16017 (v5, 2 March 2026). *checked, corrected*
92. McAleer et al. (2023). [Team-PSRO for Learning Approximate TMECor in Large Team Games via Cooperative Reinforcement Learning](https://www.mit.edu/~gfarina/2023/team_psro_neurips23/team_psro_neurips23.pdf). NeurIPS 2023. *checked*
93. Celli et al. (2019). [Coordination in Adversarial Sequential Team Games via Multi-Agent Deep Reinforcement Learning (STAC)](https://arxiv.org/abs/1912.07712). arXiv preprint ('Preliminary version'), Dec 2019. *checked*
94. Lockhart et al. (2020). [Human-Agent Cooperation in Bridge Bidding](https://arxiv.org/abs/2011.14124). Cooperative AI Workshop, NeurIPS 2020; arXiv 2011.14124. *checked*
95. WBF Laws Committee (2017). [The Laws of Duplicate Bridge 2017 (Laws 16, 20, 40, 73)](https://www.worldbridge.org/wp-content/uploads/2017/03/2017LawsofDuplicateBridge-nohighlights.pdf). World Bridge Federation; effective March 2017. *checked*
96. Kita et al. (2024). [A Simple, Solid, and Reproducible Baseline for Bridge Bidding AI](https://arxiv.org/abs/2406.10306). IEEE Conference on Games (CoG) 2024 (accepted version on arXiv). *added by checker*
97. Tian et al. (2020a). [Joint Policy Search for Multi-agent Collaboration with Imperfect Information](https://arxiv.org/abs/2008.06495). NeurIPS 2020 (per first author's page); arXiv 2008.06495. *checked*

### 5.4 Feints and bluffs

98. Rudolph et al. (2025 (v1 Feb 2025; v4 May 2026)). [Reevaluating Policy Gradient Methods for Imperfect-Information Games](https://arxiv.org/abs/2502.08938). ICLR 2026 (per arXiv listing). *checked*
99. Timbers et al. (2022 (arXiv 2020)). [Approximate Exploitability: Learning a Best Response](https://www.ijcai.org/proceedings/2022/484). IJCAI 2022, pp. 3487-3493. *checked*
100. Lanctot et al. (2023). [Population-based Evaluation in Repeated Rock-Paper-Scissors as a Benchmark for Multiagent Reinforcement Learning](https://arxiv.org/abs/2303.03196). TMLR, October 2023. *checked, corrected*
101. Masters & Sardina (2017). [Deceptive Path-Planning](https://www.ijcai.org/proceedings/2017/610). IJCAI 2017, pp. 4368-4375. *checked, corrected*
102. Dragan et al. (2013). [Legibility and Predictability of Robot Motion](https://publications.ri.cmu.edu/legibility-and-predictability-of-robot-motion/). HRI 2013, pp. 301-308. *checked*
103. Fatemi et al. (2024). [Deceptive Path Planning via Reinforcement Learning with Graph Neural Networks](https://arxiv.org/abs/2402.06552). AAMAS 2024 extended abstract. *checked, corrected*
104. Dragan et al. (2015 (RSS version 2014)). [Deceptive Robot Motion: Synthesis, Analysis and Experiments (journal version of 'An Analysis of Deceptive Robot Motion', RSS 2014)](https://publications.ri.cmu.edu/deceptive-robot-motion-synthesis-analysis-and-experiments/). Autonomous Robots 39(3):331-345, RSS'14 special issue; conference version RSS 2014. *checked, corrected*
105. Güldenpenning et al. (2017). [How to Trick Your Opponent: A Review Article on Deceptive Actions in Interactive Sports](https://www.frontiersin.org/articles/10.3389/fpsyg.2017.00917/full). Frontiers in Psychology 8 (DOI 10.3389/fpsyg.2017.00917). *added by checker*
106. Liu et al. (2021). [Deceptive Reinforcement Learning for Privacy-Preserving Planning](https://arxiv.org/abs/2102.03022). AAMAS 2021. *checked*
107. Kulkarni et al. (2020 (arXiv v1 May 2019, v2 Jan 2020)). [Signaling Friends and Head-Faking Enemies Simultaneously: Balancing Goal Obfuscation and Goal Legibility](https://arxiv.org/abs/1905.10672). AAMAS 2020 extended abstract; full version arXiv 1905.10672. *checked*
108. Tian et al. (2020b). [Learning to Communicate Implicitly By Actions](https://arxiv.org/abs/1810.04444). AAAI 2020 (per arXiv comment). *checked*
109. Sokota et al. (2022). [Communicating via Markov Decision Processes](https://proceedings.mlr.press/v162/sokota22a.html). ICML 2022, PMLR 162, pp. 20314-20328. *checked*

### 5.5 Language models

110. Yew & Naranbayar (2026). [MambaGPT-DareFightingICE (Qwen-based fighting-game AI experiments)](https://github.com/throwbackid/MambaGPT-DareFightingICE). GitHub; 3rd place, 2026 DareFightingICE LLM AI Competition. *checked*
111. Tan et al. (2025). [Lumine: An Open Recipe for Building Generalist Agents in 3D Open Worlds](https://arxiv.org/abs/2511.08892). arXiv preprint (Nov 2025). *added by checker*
112. Park et al. (2025). [Orak: A Foundational Benchmark for Training and Evaluating LLM Agents on Diverse Video Games](https://arxiv.org/html/2506.03610v3). arXiv preprint. *checked, corrected*
113. Karten et al. (2026). [The PokeAgent Challenge: Competitive and Long-Context Learning at Scale](https://arxiv.org/abs/2603.15563). NeurIPS 2025 Competition Track (paper on arXiv, March 2026). *checked*
114. Xu et al. (2023b). [Language Agents with Reinforcement Learning for Strategic Play in the Werewolf Game](https://arxiv.org/abs/2310.18940v4). ICML 2024. *checked, corrected*
115. Bailey et al. (2024). [Obfuscated Activations Bypass LLM Latent-Space Defenses](https://arxiv.org/abs/2412.09565). arXiv preprint (v2 Feb 2025). *added by checker*
116. Gupta & Jenner (2025). [RL-Obfuscation: Can Language Models Learn to Evade Latent-Space Monitors?](https://arxiv.org/abs/2506.14261). arXiv preprint (v4 Feb 2026). *added by checker*
117. Toquebiau et al. (2025). [Towards Language-Augmented Multi-Agent Deep Reinforcement Learning (LAMARL)](https://arxiv.org/abs/2506.05236). ECAI 2025. *checked*
118. Liu et al. (2023). [LLM-Powered Hierarchical Language Agent for Real-time Human-AI Coordination (HLA)](https://arxiv.org/abs/2312.15224). AAMAS 2024. *checked*
119. Zhang et al. (2023). [Building Cooperative Embodied Agents Modularly with Large Language Models (CoELA)](https://arxiv.org/abs/2307.02485). ICLR 2024. *added by checker*
120. Nair & Karim (2026). [LLM-Guided Reinforcement Learning for Adaptive NPC Behavior in Multi-Agent Combat Games](https://arxiv.org/abs/2609.02931). arXiv preprint. *checked, corrected*
121. Ma et al. (2023). [Eureka: Human-Level Reward Design via Coding Large Language Models](https://arxiv.org/abs/2310.12931). ICLR 2024. *checked*
122. Afonso et al. (2025). [Self-correcting Reward Shaping via Language Models for Reinforcement Learning Agents in Games](https://arxiv.org/abs/2506.23626). arXiv preprint. *checked*
123. Klissarov et al. (2023). [Motif: Intrinsic Motivation from Artificial Intelligence Feedback](https://arxiv.org/abs/2310.00166). ICLR 2024. *checked*
124. NVIDIA (2025a). [NVIDIA Redefines Game AI With ACE Autonomous Game Characters](https://www.nvidia.com/en-us/geforce/news/nvidia-ace-autonomous-ai-companions-pubg-naraka-bladepoint/). NVIDIA GeForce News, 6 January 2025 (CES 2025). *checked*
125. KRAFTON (2026). [Patch Notes - Update 42.1 (Ally Duo limited-time beta with AI teammate 'Ella')](https://pubg.com/en/news/10179). PUBG: BATTLEGROUNDS official news. *checked*
126. KRAFTON AI (2026). [From Workflow-Based SLM to Autonomous Agent: Evolving PUBG Ally's Architecture](https://krafton-ai.github.io/blog/pubg_ally_nemotron/). KRAFTON AI blog (15 April 2026); follows GDC 2026 talk 'Building a Co-Playable Character: PUBG Ally'. *checked*
127. Singh (2026). [Q&A: How KRAFTON Built PUBG Ally, a Co-Playable Character Powered by NVIDIA ACE](https://developer.nvidia.com/blog/how-krafton-built-pubg-ally-a-co-playable-character-powered-by-nvidia-ace/). NVIDIA Technical Blog, 25 June 2026. *checked, corrected*
128. Kelly (2026). [PUBG's new AI teammate is somehow more useless than my friends](https://www.pcgamesn.com/playerunknowns-battlegrounds/ai-teammate). PCGamesN, 22 June 2026. *checked, corrected*
129. NVIDIA (2025b). [NVIDIA ACE Autonomous Game Characters Debut This Month In inZOI & NARAKA: BLADEPOINT MOBILE PC VERSION](https://www.nvidia.com/en-us/geforce/news/nvidia-ace-naraka-bladepoint-inzoi-launch-this-month/). NVIDIA GeForce News, 13 March 2025. *checked, corrected*
130. KRAFTON (2026). [Safe and Responsible AI, Ally](https://wstatic-prod-boc.krafton.com/common/content/news/20260615/CmOpiwel/Safe_and_Responsible_AI_Ally.pdf). PDF linked from Update 42.1 patch notes (EN/KR/CN). *checked*
131. Lucasfilm, Disney & Epic (2025). [This Will Be a Day Long Remembered: Speak with Darth Vader in Fortnite (with Disney press release "James Earl Jones' Family, Disney, and Epic Games Bring Darth Vader's Iconic Voice to Fortnite — with Interactive Chat Experience")](https://www.starwars.com/news/speak-with-darth-vader-in-fortnite). StarWars.com and thewaltdisneycompany.com, 16 May 2025. *checked, corrected*
132. Wikipedia (2025). [2024-2025 SAG-AFTRA video game strike (Fortnite Darth Vader unfair labor practice charge)](https://en.wikipedia.org/wiki/2024%E2%80%932025_SAG-AFTRA_video_game_strike). Wikipedia (citing AP, NYT, The Verge, Wired, Deadline). *checked, corrected*
133. NVIDIA (2026). [nvigi_godot_extension: Godot bindings for NVIDIA In-Game Inferencing](https://github.com/NVIDIA-RTX/nvigi_godot_extension). GitHub (Apache-2.0). *checked*
134. NVIDIA (2026). [GPU Scheduling for AI (NVIGI In-Game Inferencing SDK documentation)](https://raw.githubusercontent.com/NVIDIA-RTX/NVIGI-Core/HEAD/docs/GpuSchedulingForAI.md). GitHub, NVIGI-Core docs (SDK 1.7; repository README: 8 GB minimum, 12 GB recommended VRAM, driver r555.85+). *checked*
135. Ubisoft (2025). [Ubisoft Reveals Teammates – An AI Experiment to Change the Game (with press release 'Ubisoft Unveils Teammates, Its First Playable Generative AI Experience Through Closed Player Testing')](https://news.ubisoft.com/en-us/article/3mWlITIuWuu0MoVuR6o8ps). Ubisoft News and Ubisoft press release, Paris, 21 November 2025. *added by checker*

### 6 Games where players train fighters

136. ArenaX Labs (2022–2026). [AI Arena (ArenaX Labs): interview with CEO Brandon Da Silva](https://aigamechangers.substack.com/p/people-will-use-machine-learning). AI Gamechangers (Jan 2025); GamesBeat; Crypto Briefing. *checked, corrected*
137. Turn 10 & Playground (2023–2026). [Forza Drivatars: player-learned AI removed in Forza Motorsport (2023), still used in Forza Horizon 6 (2026)](https://gamermatters.com/ai-drivatars-in-new-forza-motorsport-wont-learn-how-to-drive-like-your-friends-so-they-can-drive-better/). Forza Monthly stream (July 2023); press. *checked*
138. Nintendo (Smash 4 and Ultimate; official amiibo tourney 2024). [Figure Player (amiibo) in Super Smash Bros. 4 and Ultimate](https://www.ssbwiki.com/Figure_Player). SmashWiki; My Nintendo News. *checked*
139. Stanley et al. (2005). [Real-time neuroevolution in the NERO video game](https://www.cse.unr.edu/~bdbryant/papers/stanley-2005-tec.pdf). IEEE Transactions on Evolutionary Computation 9(6). *checked*
140. Karpov et al. (2011). [Human-Assisted Neuroevolution Through Shaping, Advice and Examples](https://nn.cs.utexas.edu/?karpov:gecco11). GECCO 2011. *added by checker*
141. Wurman et al. (2022). [Outracing champion Gran Turismo drivers with deep reinforcement learning (Gran Turismo Sophy)](https://www.nature.com/articles/s41586-021-04357-7). Nature 602, 223-228. *checked*
142. Sony AI (2023–2025). [Gran Turismo Sophy in Gran Turismo 7: Race Together (2023), Sophy 2.0 (2023), Sophy 2.1 (2025)](https://www.gran-turismo.com/us/news/00_4957003.html). Gran Turismo 7 (PS5). *checked, corrected*
143. Ye et al. (2020b). [Towards Playing Full MOBA Games with Deep Reinforcement Learning (Honor of Kings AI)](https://arxiv.org/abs/2011.12692). NeurIPS 2020 (arXiv:2011.12692). *added by checker*
144. Necto/Nexto developers (2022). [Necto / Nexto: community Rocket League bots trained with RLGym](https://github.com/Rolv-Arild/Necto). *checked, corrected*
145. ZealanL (2022– (active)). [RocketSim](https://github.com/ZealanL/RocketSim). GitHub. *checked, corrected*
146. RLBot community (2025). [RLBot Championship 2025: information and rules](https://docs.google.com/document/d/1g5hNT_B7Sqp8HWo-wmCBc7RRgJM-O6JcQXpzhQVU_wc). Google Doc; Twitch rlbotofficial. *checked*
147. CodinGame (2016–2025). [CodeBusters Final Ranking (CodinGame ladder methodology)](https://forum.codingame.com/t/codebusters-final-ranking/1730). CodinGame forum. *checked*
148. MIT Battlecode (2026). [Battlecode 2026: Uneasy Alliances (game specification v1.0.3) and team postmortems](https://releases.battlecode.org/specs/battlecode26/1.0.3/specs.pdf). MIT Battlecode (January IAP). *checked, corrected*
149. Suárez et al. (2023 (results 2025)). [Results of the NeurIPS 2023 Neural MMO Competition on Multi-task Reinforcement Learning](https://arxiv.org/abs/2508.12524). arXiv:2508.12524. *checked*
150. Doerschuk-Tiberi et al. (2026). [Game Arena: Strategic LLM Evaluation in Competitive Environments (Kaggle Game Arena)](https://arxiv.org/abs/2609.31473). arXiv technical report (platform launched 2025). *checked*
151. RoboCup SSL maintainers (ongoing (manual updated 2024)). [RoboCup Soccer Simulator (2D) server manual: communication rules](https://rcsoccersim.readthedocs.io/en/latest/soccerserver.html). rcsoccersim documentation. *checked*
152. Resnick et al. (2018–2019). [Pommerman competitions (Team and Team Radio)](https://github.com/MultiAgentLearning/playground/blob/master/docs/competitions.md). NeurIPS 2018 and 2019 competition tracks. *checked*
153. Duffy (2025). [How We Made AI Diplomacy Work](https://every.to/p/how-we-made-ai-diplomacy-work). Every (blog); Twitch livestream. *checked, corrected*

### 7 Stack and compute budget

154. Hugging Face (undated (accessed 2026-11-14)). [Hugging Face Deep RL Course, Unit 7 hands-on: AI vs. AI with SoccerTwos](https://huggingface.co/learn/deep-rl-course/unit7/hands-on). *checked*
155. Matthews et al. (2025). [Kinetix: Investigating the Training of General Agents through Open-Ended Physics-Based Control Tasks (with the Jax2D engine)](https://arxiv.org/abs/2410.23208). ICLR 2025 (oral). *checked*
156. Suarez (2025). [PufferLib 2.0: Reinforcement Learning at 1M steps/s](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_151.pdf). Reinforcement Learning Journal vol. 6 (RLC 2025). *checked*
157. Suarez et al. (2026). [PufferLib 4.0 / 5.0 (dev) with Puffer Ocean C environments](https://github.com/PufferAI/PufferLib). GitHub (MIT); blog and docs at puffer.ai. *checked, corrected*
158. Weng et al. (2022). [EnvPool: A Highly Parallel Reinforcement Learning Environment Execution Engine](https://arxiv.org/abs/2206.10558). NeurIPS 2022; PyPI envpool 1.2.8 (2026-11-08). *checked*
159. Shacklett et al. (2023). [Madrona: An Extensible, Data-Oriented Architecture for High-Performance, Many-World Simulation](https://madrona-engine.github.io/). ACM Transactions on Graphics 42(4), SIGGRAPH 2023; engine MIT-licensed, repo last pushed 2025-11-03. *added by checker*
160. Rutherford et al. (2023 (rev. v6 2026)). [JaxMARL: Multi-Agent RL Environments and Algorithms in JAX](https://arxiv.org/abs/2311.10090). NeurIPS 2024 Datasets and Benchmarks. *checked, corrected*
161. Unity Technologies (2026). [Unity ML-Agents Toolkit 4.x (self-play ghost trainer, MA-POCA, Sentis inference)](https://docs.unity3d.com/Packages/com.unity.ml-agents@4.2/changelog/CHANGELOG.html). Unity package com.unity.ml-agents; GitHub Unity-Technologies/ml-agents. *checked*
162. Ray team (2026). [RLlib (Ray) new API stack and multi-agent self-play examples](https://docs.ray.io/en/latest/rllib/new-api-stack-migration-guide.html). Ray 2.60.0 (PyPI 2026-11-04). *checked*
163. OpenSpiel team (2026). [OpenSpiel 2.0](https://github.com/google-deepmind/open_spiel/releases). PyPI open_spiel 2.0 (2026-07-14), 2.0.2 (2026-08-12). *checked*
164. Bettini et al. (2024). [BenchMARL: Benchmarking Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2312.01472). JMLR 25(217), 2024 (per README citation); PyPI benchmarl 1.5.2 (2026-02-07). *added by checker*
165. Beeching et al. (2021 (paper); release 0.8.2 in 2025). [Godot RL Agents](https://github.com/edbeeching/godot_rl_agents). arXiv 2112.03636; PyPI godot-rl 0.8.2 (2025-02-25). *checked*
166. Stable-Baselines3 maintainers (2026 (docs for 2.9.x)). [Stable-Baselines3 documentation: Exporting models (ONNX, TorchScript, onnxruntime-web, TF.js)](https://stable-baselines3.readthedocs.io/en/master/guide/export.html). SB3 and sb3-contrib 2.9.2 (2026-10-26). *checked*
167. ONNX Runtime team (2026). [ONNX Runtime Web (onnxruntime-web): WASM, WebGPU and WebNN execution providers](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html). npm onnxruntime-web 1.31.1 (2026-10-26). *checked*
168. McDonald & Gonzalez (2026). [CoGrid & the Multi-User Gymnasium: A Framework for Multi-Agent Experimentation](https://arxiv.org/abs/2604.15044). arXiv preprint (cs.HC), April 2026. *checked*
169. Farama Foundation (2026). [MPE2: Multi-Agent Particle Environments](https://github.com/Farama-Foundation/MPE2). PyPI mpe2 1.0.0 (2026-04-03) to 1.1.1 (2026-09-11). *checked*
170. Prorok Lab (2025). [VMAS: Vectorized Multi-Agent Simulator](https://github.com/proroklab/VectorizedMultiAgentSimulator). PyPI vmas 1.5.2 (2025-11-10); last repo push May 2026. *checked*
171. Niu et al. (2021). [MAGIC: Multi-Agent Graph-Attention Communication and Teaming (code with CommNet, IC3Net, TarMAC, GA-Comm baselines)](https://github.com/CORE-Robotics-Lab/MAGIC). AAMAS 2021 (oral). *checked*
172. Farama Foundation (2026). [PettingZoo](https://github.com/Farama-Foundation/PettingZoo/releases). PyPI pettingzoo 1.27.0 (2026-08-13). *checked*
173. Petrenko et al. (2020). [Sample Factory: Egocentric 3D Control from Pixels at 100000 FPS with Asynchronous Reinforcement Learning](https://arxiv.org/abs/2006.11751). ICML 2020; library at samplefactory.dev (PyPI 2.1.1, 2023-06-19). *checked*

### Also checked, not cited above (26)

- Nimpattanavong et al. (2023 (updated arXiv version Dec 2023)). [Achieving Fairness in DareFightingICE Agents Evaluation Through a Delay Mechanism](https://arxiv.org/abs/2312.16010). IEEE CoG 2023 (https://ieeexplore.ieee.org/document/10333247); arXiv 2312.16010. *added by checker*
- Go et al. (2023). [A Phase-Change Memristive Reinforcement Learning for Rapidly Outperforming Champion Street-Fighter Players](https://doi.org/10.1002/aisy.202300335). Advanced Intelligent Systems 5(11):2300335 (publisher page returned 403; abstract read via Crossref). *added by checker*
- Sukhbaatar et al. (2016). [Learning Multiagent Communication with Backpropagation (CommNet)](https://arxiv.org/abs/1605.07736). NIPS 2016. *checked*
- Jaques et al. (2019). [Social Influence as Intrinsic Motivation for Multi-Agent Deep Reinforcement Learning](https://proceedings.mlr.press/v97/jaques19a.html). ICML 2019 (PMLR 97). *checked, corrected*
- Zhu et al. (2024). [A Survey of Multi-Agent Deep Reinforcement Learning with Communication](https://arxiv.org/abs/2203.08975). Autonomous Agents and Multi-Agent Systems 38(1), article 4 (2024). *checked*
- Cao et al. (2018). [Emergent Communication through Negotiation](https://arxiv.org/abs/1804.03980). ICLR 2018. *added by checker*
- Strouse et al. (2018). [Learning to Share and Hide Intentions using Information Regularization](https://arxiv.org/abs/1808.02093). NeurIPS 2018. *checked*
- Liang et al. (2020). [On Emergent Communication in Competitive Multi-Agent Teams](https://arxiv.org/abs/2003.01848). AAMAS 2020. *checked*
- Motwani et al. (2024). [Secret Collusion among AI Agents: Multi-Agent Deception via Steganography](https://arxiv.org/abs/2402.07510). NeurIPS 2024. *added by checker*
- Jin et al. (2024). [Learning to Discuss Strategically: A Case Study on One Night Ultimate Werewolf](https://arxiv.org/abs/2405.19946). NeurIPS 2024 (per the authors' project page; arXiv v2 Jan 2025). *added by checker*
- Hu et al. (2021). [Off-Belief Learning](https://arxiv.org/abs/2103.04000). ICML 2021. *added by checker*
- Kopparapu et al. (2022). [Hidden Agenda: a Social Deduction Game with Diverse Learned Equilibria](https://arxiv.org/abs/2201.01816). arXiv preprint (DeepMind). *added by checker*
- D'Ambrosio et al. (2024). [Achieving Human Level Competitive Robot Table Tennis](https://arxiv.org/html/2408.03906). arXiv (v3 May 2025). *checked*
- Wang et al. (2024). [Strategy and Skill Learning for Physics-based Table Tennis Animation](https://arxiv.org/abs/2407.16210). SIGGRAPH 2024. *checked, corrected*
- Su et al. (2025). [Toward Real-World Cooperative and Competitive Soccer with Quadrupedal Robot Teams](https://arxiv.org/abs/2505.13834). CoRL 2025. *checked*
- Mittal et al. (2025). [Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning](https://arxiv.org/abs/2511.04831). arXiv technical report. *checked, corrected*
- Unity Technologies (2017-2025). [Unity ML-Agents Toolkit](https://github.com/Unity-Technologies/ml-agents). GitHub (Release 23, 2 Sep 2025). *checked, corrected*
- Open-Ended Learning Team (2021). [Open-Ended Learning Leads to Generally Capable Agents (XLand)](https://arxiv.org/abs/2107.12808). arXiv preprint. *checked, corrected*
- Zhang et al. (2025). [Mastering Multi-Drone Volleyball through Hierarchical Co-Self-Play Reinforcement Learning](https://arxiv.org/abs/2505.04317). CoRL 2025. *added by checker*
- Al-Shedivat et al. (2018). [Continuous Adaptation via Meta-Learning in Nonstationary and Competitive Environments (RoboSumo)](https://arxiv.org/abs/1710.03641). ICLR 2018. *added by checker*
- Liu et al. (2025). [SPIRAL: Self-Play on Zero-Sum Games Incentivizes Reasoning via Multi-Agent Multi-Turn Reinforcement Learning](https://arxiv.org/abs/2506.24119). ICLR 2026. *checked*
- Bailis et al. (2024). [Werewolf Arena: A Case Study in LLM Evaluation via Social Deduction](https://arxiv.org/abs/2407.13943). arXiv preprint (Jul 2024). *added by checker*
- Goodfriend (2024). [A Competition Winning Deep Reinforcement Learning Agent in microRTS](https://arxiv.org/abs/2402.08112). IEEE CoG 2024 (arXiv:2402.08112). *checked*
- Zhang & Sandholm (2024). [Exponential Lower Bounds on the Double Oracle Algorithm in Zero-Sum Games](https://arxiv.org/abs/2405.06797). IJCAI 2024 (per author's page); arXiv 2405.06797. *checked*
- Rowlett (2026). [How to Minimize Game Runtime Inference Costs with Coding Agents](https://developer.nvidia.com/blog/how-to-minimize-game-runtime-inference-costs-with-coding-agents/). NVIDIA Technical Blog, 3 March 2026. *checked, corrected*
- SIMA Team (2025). [SIMA 2: An Agent that Plays, Reasons, and Learns With You in Virtual 3D Worlds](https://deepmind.google/blog/sima-2-an-agent-that-plays-reasons-and-learns-with-you-in-virtual-3d-worlds/). Google DeepMind blog, 13 November 2025. *added by checker*

[Back to the contents](#contents)
