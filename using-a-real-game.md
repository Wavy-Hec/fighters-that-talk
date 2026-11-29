# Using a real game instead

A follow-up to the Fighters That Talk review: should the agents train in an existing game, for fun, instead of in a game built from scratch? Facts were checked against primary sources on 28 November 2026, and "estimate" marks timings nobody has measured. The target machine is a CPU-only Linux laptop: 22 threads, 14 GiB RAM with about 5 GiB free, Intel Arc integrated graphics, no NVIDIA GPU, Python 3.12.

## Short answer

Yes. A real game gets agents fighting sooner, doubles as the spectator view, and lets you play against or beside what you trained. If you try only one, try **Rocket League**. It is the only real game here that is free, allows bots offline, trains quickly headless on a CPU, and is built for 2v2. If it has to be a fighting game, use **Super Smash Bros. Melee**, provided you own a disc.

Two limits apply to every option. No existing game combines a fighting game, 2v2 teams and a fast headless simulator, so the communication experiment always needs your own code. And in these games every agent can read the whole match state, so a message between teammates can only carry what the sender intends to do, unless your wrapper hides information.

| If you want | Use | Why |
|---|---|---|
| 2v2 teammates that talk, in a real game you can play | **Rocket League**: train in RocketSim with RLGym v2, then watch and play through RLBot v5, offline | Free. 2v2 is a setting. Headless training runs natively on Linux CPUs. RLBot can show team messages on screen, and you can join as your bot's teammate. |
| A famous fighting game, quickly | **Melee** through slippi-ai | Public agents run on a CPU. Within about a day you can watch AI against AI, or play them with a controller. A fast simulator built from the game's decompilation supports 2v2. Needs a Melee disc you own. |
| A fighting game with no legal or install hurdles | **FootsiesGym**, built on the free indie fighter FOOTSIES | Installs with pip, trains on a CPU the same day, and is already step 1 of the review's plan. 1v1 only. |

## What a real game gives and takes

It gives you:

- A spectator view people recognise, which is step 6 of the review's build plan.
- Built-in opponents to measure against, such as the game's CPU players or Psyonix's bots.
- The chance to play with or against your agents in the real game.

It takes away:

- Control over the rules. You cannot add cancellable wind-ups, vision cones or a callout clock to the game itself, as the review's plan does. In a separate simulator, such as RocketSim or melee-sim-light, you can still limit what each agent observes in your wrapper.
- Speed. Emulated games run near real time unless someone has written a separate fast simulator.
- Simple legal footing. Console and arcade games need a disc or cartridge you own and an image you make from it yourself.
- Online play. Bots are banned from Slippi's ranked and unranked queues and from Rocket League's online modes, so everything here stays offline.

**Why messages may not matter.** When every agent sees the full state, a teammate's message can only say what it plans to do next. The review found weak evidence for channels like that: switching off a hand-designed radio moved win rates by at most about 3 points (§5.1 and §5.3). To give messages something to carry, hide information in your wrapper. Use a vision cone, delay what each agent learns about the far side of the arena, or give each team a secret play call, as step 5 of the review's plan does.

## Option by option

### Rocket League: RLGym v2 and RocketSim to train, RLBot v5 to watch and play

**What it is.** [RocketSim](https://github.com/ZealanL/RocketSim) re-implements Rocket League's physics as a headless C++ library, and [RLGym](https://github.com/RLGym/rlgym) wraps it as a training environment. Since RLGym 2.0, training runs only in RocketSim. [RLBot](https://github.com/RLBot/core) runs your trained bot inside the real game, offline.

**Status.** rlgym 2.0.1 (April 2025) is the current release. rlgym-learn 2.0.0 (August 2026) and rlgym-learn-algos 0.4.2 (September 2026) ship Python 3.12 Linux wheels, and rocketsim 2.2.1 (April 2026) ships a Linux wheel. RLBot core v5.0.0 became the stable release on 27 November 2026. Its Python package is still a pre-release (2.0.0b57), so a plain `pip install rlbot` gets the old v4 framework; use `pip install --pre rlbot`.

**Teams and messages.** Team size is a setting (`FixedTeamSizeMutator`), so 2v2 needs no extra work, and every car can be a learning agent. RLGym v2 passes one `shared_info` dictionary to both the action parser and the observation builder. A message can therefore be part of each car's action and reach its teammate one step later. In the real game, RLBot v5's [MatchComm](https://wiki.rlbot.org/v5/botmaking/matchcomms/) messages carry arbitrary bytes, a team-only flag and an optional display string shown on screen as quick chat. Team-only messages reach only bots on the same team, so a trained team could show its learned callouts on screen.

**Speed and compute.** RocketSim's author benchmarks the C++ library at 114,481 ticks per second on one thread for a 2v2 match (i5-11400). The Python training loop is much slower. The community [RLGym-PPO guide](https://github.com/ZealanL/RLGym-PPO-Guide), written for the older RLGym-PPO stack, shows a sample log of about 6,000 to 8,600 steps per second on unstated hardware. It says bots hit the ball often after a few dozen million steps and become good only after tens of billions, and that 1 billion steps is about 18,500 hours of play. At 5,000 to 10,000 steps per second (estimate), 50 million steps take 1.5 to 3 hours and 1 billion take 28 to 56 hours. A few days of training gives scrappy ball-chasers. Real 2v2 teamwork would take weeks to months on this laptop.

**Playing with it.** An RLBot v5 match config marks each car as an RLBot agent, a human or a Psyonix bot, with one human per match. You can play 2v2 beside your own bot against two Psyonix bots, or play against your agents. Psyonix froze the native Linux build in March 2020, and the current game is Windows-only. It runs on Linux through Proton, and ProtonDB rates it Platinum. Steam no longer lists it, so a new player uses the free Epic Games Store copy through Heroic or Legendary. In RLBot's match config, set the launcher to "Custom" with "heroic" or "legendary"; the plain Epic option does not work on Linux. The game needs an Epic account, 4 GB of RAM (8 GB recommended) and about 20 GB of disk.

**Rules.** Since 28 April 2026, Easy Anti-Cheat must be on for online play, private matches and tournaments on PC. With it off, mods work in offline matches, training, LAN matches and replays. RLBot has launched the game with it off since June 2026, so RLBot matches are offline only. Epic's terms (effective 10 September 2026) forbid bot software that automates play, and they count bots Epic has not approved as cheats. RLBot works through an official Psyonix API in offline mode, but no Epic text names it as approved. In April 2026 Psyonix said bot ban waves would be more frequent. Kotaku reported in January 2023 that a copy of the public Nexto bot had been used to cheat in ranked play, and that Psyonix asked the RLGym authors to hold back bots that strong. RocketSim's README (July 2026) says some bots trained with it are used to cheat in ranked. Keep strong bots private and never run bot tools online.

**Risks.**

- RLBot v5 has only been the stable release since 27 November 2026.
- The game under Proton on the Arc iGPU is untested here, and bots act at the game's frame rate, up to 120 per second.
- RAM is tight with the game and training running together.
- The PyPI release of rlgym-rocket-league (2.0.1) bundles only the standard soccer arena's collision meshes. The package is Apache-2.0, but nothing covers the meshes specifically.
- That release also pins numpy below 2. This pulls an older rlviser-py, which needs an RLViser 0.8 binary, unless you install rlgym from git.
- A rebuild of the game on Unreal Engine 6, reported but not confirmed for 2027, could break RLBot and RocketSim's accuracy.

**First steps.**

1. Install CPU-only PyTorch from PyTorch's CPU package index. The default Linux wheel pulls in CUDA packages.
2. Install `rlgym[rl-rlviser]`, rlgym-learn and rlgym-learn-algos.
3. Run the [official tutorial](https://rlgym.org/Rocket%20League/training_an_agent) on the CPU with far fewer than its 32 processes. Watch the result in RLViser, then set both team sizes to 2. Expect this to take hours (estimate).
4. Later, for the real game: install Rocket League through Heroic or Legendary, take RLBotServer and rlbotgui from RLBot's GitHub releases, and wrap your policy with rlgym-compat 2.x. The example bot template still targets RLBot v4, so expect one to three days of launch debugging and glue code (estimate).

### Super Smash Bros. Melee: slippi-ai, plus melee-sim-light for 2v2

**What it is.** [slippi-ai](https://github.com/vladfi1/slippi-ai) is the open-source pipeline behind Phillip, the Melee bot that has played top professionals. It trains by imitation on human replays, then by self-play. [libmelee](https://github.com/vladfi1/libmelee) drives Slippi Dolphin, the emulator used for online Melee.

**What works on day one.**

- slippi-ai requires Python 3.12 or later, and its CI tests 3.12 and 3.13 on Ubuntu. For CPU play, install it with the ONNX extra (`pip install ".[onnx]"`); models download from Hugging Face on first use.
- `eval_two.py` runs AI against AI in the real game. It also runs you against a model, with a GameCube controller through a Wii U-style adapter or your own Dolphin controller settings.
- About 188 models are public on [Hugging Face](https://huggingface.co/vladfi/phillip-models). Pick the small ones. The 21 MB models (about 10.7M parameters, such as medium-v1) took 1.9 to 2.5 ms per step on a 16-thread desktop CPU. The skill-tier models (about 98M parameters, bronze to super-gm for 18 characters) took 11 to 13 ms of Melee's 16.7 ms frame. Their maintainer says the big models misbehave on slow machines, and Intel integrated GPUs are not supported for acceleration. Run `scripts/benchmark_eval_two.py` first.
- You can also play Phillip over netplay on its maintainer's Twitch channel, which needs no local inference.

**Training your own.** Imitation training takes days to a week on an RTX 3080 Ti. The self-play example targets 96 emulators at about 40 MB each, an RTX 3080 Ti and 64 GB of RAM. It also needs a pickled imitation checkpoint as its teacher, because the Hugging Face files are ONNX exports for play only. On this laptop, expect toy runs only.

**2v2.** Melee has a 2v2 team mode, but slippi-ai's public code is singles only. [melee-sim-light](https://github.com/kyhavlov/melee-sim-light) is a C simulator built from Melee's decompilation that supports two to four players with teams. Its author reports about 120,000 frames per second in one single-threaded batch on a Ryzen 9 9950X3D, about 2,000 times real time. You build it yourself, tuned to your CPU, and it covers the six competitive stages. Every slot takes raw controller input, so a learned message can be one more policy output fed to the teammate. slippi-ai's adapter for it is singles only, so you would write the 2v2 training loop yourself (estimate: one to three weeks). A community 2v2 bot, Doubles Phillip, appears to live on an unmerged "doubles" branch last committed in November 2025, with no public weights.

**Legal and rules.** slippi-ai needs a Melee NTSC 1.02 disc image. Neither repo says how to get one, so make it from a disc you own; rules on personal copies vary by country. In November 2020 Nintendo told the press that a Slippi-based online tournament relied on illegally copied versions of the game. melee-sim-light has no licence, so there is no permission to reuse or redistribute it; keep it private. slippi-ai's README forbids bots on Slippi's ranked and unranked ladders, so play friends by direct connect.

### Retro fighters: stable-retro

**What it is.** [stable-retro](https://github.com/Farama-Foundation/stable-retro) is the Farama Foundation's maintained fork of OpenAI's Gym Retro. Version 1.0.1 (June 2026) has a Python 3.12 Linux wheel and needs no Docker. It now imports as `stable_retro`, and game IDs end in `-v0` (for example `MortalKombatII-Genesis-v0`). Older tutorials and FightLadder use the old names.

**Fighting.**

- **Mortal Kombat II (Genesis).** It ships one two-player save state, `Level1.LiuKangVsJax.2P`, which is the default with `players=2`. That gives one joint action covering both pads and a reward for player 1 only, so agent against agent needs a small wrapper that splits the action and scores both sides.
- **Other two-player states.** Samurai Shodown and WWF WrestleMania: The Arcade Game, both on the Genesis, also have them.
- **One emulator per process.** Parallel training therefore means one process per environment.
- **Street Fighter II.** It has no two-player state in stable-retro. [FightLadder](https://github.com/wenzhe-li/FightLadder) ships one, along with trained Ryu-against-Ryu models and a script for fighting them by keyboard. Its code needs Python 3.8, and porting it to stable-retro is untested.
- **Playing against your model.** [stable-retro-scripts](https://github.com/MatPoliquin/stable-retro-scripts) has `player_vs_model` and `model_vs_model` modes. No trained fighting model ships with it, so you train Mortal Kombat II first.

These games are 1v1, so there is no 2v2 here.

**Compute.** A community PPO agent beat Street Fighter II's final stage after 2.5 million steps. FightLadder's simplest two-player self-play method needed about 46 to 51 million steps per side, and its league method about 640 million. On this laptop, first agents should take hours to two days and basic self-play two to nine days (estimate). League-scale runs would take months.

**Legal.** stable-retro ships no commercial ROMs, and each ROM must match the game's file hash. No product sold today is verified to supply an importable fighting-game ROM. SEGA delisted its Mega Drive and Genesis Classics bundle from Steam on 6 December 2024, and its fighters cannot be imported anyway. Mortal Kombat: Legacy Kollection does not say it ships standalone ROM files. That leaves making a ROM from a cartridge you own.

**DIAMBRA Arena,** which the review listed for Street Fighter III, Tekken Tag Tournament and others, is unusable for new users. Its last release was in April 2024, it requires Docker, and registration and engine-login failures on GitHub have no maintainer replies. On 28 November 2026 its registration page returned 404, its API was down, and its site had become a wallet-based marketplace.

### Other options

| Option | Type | 2v2 | On this laptop | Play against it | Notes |
|---|---|---|---|---|---|
| [FootsiesGym](https://github.com/como-research/FootsiesGym) | Small 1v1 fighter | No | C backend, self-reported at 2.2M steps/s on one desktop thread; a self-play agent the same day | `scripts/local_inference.py` in the repo puts you on player 1 against an RLlib policy; other policies need a small adapter | The review's step 1 testbed. GPL-3.0, Python 3.12+, Linux and macOS. The first run downloads about 125 MB. |
| [DareFightingICE](https://github.com/TeamFightingICE/FightingICE) 7.1 | 1v1 research fighter | No | `--input-sync` lifts the 60 fps cap, so speed depends on your agent; no published figure | Yes, by keyboard, out of the box | Java 21. No licence file; the art is lent by Dimps. The 2026 competition was for language models only, and none is announced for 2027. |
| [slimevb](https://pypi.org/project/slimevb/) (Slime Volleyball) | 1v1 volleyball | An unmaintained 2021 [2v2 version](https://github.com/mgoulao/2v2-Slime-Volleyball) exists | A self-play agent in an afternoon (estimate) | Yes, by keyboard | Gymnasium port of slimevolleygym, which depends on the legacy gym package. |
| [ViZDoom](https://github.com/Farama-Foundation/ViZDoom) 1.3.3 | Doom deathmatch | Team deathmatch is in the engine, with no official example | Fine for small models; pixel networks are slow on CPU | Yes, humans can join a match | Free Freedoom assets bundled; owning DOOM + DOOM II gives the original look. Sample Factory's multiplayer example is the closest ready-made code; install it from git. |
| [HaxballGym](https://github.com/HaxballGym/HaxballGym) | Haxball (top-down football) | The environment supports 1v1 to 4v4, but the training script is 1v1 | Self-reported: a bot trains in minutes on a CPU | 1v1 in the real browser game | MIT. Tiny new project. Not a fighting game. |
| [Pommerman](https://github.com/MultiAgentLearning/playground) | Bomberman-like arena | Yes, with a built-in radio of two words from eight per step | Python env is slow but adequate | Yes, by keyboard | The only option with a team radio built in. Dormant since 2023; its pins date from Python 3.7 and it uses the old gym API. |
| [Unity ML-Agents SoccerTwos](https://huggingface.co/learn/deep-rl-course/unit7/hands-on) | 2v2 soccer | Yes | An overnight run on a laptop | Needs the Unity Editor | The Python trainer needs Python 3.10. The Hugging Face AI vs AI leaderboard is down. |
| [poke-env](https://github.com/hsahovic/poke-env) with Pokémon Showdown | Turn-based battles | Multi battles exist, but need your own four-player client | Small agents train in minutes | Yes, on a local server | Not real-time combat. |

## How this fits the review's build plan

- **Step 1, learn the pipeline on an existing game.** Unchanged. FootsiesGym is still the fastest place to get self-play working. Rocket League's 1v1 tutorial is the real-game alternative.
- **Steps 2 to 4, your own simulator, 1v1 self-play and feints.** With Rocket League, RocketSim stands in for step 2. The league and exploiter lessons in step 3 apply to any game. Feints are fighting-game work, so they need Melee's simulator or your own game.
- **Step 5, 2v2 and communication.** Run the review's four-way comparison in RocketSim 2v2 with a vision cone: a team with no coordination, a play call only, play call plus callouts, and shared vision as the upper bound. Use the same listening test: swap a teammate's message for one sent in a different state and measure how far the receiver's action probabilities move.
- **Step 6, make it a game.** RLBot gives you the real game as the spectator view, with callouts shown on screen.

## Rules to keep

- Stay offline. Never run bots in Slippi's ranked or unranked queues, or bot tools anywhere near Rocket League online.
- Do not publish strong Rocket League bots.
- Make disc and cartridge images only from games you own.
- Keep melee-sim-light and anything built on decompiled code private.
- FootsiesGym is GPL-3.0, so do not copy its code into a closed-source game.
- Use separate Python environments per project. ViZDoom and HaxballGym, for example, install conflicting `pygame` packages.

## Not verified

Nothing here was run on the target laptop, so every laptop timing is an estimate. Also unconfirmed:

- Rocket League's frame rate on Intel Arc under Proton.
- Self-play fine-tuning with slippi-ai on a CPU.
- melee-sim-light's speed on a laptop core, and how well policies trained in it carry over to the real game.
- Whether FightLadder's save states and models load in stable-retro and Stable-Baselines3 2.x.
- Whether ViZDoom's team deathmatch and team chat work in multiplayer as the engine code suggests.
- Sample Factory on Python 3.12.
- The report that Psyonix asked the RLGym authors to hold back strong bots. It rests on press coverage, because the authors' original post could not be opened.

## Sources

- **RLGym:** <https://github.com/RLGym/rlgym>; tutorial <https://rlgym.org/Rocket%20League/training_an_agent>; rlgym-learn <https://github.com/JPK314/rlgym-learn>
- **RocketSim:** <https://github.com/ZealanL/RocketSim>; community guide <https://github.com/ZealanL/RLGym-PPO-Guide>; RLViser <https://github.com/VirxEC/rlviser>
- **RLBot v5:**
  - v5.0.0 release <https://github.com/RLBot/core/releases/tag/v5.0.0>
  - Python package <https://pypi.org/project/rlbot/>
  - Operating systems <https://wiki.rlbot.org/v5/framework/operating-system-support/>
  - Match configs <https://wiki.rlbot.org/v5/botmaking/config-files/>
  - MatchComm <https://wiki.rlbot.org/v5/botmaking/matchcomms/>
- **Rocket League:**
  - Easy Anti-Cheat <https://www.rocketleague.com/news/easy-anti-cheat-comes-to-rocket-league-on-pc-today> and <https://www.epicgames.com/help/rocket-league-c-37599050/gameplay-c-32343914/easy-anti-cheat-is-now-available-in-rocket-league-a10791900>
  - End of native Linux support <https://www.rocketleague.com/news/ending-support-for-mac-and-linux>
  - Epic terms <https://legal.epicgames.com/epicgames/tos>
  - Nexto cheating, January 2023 <https://kotaku.com/rocket-league-machine-learning-cheating-nexto-bot-1849980593>
- **Melee:**
  - slippi-ai <https://github.com/vladfi1/slippi-ai>; models <https://huggingface.co/vladfi/phillip-models>; libmelee <https://github.com/vladfi1/libmelee>
  - melee-sim-light <https://github.com/kyhavlov/melee-sim-light>
  - Nintendo and Slippi, November 2020 <https://www.nintendolife.com/news/2020/11/smash_comp_the_big_house_cancelled_after_cease_and_desist_from_nintendo>
- **Retro fighters:**
  - stable-retro <https://github.com/Farama-Foundation/stable-retro>; stable-retro-scripts <https://github.com/MatPoliquin/stable-retro-scripts>
  - FightLadder <https://github.com/wenzhe-li/FightLadder> and paper <https://arxiv.org/abs/2406.02081>
  - Street Fighter II agent <https://github.com/linyiLYi/street-fighter-ai>
- **DIAMBRA:** <https://github.com/diambra/arena>; open issues on registration and engine login <https://github.com/diambra/arena/issues/118>, <https://github.com/diambra/arena/issues/122> and <https://github.com/diambra/arena/issues/123>
- **Small fighters:**
  - FootsiesGym <https://github.com/como-research/FootsiesGym> and paper <https://arxiv.org/abs/2607.06514>
  - DareFightingICE <https://github.com/TeamFightingICE/FightingICE/releases/tag/v7.1>
  - Slime Volleyball <https://github.com/hardmaru/slimevolleygym>
- **ViZDoom:** <https://github.com/Farama-Foundation/ViZDoom>; FAQ <https://vizdoom.farama.org/faq/>; Sample Factory <https://www.samplefactory.dev/09-environment-integrations/vizdoom/>
- **Other options:**
  - HaxballGym <https://github.com/HaxballGym/HaxballGym>
  - Pommerman <https://github.com/MultiAgentLearning/playground>
  - ML-Agents <https://docs.unity3d.com/Packages/com.unity.ml-agents@4.2/manual/Installation.html>
  - poke-env <https://github.com/hsahovic/poke-env>
