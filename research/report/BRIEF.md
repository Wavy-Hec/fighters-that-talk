# Brief for section writers and fact-checkers: "Fighters That Talk"

## 1. What this is

An indie developer wants to build a game in which reinforcement-learning (RL) agents are trained to fight each other: a fighting game or something close (duel, sumo/ring-out, arena brawl, possibly 2v2 teams). They are especially interested in COMMUNICATION between agents. They asked: what would you suggest, and what have people been doing in this research, especially on communication? Do a deep analysis.

A research phase is complete. Eleven research threads searched the literature, and each cited work was then independently checked against its primary source by a separate checker. The result is one JSON data file per thread. You are writing (or fact-checking) ONE section of the final report, "Fighters That Talk", an HTML page dated 14 November 2026. The editor writes section 1 (the recommendation), the intro to section 5, sections 8-9, and assembles the page. A sources list (section 10) is generated automatically from the data files.

## 2. Report outline (use these ids for cross-references)

- #s1 What I'd build (editor)
- #s2 Fighting games and duels: what has been done
- #s3 Training agents against each other (self-play, leagues, exploiters, measurement)
- #s4 3D physics fighters: what they cost
- #s5 Communication (editor's intro), with subsections:
  - #s5-1 How agents learn to talk, and how to tell if they listen
  - #s5-2 Talking to rivals: cheap talk, lies and eavesdroppers
  - #s5-3 Teammates in 2v2: play calls versus live chat
  - #s5-4 Feints and bluffs: signalling through moves
  - #s5-5 Language models: talkers, coaches and commentators
- #s6 Games where players train or program fighters
- #s7 Stack and compute budget
- #s8 Open problems you could own (editor)
- #s9 How this review was made (editor)
- #s10 Sources (generated)

## 3. The editor's draft recommendation (for alignment)

Your "What this means for your game" box should line up with this plan. If your evidence contradicts any part of it, say so in editor_notes instead of silently following the plan.

- Build a top-down 2D arena brawler: a ring with ring-outs, pillars that block line of sight, and melee moves with visible wind-ups that can be cancelled. Run it in a deterministic, headless simulator written in C or another compiled language, and use the game engine only for rendering. Observations are compact state vectors, not pixels. About 8-16 discrete actions. Human-like reaction delay of 8-15 frames at 60 fps, with a recurrent policy.
- Phase A: learn the training pipeline on an existing environment (FootsiesGym or SlimeVolley) before writing your own.
- Phase B: 1v1 self-play. PPO; an opponent pool that mixes the current policy with frozen past snapshots; dense shaping rewards annealed away; periodic fresh exploiter agents; fixed reference bots; several seeds. Check that agents engage and use varied moves. Invite humans to find exploits.
- Phase C: feints. Make wind-ups cancellable so bluffing becomes a learnable choice. Measure with head-to-head results plus exploiters.
- Phase D: 2v2 with limited vision cones, so each teammate holds private information. Add (1) a secret pre-round play call and (2) a small discrete in-match channel (one token from a vocabulary of 8-16, a few times per second), with a switch for who hears it (own team only, or both teams). Compare no coordination, play call only, play call plus channel, and shared vision, all on the same training budget. Test listening by swapping messages. Test against fresh exploiters.
- Readable messages: a fixed codebook whose meanings are grounded by a supervised term trained on rule-generated callouts. Show messages and play calls to spectators.
- Language models only outside the frame loop: commentary, coaching, or a slow "captain" at about 1 s cadence or between rounds.
- Player-role options: coach or manager of a team (style knobs, demonstrations, praise/scold, codebook choices), spectator ladder, or fight your own agent. Scale difficulty with delay and action noise.

## 4. How to use your data file

Each thread file has: summary; works (each with id, cite_url, what_they_did, key_results, relevance, check_status, checker_corrections); works_added_by_checker (works the checker found missing and checked; ids end in -m1, -m2, ...); answers; lessons; open_problems; recent_developments; uncertain; checker_claim_issues; checker_overall.

Rules:
1. Where a work's check_status is "corrected", checker_corrections OVERRIDE what_they_did and key_results. Read both and use the corrected facts.
2. checker_claim_issues flags statements in the thread's summary, answers and lessons that are overstated or wrong. Apply each "fix". Never repeat a claim the checker flagged unless you apply its fix.
3. works_added_by_checker are verified and citable; often they hold the strongest counter-evidence.
4. Use only facts from the data and the house rulings below. Do not add numbers, dates, venues or results from memory. If you need a fact the data does not support, leave it out. General definitions of standard terms (PPO, Elo, Nash equilibrium) are fine.
5. The house rulings in section 5 override anything in the data files.
6. checker_overall says where the thread is weakest. Be most careful there.
7. Several research threads ran out of web-search budget and fell back to opening known sources directly. Phrase every absence claim as "this review found no ..." and never as "none exists" or "nobody has".

## 5. House rulings (cross-thread conflicts, already resolved)

H1 Opponent sampling. Pure latest-only self-play is risky in games with strong counter-strategy cycles unless it is anchored. Anchors that worked: a KL term toward an imitation policy (slippi-ai's RL trains against the live current policy with a KL-to-teacher weight of 3e-3, with no snapshot pool and no exploiter); search (AlphaZero); very large batches and environment randomization (hide-and-seek). A pool of frozen past snapshots is a cheap default that reduced forgetting and cycling in AlphaStar and in Bansal et al.'s sumo. Neither pools nor leagues prevented exploitable holes (FightLadder; Gleave et al.). The Melee bot of Firoiu et al. 2017 played old copies of itself, so it is not a latest-only example. Its ledge-crouch failure shows that a single-lineage snapshot pool lacks diversity; a six-character population removed it.

H2 Adversarial policies (Gleave et al. 2020). Adversaries trained with under 3% of the victims' training beat self-play MuJoCo humanoids in You-Shall-Not-Pass (86% vs 47% for a normal opponent) and Kick-and-Defend. In Humanoid sumo the adversary convincingly beat 1 of 3 victims. In low-dimensional Sumo Ants the attack largely failed, and vulnerability grew with observation dimensionality. A low-dimensional 2D fighter may be less exposed, but should still be tested with exploiters. Other real-time exploitability evidence: FightLadder (PPO exploiters beat every IPPO, FSP, PSRO and league agent; the best league was exploited 94% of the time); FootsiesGym (PPO best responses; EMAgnet beat PPO head-to-head but was the most exploited).

H3 Communication under competition has its own literature: Cao et al. 2018; Strouse et al. 2018 (hiding or revealing intentions through actions); Blumenkamp & Prorok 2020; Liang et al. 2020; Noukhovitch et al. 2021; Kramar et al. 2022. Human evidence: the large human evaluations are of language agents (Cicero in anonymous online Diplomacy games; an RL Werewolf agent against 160 people; HLA with 60 players; MCC tested with real Honor of Kings players). Human studies of emergent, non-language protocols are few and small (crowdworkers on toy tasks, e.g. Tucker et al. 2021, Karten et al. 2023). This review found no study in which real people join language-grounded MARL teams in real time; LangGround used GPT-4 stand-ins.

H4 Feints in physics duels were seen anecdotally (Bansal et al. 2018 videos; frequency and payoff not measured). Particle worlds have physical-deception and covert-communication tasks (MADDPG). This review found no explicit message channel between physically simulated fighters.

H5 Channel type. Differentiable channels (gradients pass between agents in centralized training: DIAL, CommNet, TarMAC) are for cooperating teammates; gradients cannot flow to opponents. In referential games, REINFORCE-trained discrete messages work routinely but learn more slowly than straight-through Gumbel-softmax; documented failures are for multi-step, decentralized, independently trained agents. Under conflict, Noukhovitch et al.'s Gaussian continuous message with learned variance let receivers exploit senders while discrete tokens were fairer; the effect depends on how the channel is parameterized. For anything opponents or humans read, prefer discrete tokens.

H6 Listening tests. Show listening with in-distribution counterfactual interventions (CIC-style resampling or swapping of messages, measuring how the receiver's policy changes). Show the channel's value by comparing against a no-communication run trained from scratch. Zeroing or removing messages at test time is out-of-distribution and only suggestive (Lowe et al. 2019). Spurious "speaker consistency" arose with a shared network; use separate action and message networks if you report it.

H7 When a team channel helps. Learned team channels beat no-communication baselines where one teammate holds information another needs (the MADDPG covert channel; Vanneste et al.'s hidden targets; NDQ on SMAC maps with sight range 2, against QMIX). Traffic-junction gains (TarMAC 97.1% vs 74.1%) are against same-architecture no-communication ablations, not tuned MAPPO or QMIX. On standard SMAC, MAPPO reports 84-100% median wins on all 23 maps tested; SMACv2 showed that open-loop policies seeing only the timestep and agent ID reach non-trivial, sometimes closed-loop-level win rates on many SMAC maps but fail outright on four. This review found no standardized benchmark comparing communication methods against tuned no-communication and full-information baselines at matched budgets; HiComm (2026 preprint) reports both bounds but gives no seeds or error bars. In the one published 2v2 Pommerman TeamRadio entry (Meisheri & Khadilkar), ablating its hand-designed radio changed win rates by at most about 3 points.

H8 Cheap talk between opponents. Expect costless messages between zero-sum opponents to be uninformative at equilibrium (Crawford & Sobel 1982; Noukhovitch et al. found information transfer negligible at two-thirds of maximal conflict and absent in constant-sum games). Non-converged learners can still leak partial information (Wagner 2012), and costly or committing action signals (wind-ups, feints) follow signalling-game logic, not cheap talk. A liar trained against frozen listeners gained 112-229% (Blumenkamp & Prorok 2020); listeners retrained against that fixed liar recovered; continual co-adaptation was not tested, and other work shows deception surviving against learning listeners (Sarkar et al., impostors in an Among Us-like game).

H9 Team coordination theory. In random 2-vs-1 games, a live channel's average gain over a pre-play token was usually under 5% (up to about 1.75x in the deepest, most imperfect-information trees), and the token's average gain over no coordination was at most about 2.5%; the gaps matter mainly in structured situations such as team rock-paper-scissors mixes (Celli & Gatti 2018). In a simultaneous-move fighter with no private team information, coordinator results give TMECom = TMECor, but TME can still be strictly lower. If opponents see the realized play call before acting, its value falls to the no-coordination level (the research thread's own derivation, not a published result). If opponents see messages but not a private key, the value can be kept (one-time pad), at the cost of readability. Keep two things separate: a secret per-round play call, and a public fixed codebook for messages. Team-PSRO (2023) and STAC (2019) are the deep-RL methods found that target TMECor; STAC only on toy games, Team-PSRO at football scale (1.5B steps on 8 RTX 3090s and 256 CPUs). Population methods help only if each new best response is trained fresh (reset). Nearest real-time 2v2 evidence: in FTW Capture the Flag, agents with no channel beat strong humans; two professional testers with voice chat won 25% of games after 12 hours of practice on procedurally generated maps, but on a single fixed map they consistently beat the agents after six hours by avoiding the agents' preferred routes; the agents also had reaction-time and accuracy advantages.

H10 Bridge bidding. The best reported RL bidder scored +1.24 +/- 0.19 IMPs/board against WBridge5 (Kita et al., IEEE CoG 2024, open source). Lockhart et al.: +0.85 for the self-partnered variant; the frozen-anchor variant scored +0.56 as a team and +0.48 as a compatible partner; self-partnered policy iteration from an imitation start partnered WBridge5 at +0.12 (worse than frozen-anchor training, still slightly better than WBridge5 itself). WBridge5 under double-dummy scoring is described as a weak or "slightly unfair" benchmark.

H11 Mixed play and feints. Rudolph et al. (ICLR 2026): in five turn-based games, tuned generic policy gradient (PPO, PPG, MMD) matched or beat NFSP, PSRO and ESCHER on exact exploitability, with best entropy coefficients of 0.05-0.2 versus library defaults of 0-0.01. This is untested in frame-timed fighters, and FootsiesGym warns that strong entropy regularization may make rare multi-step moves such as specials harder to learn. Report head-to-head results and exploiter margins together; they can disagree (Timbers et al.; FootsiesGym). Liu & Peng's feint paper: template-generated feints in an MPE-based boxing game out-earned opponents without them across four MARL algorithms; the roughly halved exploitability (0.049 vs 0.097) comes from a separate modified AlphaStar experiment used as a diversity proxy; there was no human evaluation, and feints against feint-capable opponents were not tested.

H12 Language-model latency. In one Street Fighter study on one RTX 5090 (reported as NeurIPS 2025; the venue was not confirmed by the checker), a quantized 3B model at about 200 ms per action beat 7B and 14B models, and going faster than about 200 ms gained nothing in that setup. Treat 200 ms as that study's operating point, not a universal floor. A 60 fps frame is 16.7 ms, so 200 ms is about 12 frames. DareFightingICE 2026 added an LLM-only track (models of 7B parameters or fewer, 15-frame delay).

H13 Compute budget model. Always separate environment-only microbenchmarks from end-to-end training throughput (steps per second including learning). Reference points: ML-Agents SoccerTwos about 170-280 trainer steps/s on a laptop (5-8 h for 5M steps); FootsiesGym headless Unity, environment only, 19k-52.5k steps/s on a 24-core workstation; FootsiesGym's C port, environment only, about 33M steps/s on 24 CPU threads and about 154M on one RTX 3090; Kinetix generalist training about 7-14 h per 1B steps on an L40S (about 20-40k steps/s end to end); PufferLib trainer 0.3-1.2M steps/s (2.0, RTX 4090), 3-5M (3.0), 15-20M (4.0, Breakout, RTX 5090), all best case with tiny models; Jax2D 824k steps/s inside a PPO loop with 32,768 environments on an L40S plus a 128-core server. Steps needed: FootsiesGym baselines 2.5e7 steps x 5 seeds; FightLadder league about 650M steps per side on one 8xA6000 + 192-CPU server (no wall-clock time reported); physics humanoid fighters about 1e9 samples with motion priors. Wall-clock time is roughly total steps divided by end-to-end steps per second, multiplied by seeds and variants.

H14 Tekken 8 ghosts. Patch 1.13 (11 Mar 2025): Ghost-vs-Ghost battles in the Lounge with an AGGRESSIVE, DEFENSIVE or BALANCE stance chosen before battle. Patch 2.01 (13 May 2025): TEKKEN GHOST SHOWDOWN (real-time Ghost vs Ghost), an on/off switch for AI learning, deletion of learning data. Patch 2.02 (3 Jun 2025): six real-time commands, "NICE!"/"Don't do that!" action feedback in Ghost vs Ghost, and Ghost Sparring. Commands only bias actions the ghost has already learned. Bandai Namco has not disclosed the learning method.

H15 DIAMBRA Arena. The arena library's last PyPI release was 2.2.7 (30 Apr 2024) and its last commit 10 Jun 2024 (the separate CLI had releases until Jan 2025). About 0.5k FPS per environment instance; observations are pixels plus selected RAM values. Treat it as unmaintained.

H16 Phillip II (slippi-ai). Results come from recorded sets and a prediction-market page, not a paper: it reportedly beat Moky 10-3 (first to 10, Fox ditto) and lost 3-5 to Zain (first to 5). The README says the RL agents have "their own style of play". One agent per matchup; 18+ frames of delay (newer released models use 21). The repo was active in Nov 2026.

H17 Team-versus-team systems. AlphaStar is 1v1: one network controls all of a player's units, so it has no teammates. Genuine team-versus-team systems that used no learned message channel: OpenAI Five (5v5 Dota 2), FTW Capture the Flag (2v2), hide-and-seek, 2v2 simulated soccer, TiZero (11v11 Google Research Football). Liu et al. 2022's humanoid football disabled contact between players, so it is not a contact-fighting template.

## 6. Writing style

- Reader: a solo indie developer who codes and has used some ML, not an RL researcher. Explain each term of art in a short clause at first use, e.g. "PSRO, which grows a population of strategies and trains each new one against a mix of the old ones".
- Lead with the answer: the section's first paragraph states its main conclusion in 2-3 sentences.
- Short, direct sentences. Concrete numbers with units and the conditions they were measured under.
- Write delays as frames at 60 fps with milliseconds in parentheses: "18 frames (300 ms)".
- Hedge exactly as far as the evidence goes: "in one study", "(preprint)", "(self-reported)", "reportedly".
- Address the reader as "you" inside the implications box; elsewhere, describe the work.
- Banned: hype words (groundbreaking, revolutionary, game-changer, cutting-edge, unprecedented); "worth noting", "honest caveat", "it's important to note"; asides set off by em-dashes; "not X, but Y" framing; colon-then-reveal sentences; scare quotes around invented labels; emoji.
- Don't restate other sections at length; cross-reference with <a href="#s3">§3</a>.

## 7. HTML format (strict)

Output ONE HTML fragment: a single <section> element with the id and heading you were given. Nothing outside it: no <html>, <head>, <style> or <script>.

Allowed elements: section, h2, h3, h4, p, ul, ol, li, strong, em, code, a, table, thead, tbody, tr, th, td, div (only class="table-wrap", wrapping each table), aside (class "implications", "open" or "note"), span (only class="flag").

- Citations: <a class="cite" href="CITE_URL" data-src="WORK_ID">Firoiu et al. 2017</a>. href must equal the work's cite_url, and data-src its id, exactly as in your data file. Author format: one author "Surname 2019"; two authors "Surname &amp; Surname 2019"; three or more "Surname et al. 2019". For projects, products, patches and competitions, use the name ("slippi-ai", "Tekken 8 patch 2.02"). Cite at the claim, not in a pile at the end of a paragraph. Cite only works in your data file(s); mention other work without a link, or point to the section that covers it.
- Cross-references: <a href="#s5-3">§5.3</a>.
- Flags, placed right after the claim they qualify: <span class="flag">preprint</span>, <span class="flag">self-reported</span>, <span class="flag">unverified</span>.
- Tables: <div class="table-wrap"><table class="t"><thead><tr><th>…</th></tr></thead><tbody>…</tbody></table></div>. At most 8 rows; cells at most about 25 words.
- Implications box (exactly one per section): <aside class="implications"><p class="aside-title">What this means for your game</p><ul>…3-6 items…</ul></aside>
- Open box (exactly one per section): <aside class="open"><p class="aside-title">Still open</p><ul>…2-5 items…</ul></aside>
- An optional <aside class="note"> for one short caveat or definition.
- Escape &amp;, &lt; and &gt; in text. No inline styles, no images, no classes or ids other than those listed. Subsection ids, if any, must start with your section id (e.g. id="s3-measure").
- Section structure: lead paragraph, then 2-4 subsections under the subsection heading level you were given, at least one key-results table when the section covers systems or papers, then the implications box, then the open box.
