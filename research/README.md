# Fighters That Talk: the research

A research review on training reinforcement-learning agents to fight each other and to communicate. It ends in a build plan for a small game: a top-down 2v2 arena brawler in which each fighter sees only part of the arena and teammates send short callouts.

Open [`fighters-that-talk.html`](fighters-that-talk.html) in a browser. It is a single self-contained page. Only its fonts load from Google Fonts, and it falls back to system fonts offline.

[`using-a-real-game.md`](using-a-real-game.md) is a follow-up on training the agents in an existing game instead, such as Rocket League or Super Smash Bros. Melee.

## Contents

1. What I'd build: the recommended game, the evidence behind each design choice, a six-step build order, player roles and a compute estimate
2. Fighting games and duels: what has been done
3. Training agents against each other
4. 3D physics fighters: what they cost
5. Communication: learned channels, talk between opponents, teams and play calls, feints and bluffing, language models
6. Games where players train or program fighters
7. Stack and compute budget
8. Open problems you could own
9. How this review was made
10. Sources

## Rebuilding the page

```bash
cd research && python3 report/assemble.py
```

This writes `fighters-that-talk.html` next to this README and prints a per-section report ending in `total problems=0`. If there are problems, it lists them and exits with an error. The assembler:

- checks each evidence section against a small set of allowed tags and classes;
- checks that every citation points to a known source with a matching link;
- checks that every link inside the page leads to a section that exists;
- rejects a short list of banned phrases;
- numbers the sources in order of first citation.

Options:

- `--out PATH` writes somewhere else.
- `--bare` writes only the page body, for hosts that wrap pages in their own document skeleton.

## Layout

| Path | What it holds |
| --- | --- |
| `report/BRIEF.md` | The writing brief and house rules every section follows |
| `report/shell.html` | Page template, styles and scripts |
| `report/editor/` | Sections 1, the section 5 introduction, 8 and 9 |
| `report/sections_out/` | Evidence sections 2 to 7 |
| `report/sections_in/` | The research thread behind each section: works found, key results, open questions and each work's check status |
| `report/all_works.json` | Every work the research threads found, cited or not |
| `report/bib_fixes.json` | Corrected titles, authors, years and links for entries the checkers fixed |
| `report/to_text.py` | Converts the built page to plain text for proofreading (`python3 report/to_text.py IN.html OUT.md`) |

## How it was made

It was compiled between 14 and 23 November 2026 with AI research agents. Separate agents found the sources, checked each citation, spot-checked key figures against the primary papers and repositories, and read the finished page for contradictions and unclear wording. Inline flags mark preprints, self-reported numbers and claims that could not be verified. Section 9 of the page describes the method in full.
