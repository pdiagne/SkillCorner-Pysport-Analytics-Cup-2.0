# SkillCorner PySport Analytics Cup 2.0 - Home vs. Away Dashboard
This repository contains my submission to the SkillCorner PySport Analytics Cup 2.0

## What problem did you address?

In sports analytics, evaluating player performance is often done through season-long averages, which can mask critical context. A player’s performance can fluctuate drastically based on whether they are playing at home or away. This project addresses the Home Advantage phenomenon by quantifying the exact performance gaps for individual players.

## What did you build or discover?

I built an interactive Python/Tkinter dashboard that pulls raw tracking and event data from the SkillCorner Open Data repository (A-League 2024/2025). It turns that data into per-90 metrics, Expected Possession Value (EPV), Off-Ball Run (OBR) data and other metrics. It then uses them to show which players perform differently at home and away, and why.

Tab 1: Home vs Away Charts
    • Top/bottom 5 facet grids. For each selected metric, the dashboard shows the five largest positive and five largest negative home-minus-away gaps for the chosen team. Next to them is the same view for the whole league.
    • Shrinkage. Gaps are scaled by a weight that depends on how many home and away matches a player has, so one-match differences don't dominate the lists. This is the "shrunken gap".
    • Overlap detection. A "Players in Both" panel lists players who appear in both the team and league top/bottom 5. It shows each player's shrunken gap, raw gap, home share (HA%) and home/away match counts.

<img width="1917" height="1029" alt="Home vs Away Charts" src="https://github.com/user-attachments/assets/d57e6eb0-f38c-4e67-b890-c42b0d4eeb26" />

Tab 2: Why On Both Charts
Pick any player from the "Players in Both" list and the second tab shows four charts, each compared with other players or teams in the league. Each chart has its own legend.
    • A. Where he ranks. His shrunken gap against the whole league, his position peers and his team, with the top-5 cut-offs marked.
    • B. Is the gap reliable? His match-by-match values at home and away against the middle 50% of his position peers.
    • C. Is it just the general home effect? His gap compared with teammates, position peers and the league average (± 1 SD).
    • D. What goes with it? Related metrics, his share of team output, and his team's own home edge, all measured in SDs against the league.

<img width="1919" height="1030" alt="Why on Both Charts" src="https://github.com/user-attachments/assets/6cf6d58c-ed0b-4956-9c41-88df75da46cd" />

A Discussion section under the charts has one paragraph for each chart. The wording is generated from the numbers, so it changes when the direction of a relationship changes. For example, it says "higher at home than away" or "higher away than at home".

<img width="934" height="349" alt="Discussion" src="https://github.com/user-attachments/assets/ddf15a52-c8b0-4c20-952b-d16559f361c3" />

## Why does it matter?

For coaches, scouts, and front offices, understanding why a player performs differently is just as important as knowing that they perform differently.

*Tactical Adjustments: Coaches can use this to identify players who need different tactical instructions when playing away to compensate for a loss in pass volume or off-ball aggression.

*Recruitment & Scouting: Scouts can filter out players whose impressive season stats are heavily inflated by home games. A player with a massive negative EPV delta away from home might struggle with crowd pressure or unfamiliar pitches.

By making these hidden deltas instantly visible, this tool turns raw tracking data into actionable intelligence for player management and game preparation.

## Python code to create/view dashboard
Run setup_env.py to install all the relevant libraries.
Run app_2.py to access the dashboard. AC2_3.py and explain_tab.py are called within app_2.py 

## Run This Analysis with an AI Agent 
Want to run this without writing code? Add the Soccer Home/Away Player Performance Analysis skill to your AI agent. Then ask it to compare any player's home and away stats.
https://www.agensi.io/skills/soccer-home-away-player-performance-analysis

