# Presentation: Pressing as a matching problem

Draft for the EDAV final presentation (Mon Dec 21): 6 slides, 5 minutes. The slides themselves live in a Claude deck; a PDF export goes in this folder. This page has each slide's text and its graph.

Numbers come from the 2025 NWSL season (161 matches, 11,666 pressing chains). After running `python3 press_model.py report`, every number on the slides is in the CSVs in `outputs/press_model/`.

## 1. When a team presses, does it leave an attacker free?

- EDAV final project · Morgan Mayer · Christian Asimou · Cole Pridgen
- WHY IT MATTERS
- A press wins the ball back or gives up a free pass. Coaches and analysts want to know which, before it happens.
- THE DATA
- SkillCorner tracking: every player and the ball, 10 times a second, plus labelled presses.
- 11,666
- presses in 161 NWSL matches (2025); 39% were successful

## 2. Every frame, match each defender to an attacker she can reach within 1.5 seconds

- Defenders within 30 m of the ball · attackers within 25 m
- A defender can cover an attacker if she can get to her within 1.5 s (about 7 m)
- 1-to-1 bipartite matching: cover as many attackers as possible, most dangerous first, least running
- Free = no defender matched to her
- Danger: 1 near goal, halving every 24 m · Risk = summed danger of the free attackers

## 3. More free attackers, fewer successful presses

![bars](../outputs/press_model/success_by_free_attackers.png)

- Takeaway 1 · Successful presses, by attackers left free when the pass is played
- 0 free: 50% · 1 free: 48% · 2 free: 39% · 3+ free: 33%

## 4. Every team succeeds more when fewer attackers are left free

![teams](../outputs/press_model/cleveland_teams.png)

- Takeaway 2 · Gotham presses best: 45% successful; the rest range from 36% to 41% (league 39%)
- For all 14 teams, successful presses had fewer attackers free at the pass

## 5. The free-attacker field predicts which presses succeed

![roc](../outputs/press_model/roc_curve.png)

- Takeaway 3 · Logistic regression, cross-validated by match
- Context only (players near the ball, pitch third): AUC 0.57
- Free attackers only: 0.60
- Context + free attackers: 0.61

## 6. Limits, next steps and AI use

- Danger is distance to goal only; SkillCorner's xthreat exists only for passing options.
- Success is strict: a forced backward pass counts as unsuccessful.
- Correlation, not causation: bad situations and bad presses go together.
- We used Claude (Anthropic) to brainstorm and revise our proposal, write and debug the Python for the model and checks, make the figures, and draft these slides.
- We chose the question and the data, decided to keep 1-to-1 matching over min-cost flow, checked the numbers and can explain every graph.
