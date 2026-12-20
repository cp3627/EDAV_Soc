# Presentation: Pressing as a matching problem

Draft for the EDAV final presentation (Mon Dec 21): 7 slides, 5 minutes. The slides themselves live in a Claude deck; a PDF export goes in this folder. This page has each slide's text, its graph and the speaker notes, so the group can read and rehearse.

Numbers come from the 2025 NWSL season (161 matches, 11,666 pressing chains). After running `python3 press_model.py report`, every number on the slides is in the CSVs in `outputs/press_model/`; the notes name the file for each slide.

## 1. When a team presses, does it leave an attacker free?

- EDAV final project · Morgan Mayer · Christian Asimou · Cole Pridgen
- WHY IT MATTERS
- A press wins the ball back or gives up a free pass. Coaches and analysts want to know which, before it happens.
- THE DATA
- SkillCorner tracking: every player and the ball, 10 times a second, plus labelled presses.
- 11,666
- presses in 161 NWSL matches (2025); 39% were successful

**Speaker notes**

> SPEAKER 1, about 40 seconds.
> Say: Pressing is when a team chases the ball high up the pitch to win it back. When one defender jumps to press, the others have to cover behind them. If they don't, the attacker passes to whoever is left free. SkillCorner labels who pressed and how the press ended, but not whether it left someone free. That's what we measure.
> Data: SkillCorner broadcast tracking of the 2025 NWSL season, x and y of all 22 players and the ball 10 times a second, plus their "dynamic events" that label pressing. A press here is one of SkillCorner's pressing chains: two or more presses in a row within 4 seconds. 39% of them are successful; slide 3 says exactly what that means.
>
> Numbers: outputs/press_model/summary.csv.
>
> Likely questions:
> - Why pressing chains and not single presses? A single press can't leave a teammate's attacker free; a team press can.
> - Why 161 and not 189 matches? 28 matches have no dynamic events in our download (SkillCorner server errors), so there are no labelled presses to analyze.

## 2. Every frame, match each defender to an attacker she can reach within 1.5 seconds

- Defenders within 30 m of the ball · attackers within 25 m
- A defender can cover an attacker if she can get to her within 1.5 s (about 7 m)
- 1-to-1 bipartite matching: cover as many attackers as possible, most dangerous first, least running
- Free = no matched defender gets there within 1.5 s
- Danger: 1 near goal, halving every 24 m · Risk = summed danger of the free attackers

**Speaker notes**

> SPEAKER 1, about 45 seconds.
> Say: Ten times a second we ask: who can guard whom? Each defender near the ball can take one attacker she can reach within 1.5 seconds: half a second to react, then one second running at 7 m/s, so about 7 metres. We solve a 1-to-1 bipartite matching that covers as many attackers as possible, dangerous ones first. Anyone left without a defender is free. Danger depends on distance to goal: 1 right in front of it, half at 30 m. Risk adds up the danger of the free attackers.
>
> How it was made: src/press_matching.py. It's built as a flow network with every capacity 1 and solved with Google's OR-Tools; that gives a maximum matching, the same size Ford-Fulkerson finds, and among those the one covering the most dangerous attackers with the least running.
>
> Likely questions:
> - Why not min-cost flow with double teams? We built it (two defenders on one attacker, plus pressers blocking passing lanes). On SkillCorner's public A-League data it predicted press success no better than matching (AUC within 0.01), so we kept the simpler model.
> - Why 1.5 s for everyone? We also tried giving attackers further from the ball more time, since a pass to them takes longer. The results were nearly identical, so we kept one number.
> - Why 7 m/s for everyone? We have no player-level speed data, and it's the value used in pitch-control work (Spearman).
> - Why not SkillCorner's xthreat for danger? It only exists for attackers listed as passing options, not for every attacker in every frame.
> - Messy data: positions off camera are extrapolated by SkillCorner, so we only use players within 25 to 30 m of the ball, where 80 to 87% are camera-detected.

## 3. The more attackers left free at the pass, the less often the press succeeds

![outcomes](../outputs/press_model/press_outcomes.png)

- Takeaway 1 · Successful press = SkillCorner's chain ends in a regain or a disruption
- Successful presses, by attackers left free when the pass is played
- 0 free: 50% · 1 free: 48% · 2 free: 39% · 3+ free: 33%

**Speaker notes**

> SPEAKER 2, about 50 seconds.
> Say: First, what counts as success. We don't decide it; SkillCorner does. Every pressing chain ends in a regain, where the pressing team wins the ball, a disruption, where the attack's possession is broken up, or nothing, where the attack keeps the ball. Regain or disruption is a successful press: 39% of them, on the left. On the right, we look at the moment the pass is played. With no attacker free, half of presses succeed. With three or more free, under a third do.
>
> How it was made: left, counts of pressing_chain_end_type; right, 100% stacked bars from outputs/press_model/outcome_by_free_attackers.csv. Free attackers at the pass = mean number free in the frames where the carrier releases a pass, rounded.
>
> Likely questions:
> - Is a forced backward pass a success? Not here: if the attack keeps the ball, the press is unsuccessful. That's SkillCorner's definition and it's strict.
> - Isn't this just pitch location? No: backup slide, cleveland_free_by_third.png. The same drop happens inside the attacking third (60% to 38%) and inside the middle third (45% to 30%).

## 4. Unsuccessful presses leave more dangerous attackers free from the start

![over time](../outputs/press_model/risk_over_time.png)

- Takeaway 2 · Risk is higher before the press even starts, and the gap grows
- Free attackers fall in every press; they fall further in successful ones

**Speaker notes**

> SPEAKER 2, about 40 seconds.
> Say: Here is the average press over time, starting one second before the first engagement. On the left, the number of free attackers: both groups start at about 2.4, and as the press unfolds they fall further in the presses that succeed. On the right, risk, which weights each free attacker by how close they are to goal. Unsuccessful presses already leave more dangerous attackers free before anyone engages, and they never close the gap.
>
> How it was made: outputs/press_model/frames.csv.gz averaged per chain, then per half-second; bands are 95% confidence intervals.
>
> Likely questions:
> - Why is risk different before the press starts? Where the attackers already stand matters: a press that starts with a dangerous attacker free is harder to win.

## 5. The free-attacker field predicts which presses succeed

![roc](../outputs/press_model/roc_curve.png)

- Takeaway 3 · Logistic regression, cross-validated by match
- Context only (players near the ball, pitch third): AUC 0.57
- Free attackers only: 0.60
- Context + free attackers: 0.61

**Speaker notes**

> SPEAKER 3, about 45 seconds.
> Say: Can our free-attacker field predict a successful press? We fit a logistic regression with five-fold cross-validation, where each fold holds out whole matches. Context alone, how many players are near the ball and which third we're in, gets an AUC of 0.57. Our free-attacker measures alone do better, 0.60, and together 0.61. A real gain, but modest: who's free is one part of whether a press works.
>
> How it was made: outputs/press_model/logistic_regression_auc.csv. Free-attacker features: mean free attackers and mean and max risk over the press, plus free attackers and risk at the passes.
>
> Validation if asked: SkillCorner's passing options never enter the model. Attackers we call free get the pass 39% of the time, covered ones 28%. Passes to free attackers have expected completion 0.94 vs 0.80, and only 3% are SkillCorner "difficult pass targets" vs 21% (outputs/press_model/pass_level_validation.csv).
>
> Likely questions:
> - Is 0.61 good? For a yes-or-no outcome decided by many things after the pass, it's a meaningful but modest signal; the point is that it beats context alone.

## 6. Every team succeeds more when fewer attackers are left free

![teams](../outputs/press_model/cleveland_teams.png)

- Gotham presses best: 45% successful; the rest range from 36% to 41% (league 39%)
- For all 14 teams, successful presses had fewer attackers free at the pass

**Speaker notes**

> SPEAKER 3, about 40 seconds.
> Say: Two Cleveland dot plots by team, sorted by success. On the left, Gotham stands out at 45%, the only team whose interval is clear of the league average. On the right, the free attackers at the pass for each team's successful presses, blue, and unsuccessful ones, orange. For every team blue is to the left: the relationship holds team by team, not only across the league.
>
> How it was made: Cleveland dot plots from outputs/press_model/teams.csv. Teams are the pressing team; whiskers are 95% intervals.
>
> Likely questions:
> - Why Cleveland dot plots? Fourteen teams with values in a narrow range; dots on one aligned scale compare more precisely than bars, which would have to start at zero.
> - Is Gotham better at pressing or pressing in easier spots? We can't separate those yet.

## 7. Limits, next steps and AI use

- Danger is distance to goal only; SkillCorner's xthreat exists only for passing options.
- Success is strict: a forced backward pass counts as unsuccessful.
- Correlation, not causation: bad situations and bad presses go together.
- We used Claude (Anthropic) to brainstorm and revise our proposal, write and debug the Python for the model and checks, make the figures, and draft these slides.
- We chose the question and the data, decided to keep 1-to-1 matching over min-cost flow, checked the numbers and can explain every graph.

**Speaker notes**

> SPEAKER 3, about 20 seconds.
> Say: Three honest limits. Danger is only distance to goal. Success is strict, so a press that forces the ball backwards still counts as unsuccessful. And these are correlations. The required AI statement is on the right.
>
> DRAFT AI STATEMENT: edit it so it matches exactly what your group did before you submit. The rubric requires it on the final slide.
>
> Likely questions:
> - What didn't work? Min-cost flow with double teams and cover shadows: it didn't predict better than matching, so we dropped it.
