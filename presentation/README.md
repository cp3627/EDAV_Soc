# Presentation: Pressing as a flow problem

Draft for the EDAV final presentation (Mon Dec 21): 6 slides, 5 minutes. The slides themselves live in a Claude deck; a PDF export goes in this folder. This page has each slide's text, its graph and the speaker notes, so the group can read and rehearse.

Numbers come from SkillCorner's public A-League 2024/25 data (20 matches) until the NWSL run. After running `python3 press_model.py report`, every number on the slides is in `outputs/press_model/slide_numbers.csv`.

## 1. When a team presses, does it leave an attacker free?

- EDAV final project · Morgan Mayer · Christian Asimou · Cole Pridgen
- WHY IT MATTERS
- A press wins the ball back or gives up a free pass. Coaches and analysts want to know which, before it happens.
- THE DATA
- SkillCorner tracking: every player and the ball, 10 times a second, plus labelled presses.
- 1,567
- presses in 20 A-League matches; 39% won the ball or broke up the attack

**Speaker notes**

> SPEAKER 1, about 45 seconds.
> Say: Pressing is when a team chases the ball high up the pitch to win it back. When one defender jumps to press, the others have to cover behind them. If they don't, the attacker passes to whoever is left free. SkillCorner labels who pressed and whether that one defender got beaten, but not whether the press left someone else free. That's what we measure.
> Data: SkillCorner broadcast tracking, x and y of all 22 players and the ball 10 times a second, plus their "dynamic events" that label pressing. A press here is one of SkillCorner's pressing chains: two or more presses in a row within 4 seconds. 39% of them end with the defending team winning the ball or breaking up the attack.
>
> Numbers to swap after the NWSL run: outputs/press_model/slide_numbers.csv, rows marked "context". Today they come from SkillCorner's free A-League 2024/25 release, 20 matches, because the NWSL zip wasn't available where this was built.
>
> Likely questions:
> - Why pressing chains and not single presses? A single press can't leave a teammate's attacker free; a team press can.
> - How was "won the ball" defined? SkillCorner's pressing_chain_end_type: regain or disruption.

## 2. Every frame, solve who can guard whom

![network](../outputs/press_model/flow_network.png)

**Speaker notes**

> SPEAKER 1, about 45 seconds.
> Say: Ten times a second we build this network. On the left, every defender near the ball has one unit to give. They can give it to an attacker they can reach before a pass would get there, and it costs their time to get there, or they can stay in shape. Each attacker pays a reward for their first defender, bigger near goal. A solver finds the cheapest plan that covers the most attackers. Anyone left without a defender is free.
> Our proposal used 1-to-1 matching, which is this network with every capacity set to 1. Dr. D suggested min-cost flow, which adds the two blue arrows: both pressers are forced onto the ball carrier, a double team. A presser also blocks the passing lane behind them, the orange cover shadow.
>
> How it was made: drawn as a diagram, not from data. The model is in src/press_flow.py and uses Google's OR-Tools min-cost flow solver.
> Settings: reaction 0.5 s, then a straight run at 7 m/s, the same for every defender. Free means no assigned defender arrives before a pass at 15 m/s plus 0.7 s to control it. Pressing means within 4 m of the carrier, or closing at 2 m/s or more from within 8 m. That rule matches SkillCorner's own pressing labels with recall 0.80 and precision 0.52.
>
> Likely questions:
> - Why min-cost flow and not matching? Matching can't give one attacker two defenders, so a second presser gets counted as covering someone else.
> - Why 7 m/s for everyone? We have no player-level speed data, and it's the value used in pitch-control work (Spearman).
> - Messy data: positions off camera are extrapolated by SkillCorner, so we only use players within 25 to 30 m of the ball, where 80 to 87% are camera-detected.

## 3. Presses often send two defenders at one player, and 1-to-1 matching can’t see it

![example](../outputs/press_model/example_frame.png)

- Takeaway 1 · Double teams are common
- In 45% of presses, SkillCorner shows two defenders engaging the same attacker at once.

**Speaker notes**

> SPEAKER 2, about 1 minute.
> Say: One real frame, drawn three ways. Blue dots are defenders, the thick-edged ones are pressing; red attackers are covered, orange are free; the yellow ring is the ball carrier. On the left, matching sends the second presser to mark the attacker beside him, so it reports 2 free. In the middle, the flow keeps both pressers on the ball, the double team, so that attacker is free too: 3. On the right, we also let the pressers block the passing lanes behind them, the dotted lines, which covers one attacker again. The point: matching can't represent the double team at all, and the double team happens in almost half of all presses.
>
> How it was made: matplotlib, in src/press_plot.py (draw_frame). One frame (Auckland FC vs Newcastle, frame 4685) solved under three models; we picked a frame where both our rule and SkillCorner's labels show two pressers. The 45% is the share of pressing chains where SkillCorner's flag simultaneous_defensive_engagement_same_target is true.
>
> Likely questions:
> - Why this frame? It's chosen to show the difference; the models agree on about 95% of attackers, which the next slide uses.
> - Why a pitch picture and not a chart? The idea is spatial, and the same picture explains all three models at once.

## 4. Attackers behind a presser get the ball half as often as free ones

![disagree](../outputs/press_model/where_models_disagree.png)

- Takeaway 2 · Where the models disagree
- Share of passing options that the ball carrier actually passes to
- Covered in both models 6,382 passing options
- 27%
- In a cover shadow (matching says free) 329 passing options
- 23%
- Freed by a double team (flow only) 342 passing options
- 23%
- Free in both models 5,490 passing options
- 44%

**Speaker notes**

> SPEAKER 2, about 1 minute.
> Say: To check who is really free, we use SkillCorner's passing options: every teammate the carrier could pass to, and which one got the ball. The models agree on 95% of them. Look at the orange bar: attackers that matching calls free, but who stand behind a presser. They get the pass 23% of the time, close to covered attackers at 27%, and about half as often as attackers both models call free, 44%. So the cover shadow is real, and the flow model is right where it disagrees with matching. The blue bar is the surprise: attackers freed by a double team don't get the ball more often. Two pressers seem to squeeze the passer enough that the extra free player is hard to find.
>
> How it was made: horizontal bars, share = passes to that group / passing options in that group, from outputs/press_model/disagreement_flow_shadow.csv. Each option is checked at the frame it opens. We used bars on one scale because the comparison is between four group rates.
>
> Numbers to swap: slide_numbers.csv, rows marked "takeaway 2".
>
> Likely questions:
> - Is 329 options enough? It's the small group, but 23% vs 44% is a large gap; SkillCorner's own pass model agrees (0.85 vs 0.96 expected completion).
> - What surprised you? The double-team group. We expected those attackers to get the ball more.

## 5. Presses that leave dangerous attackers free work half as often

![outcome](../outputs/press_model/risk_quartiles.png)

- Takeaway 3 · What makes a press work
- Share of presses that won the ball or broke up the attack, by quarter of risk
- Least dangerous free attackers 392 presses
- 49%
- 2nd quarter 392 presses
- 45%
- 3rd quarter 392 presses
- 38%
- Most dangerous free attackers 392 presses
- 26%
- Same pattern inside the middle third (45% → 26%) and the attacking third (52% → 42%), so it isn’t just where on the pitch the press happens.

**Speaker notes**

> SPEAKER 3, about 1 minute.
> Say: For each of the 1,567 presses we add up how dangerous the free attackers are, closer to goal is more dangerous, and average it over the press. Then we split the presses into four equal groups. When the free attackers are least dangerous, the press works 49% of the time. When they're most dangerous, 26%. And it's not just pitch location: the same drop shows up inside the middle third and inside the attacking third.
>
> How it was made: horizontal bars from outputs/press_model/risk_quartiles.csv (group "all"), using the flow model with cover shadows. Risk per frame = sum over free attackers of a danger weight: 1 within 6 m of goal, halving every 24 m. Quarters are by rank, 392 presses each.
>
> Backup number if asked how well it predicts: a logistic regression cross-validated by match goes from AUC 0.54 with context only (players near the ball, pitch third) to about 0.62 with our coverage measures. All four models score within 0.01 of each other, so the flow model doesn't predict better; its value is that it represents double teams and shadows correctly (takeaway 2).
>
> Numbers to swap: slide_numbers.csv, rows marked "takeaway 3".
>
> Likely questions:
> - Correlation or causation? Correlation; teams that press badly may also press in worse situations.
> - Why quarters and not a scatter plot? Success is yes or no, so a scatter would be two lines of dots; the four rates read in one glance.

## 6. Matching is a special case; the flow network is our model from here

- Limits, next steps and AI use
- The nearest defender’s time to arrive predicts a single pass a little better (AUC 0.81 vs 0.77–0.79).
- It flags two pressers in 18% of frames; SkillCorner shows 7%. Tuning it is next.
- Same code on our NWSL data, then compare teams.
- We used Claude (Anthropic) to brainstorm and revise our proposal, write and debug the Python for the flow models and checks, make the figures, and draft these slides.
- We chose the question and the data, decided on min-cost flow with Dr. D, checked the numbers and can explain every graph.

**Speaker notes**

> SPEAKER 3, about 30 seconds.
> Say: Three honest limits. For a single pass, just asking how fast the nearest defender can get there predicts a little better than any of our assignment models; the assignment matters for the team, not one pass. Our rule for who is pressing flags more double teams than SkillCorner does. And these numbers are from the A-League; the same code runs on our NWSL data next. The required AI statement is on the right.
>
> DRAFT AI STATEMENT: edit it so it matches exactly what your group did before you submit. The rubric requires it on the final slide.
>
> Likely questions:
> - What didn't work? Predicting press success better with the flow model than with matching: they tie.
> - Why A-League if the project is NWSL? Same file format and code; the NWSL run is one command and its numbers replace these.
