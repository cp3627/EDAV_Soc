# Pressing as a Matching Problem

**Using bipartite matching to model defensive coordination versus risk**

Project proposal — Morgan Mayer, Christian Asimou, Cole Pridgen

## 1. Question

When a team presses, one defender leaves her player to close down the ball, and the rest of the team has to
cover behind her. Pressing works when that cover happens and fails when it leaves an attacker free. We
study **team pressing**: presses linked into what SkillCorner calls a pressing chain, not one defender
putting pressure on the ball alone. We want to measure this directly from tracking data:

1. At any moment, how well are the defenders near the ball **coordinated**? In other words, how many nearby
   attackers have someone who can reach them in time?
2. How much **risk** do the uncovered attackers create, given where they are on the pitch?
3. Do these measures predict whether a press is **successful**?

## 2. Data

We use SkillCorner data from the **2025 NWSL season**, accessed through the SkillCorner API (189
matches). SkillCorner withholds dynamic events for some matches, either because tracking quality is
below their standard or because the match hasn't been processed yet.

**Scope of this proposal.** The exploratory analysis below uses only a partial download: **89 of the
189 matches**, mostly from March to early August 2025, plus the championship final. Another 11 matches
had no dynamic events available, and the remaining matches have not been downloaded yet. The numbers
below are therefore preliminary. **The full project will use the complete download of every available
match in the season.**

The data includes:

- **Broadcast tracking data** at 10 frames per second. It gives x and y positions in meters for all
  22 players and the ball, with a flag for whether each player was detected on camera or extrapolated.
- **Dynamic events.** These include SkillCorner's on-ball engagements, labeled `pressing`, `pressure`,
  `counter_press`, `recovery_press` or `other`, along with player possessions and passing options.

### Exploratory findings

There are 385,005 dynamic events across the 89 downloaded matches:

| Event type                     | Count   |
|--------------------------------|--------:|
| Passing options                | 201,646 |
| Player possessions             |  75,753 |
| On-ball engagements (pressing) |  73,844 |
| Off-ball runs                  |  33,762 |

![Dynamic events by type](figures/event_types.png)

Pressure clearly matters for the attacking team. Pass completion falls steadily as pressure on the passer
increases:

| Pressure on passer | Passes | Completion |
|--------------------|-------:|-----------:|
| None               | 17,246 |      92.0% |
| Low                | 11,876 |      86.6% |
| Medium             | 15,638 |      78.4% |
| High               | 10,992 |      72.5% |
| Very high          |  1,667 |      65.4% |

![Pass completion by pressure on the passer](figures/completion_by_pressure.png)

However, a press seldom wins the ball straight away. Here is how the pressed player's possession ends,
by engagement type:

| Engagement subtype | Count | Ends in pass | Ends in loss | Share in middle or attacking third |
|--------------------|------:|-------------:|-------------:|-----------------------------------:|
| `pressing`         | 14,697 |       92.0% |         6.5% |                                98% |
| `pressure`         | 18,545 |       77.0% |        14.4% |                                47% |
| `counter_press`    |  7,531 |       91.9% |         7.0% |                                98% |
| `recovery_press`   | 16,448 |       69.9% |        20.7% |                                64% |
| `other`            | 16,623 |       70.6% |        17.5% |                                55% |
| All possessions    | 75,753 |       84.6% |         8.9% |                                  — |

`pressing` engagements end in a pass 92% of the time. This means a press's success depends mostly on
where that pass goes: back into a covered player, or out to a free one. Possession outcomes alone can't
answer that, which is why we want to model coverage from the tracking data. The location column follows
from SkillCorner's definitions rather than from team behavior: an engagement only counts as `pressing`
inside a **pressing chain**, and chains only occur in the build-up, direct and create phases of play.
There are 6,542 pressing chains across the 89 matches, or about 74 per match. We can use these chains
to define team-level pressing episodes.

The tracking data is good enough near the ball. In one match we checked (Washington vs Gotham, the 2025
NWSL Championship, 60,767 frames), all 22 players are present in every frame. Overall, only 60% of
player positions are camera-detected rather than extrapolated, but the detected share is **87% within
10 m of the ball** and 80% between 10 and 20 m. On average 10.1 players are within 20 m of the ball. We
therefore restrict the model to near-ball players, where the data is most reliable.

## 3. Method

### Defining pressing

- **Pressing episode (team level).** This is one SkillCorner pressing chain: engagements with
  `pressing_chain` set to true, grouped by `pressing_chain_index`. By SkillCorner's definition, a chain
  needs at least two player possessions within 4 seconds of each other, each engaged by a `pressing`,
  `counter_press` or `recovery_press`. Chains only occur in the build-up, direct and create phases, and
  a fast break (a carry of at least 15 m that ends with fewer than 8 defenders ahead) ends one. We do not
  use `pressure` engagements to define episodes, because SkillCorner defines `pressure` as a single
  defender acting outside a chain. Each episode's start and end come from its engagements' frames, and
  its outcome from `pressing_chain_end_type`: `regain`, `disruption`, or none if the attacking team kept
  the ball. We analyze each chain from 1 s before its first engagement to 2 s after its last.
- **Successful press.** We take success directly from SkillCorner, so our model never decides it:

  | `pressing_chain_end_type` | SkillCorner's meaning | Our label |
  |---------------------------|-----------------------|-----------|
  | `regain`                  | The pressing team wins the ball | Successful |
  | `disruption`              | The attack's possession is broken up without a clean regain | Successful |
  | empty                     | The attacking team kept the ball without interruption | Unsuccessful |

  A forced backward pass on its own does not count as success: if the attack keeps the ball, the press
  is unsuccessful.

### Matching model

For each frame in a pressing episode, we build a bipartite graph \(X \to Y\):

- \(X\): outfield defenders within 30 m of the ball.
- \(Y\): attackers within 25 m of the ball, plus the ball carrier.
- Edge cost \(c_{ij}\): the **time-to-intercept** for defender \(i\) to reach attacker \(j\). Both players
  keep their current velocity (from smoothed frame-to-frame differences) for a 0.5 s reaction time; then
  the defender runs straight at 7 m/s, the same for every defender. We do not use player-specific
  physical data.
- An edge exists only if the defender can reach the attacker **within 1.5 s**: a 0.5 s reaction plus one
  second of running, so roughly 7 m, depending on which way both players are moving. The threshold is the
  same for every attacker.
- Each defender and each attacker has capacity 1.

We solve the matching once per frame to get **who guards whom**. Each defender has one unit of flow
that goes to one attacker or to a "stay in shape" node. Covering an attacker earns a reward larger than any
time-to-intercept, scaled up for dangerous attackers. The solver (OR-Tools min-cost flow, with every
capacity 1) therefore finds a maximum bipartite matching, the same size Ford-Fulkerson finds. Among
those, it covers the most dangerous attackers and then minimizes total time-to-intercept. A near-ball
attacker is **free** if no matched defender reaches them within 1.5 s.

We also tried a rule that gives attackers further from the ball more time (before a pass could reach
them and be controlled). It gave nearly the same results (AUC within 0.01, same pattern by free
attackers), so we kept the single 1.5 s threshold, which is simpler to explain.

- **Coordination** is the share of near-ball attackers who are covered.
- **Danger** of an attacker depends only on their distance to the centre of the goal they attack: 1
  within 6 m, halving every 24 m (0.71 at the edge of the box, 0.5 at 30 m, 0.25 at about halfway).
- **Risk** is the sum of the danger of the free attackers.

We also tried min-cost flow that lets two defenders press the same attacker (double teams) and lets a
presser block the passing lane behind her (cover shadows). On SkillCorner's public A-League data it
predicted press success no better than 1-to-1 matching (AUC within 0.01), so we kept the simpler matching.

### Linking to outcomes

For each pressing chain we summarize the free attackers and risk from the first engagement on (mean
per frame, and at the moments a pass is played). A logistic regression then predicts whether the press
is successful from three feature sets: **context** only (players near the ball, pitch third), **free
attackers** only, and both. We cross-validate with 5 folds grouped by match, so no match is in both
training and test data, and compare the sets by ROC AUC.

## 4. Results

We ran the matching on every frame of every pressing chain in the 2025 NWSL season: **161 matches**
(28 of the 189 have no dynamic events in our download), **11,666 pressing chains** and 1.24 million
frames. On average 2.0 near-ball attackers are free in each frame. The code is `press_model.py`
(see `PRESS_MODEL.md`), and every figure is in `outputs/press_model/`.

**39% of presses are successful**: 32% end in a regain and 7% in a disruption. The fewer attackers the
matching leaves free when the pass is played, the more often the press is successful: 50% with none
free, 48% with one, 39% with two and 33% with three or more.

![How presses end, and success by free attackers](outputs/press_model/press_outcomes.png)

The pattern holds within each pitch third, so it isn't just where the press happens. In the attacking
third, success falls from 60% with no free attacker to 38% with three or more; in the middle third,
from 45% to 30%.

![Success by free attackers within each third](outputs/press_model/cleveland_free_by_third.png)

**The free-attacker field predicts press success.** In the cross-validated logistic regression, context
alone reaches an AUC of 0.57. The free-attacker features alone reach 0.60, and both together 0.61. This
is a real gain over context, but a modest one: a press's outcome depends on much more than who is free.

![ROC curve of the logistic regression](outputs/press_model/roc_curve.png)

**Unsuccessful presses leave more dangerous attackers free from the start.** Risk is already higher
before the first engagement of presses that end up unsuccessful. Free attackers fall as the press
unfolds in both groups, but they fall further in successful presses, and the gap widens over the
first 3 s.

![Free attackers and risk over time](outputs/press_model/risk_over_time.png)

**Teams.** Gotham's presses are the most successful (45%), and its 95% interval is the only one entirely
above the league's 39%; the other 13 teams range from 36% to 41%. For every team, successful presses had
fewer attackers free when the pass was played than unsuccessful ones.

![Team success and free attackers at the pass](outputs/press_model/cleveland_teams.png)

**Validation against SkillCorner's passing options.** These labels never enter the model.
- Attackers the matching calls free get the pass 39% of the time, against 28% for covered attackers.
- Passes to free attackers have a mean expected completion of 0.94, against 0.80 for covered ones.
- Only 3% of free attackers are SkillCorner "difficult pass targets", against 21% of covered ones.

## 5. Limits

- Danger uses only distance to goal; SkillCorner's `xthreat` covers only attackers who are passing
  options, so we did not use it.
- A press counts as successful only if the attack loses the ball, so a press that forces a backward
  pass counts as unsuccessful.
- The comparisons are correlations: teams that press badly may also press in worse situations.

**Data risks:**

- Extrapolated positions add noise away from the ball.
- Time-to-intercept depends on modeling choices.
- Tracking files are large, about 80 MB per match (roughly 15 GB for the full season), so we will
  download every match's events once and process tracking one match at a time.
- SkillCorner withholds dynamic events for some matches because of tracking quality, so a few matches
  cannot be analyzed.
