# Pressing as a Matching Problem

**Using bipartite matching to model optimal defensive coordination versus risk**

Revised project proposal — Morgan Mayer, Christan Asimou, Cole Pridgen

## 1. Question

When a team presses, one defender leaves their player to close down the ball, and the rest of the team has
to cover behind them. Pressing works when that cover happens and fails when it leaves an attacker free. We
want to measure this directly from tracking data:

1. At any moment, how well are the defenders near the ball **coordinated**? In other words, how many nearby
   attackers could be reached by a defender before a pass gets to them?
2. How much **risk** do the uncovered attackers create, given where they are on the pitch?
3. When a defender **jumps** to press, could their teammates have covered the gap, or did the jump open
   one?
4. Do these measures predict whether a press wins the ball, forces the attack backward, or is played
   through?

## 2. Related work

Our project builds on time-to-intercept models and adds an explicit assignment of defenders to attackers.

- **Pitch control.** [Spearman et al. (2017)](https://www.researchgate.net/profile/William-Spearman/publication/315166647_Physics-Based_Modeling_of_Pass_Probabilities_in_Soccer/links/58cbfca2aca272335513b33c/Physics-Based-Modeling-of-Pass-Probabilities-in-Soccer.pdf)
  model how long each player needs to reach a point, including reaction time, and combine this with ball
  travel to estimate pass probabilities and which team controls each part of the pitch.
- **Pressing Intensity.** [Bekkers (2024)](https://arxiv.org/abs/2501.04712) adapts Spearman's
  time-to-intercept so it targets a moving opponent or the ball. A logistic function turns it into a
  frame-level probability that each defender reaches each attacker. An implementation is in the
  open-source `unravelsports` package.
- **How we differ.** Pressing Intensity measures how much pressure every defender puts on every attacker.
  It does not ask whether the defense as a whole covers every option. We solve a matching problem on the
  same time-to-intercept matrix, so each defender covers one attacker at a time. This lets us find free
  attackers, test whether a jump leaves a gap, and link coverage to outcomes. We will reuse their
  time-to-intercept formulation where we can, rather than build our own from scratch.

## 3. Data

We use [SkillCorner Open Data](https://github.com/SkillCorner/opendata): 20 matches from the 2024/25
A-League with:

- **Broadcast tracking data** at 10 frames per second. It gives x and y positions in meters for all
  22 players and the ball, with a flag for whether each player was detected on camera or extrapolated.
- **Dynamic events.** These include SkillCorner's on-ball engagements, labeled `pressing`, `pressure`,
  `counter_press`, `recovery_press` or `other`, along with player possessions and passing options.
- **Season player aggregates**, including each player's top speed (`psv99`).

### Exploratory findings

There are 94,361 dynamic events across the 20 matches:

| Event type                     | Count  |
|--------------------------------|-------:|
| Passing options                | 48,308 |
| Player possessions             | 18,710 |
| On-ball engagements (pressing) | 17,445 |
| Off-ball runs                  |  9,898 |

Pressure clearly matters for the attacking team. Pass completion falls steadily as pressure on the passer
increases:

| Pressure on passer | Passes | Completion |
|--------------------|-------:|-----------:|
| None               |  4,623 |      93.4% |
| Low                |  3,268 |      89.6% |
| Medium             |  3,754 |      82.3% |
| High               |  2,368 |      72.4% |
| Very high          |    288 |      67.0% |

However, a press seldom wins the ball straight away. Here is how the pressed player's possession ends,
by engagement type:

| Engagement subtype | Count  | Ends in pass | Ends in loss | Share in middle or attacking third |
|--------------------|-------:|-------------:|-------------:|-----------------------------------:|
| `pressing`         |  3,847 |        93.4% |         5.1% |                                98% |
| `pressure`         |  4,636 |        78.3% |        13.6% |                                42% |
| `counter_press`    |  1,627 |        91.0% |         7.6% |                                98% |
| `recovery_press`   |  4,084 |        69.4% |        21.3% |                                60% |
| All possessions    | 18,710 |        85.9% |         7.9% |                                  — |

High `pressing` engagements end in a pass 93% of the time. This means a press's success depends mostly on
where that pass goes: back into a covered player, or out to a free one. Possession outcomes alone can't
answer that, which is why we want to model coverage from the tracking data.

The table also shows that `pressing` and `pressure` are different situations. `pressing` happens almost
entirely high up the pitch, while most `pressure` happens in the defensive third and ends in a loss nearly
three times as often. We therefore analyze them separately (Section 4).

SkillCorner also links engagements into **pressing chains**, with 1,567 chains across the 20 matches, or
about 78 per match. We can use these chains to define team-level pressing episodes.

The tracking data is good enough near the ball. In one match we checked (Auckland FC vs Newcastle,
59,061 frames), all 22 players are present in every frame. Overall, only 59% of player positions are
camera-detected rather than extrapolated, but the detected share is **86% within 10 m of the ball** and
78% between 10 and 20 m. On average 9.3 players are within 20 m of the ball. We therefore restrict the
model to near-ball players, where the data is most reliable.

## 4. Method

### 4.1 Defining pressing

- **Pressing episode (team level).** This is a stretch of the opponent's possession in which SkillCorner's
  on-ball engagement data records a pressing-type event. Pressing chains link consecutive engagements. The
  possession data gives each episode a start, an end and an outcome. We analyze **high presses**
  (`pressing`, `counter_press`) separately from **`pressure`**, because Section 3 shows they happen in
  different parts of the pitch and end differently. We report results for both groups, and pool them only
  as a robustness check.
- **Marking assignment.** A defender's *own* attacker is the one they have been matched to for most of the
  previous second (10 frames). This makes it a persistent assignment rather than the optimal match in a
  single frame.
- **A press (player level).** A defender presses when they leave their own attacker and become matched to
  the ball carrier (the *jump*), and they are closing on the carrier.
  - *Marking* means staying close to the assigned attacker. The distance between them is short but not
    getting shorter.
  - *Pressing* means leaving the assigned attacker to close down the ball. The distance to the carrier
    shrinks quickly.
- **Smoothing.** Optimal matches can flip between frames because of small positional noise. A jump only
  counts if the new match lasts at least 0.5 s (5 frames) and the defender's speed toward the carrier is
  above a threshold (for example 2 m/s). We will tune both values during validation.

### 4.2 Time-to-intercept

For each defender $i$ and attacker $j$, we compute the time-to-intercept $T(i, j)$. We follow the
formulation in Pressing Intensity (Section 2): the defender keeps their current velocity for a short
reaction time, then runs toward the attacker at their top speed (`psv99`). Velocities come from smoothed
frame-to-frame differences. We use the same calculation for each attacker's ball arrival time in
Section 4.4.

### 4.3 Matching model

For each frame in a pressing episode, we build a bipartite graph between defenders and attackers:

- **Attackers:** those within radius $R_A$ of the ball (for example 20 m), including the ball carrier.
- **Defenders:** those within a larger radius $R_D$ (for example 25 m). A defender just outside $R_A$ can
  still cover a near-ball attacker, so using one radius for both would mark some attackers as free only
  because their defender was excluded.
- **Edge cost:** the time-to-intercept $T(i, j)$.
- **Capacities.** Each attacker can be covered once. Each defender can cover up to two attackers, but the
  second carries an extra cost $\lambda$. This allows a defender standing between two attackers to cover
  both, as in zonal cover, while still preferring one-to-one marking.
- **No forced matches.** Each attacker also has an "uncovered" option with a fixed cost. An attacker is
  then left unmatched instead of being given to a defender who could never reach them.

With these capacities, the problem is a min-cost flow problem. In practice it is an assignment problem: we
copy each defender once for each unit of capacity, add the uncovered options and solve it with the
Hungarian algorithm (`scipy.optimize.linear_sum_assignment`). Each graph has only about 5 to 7 players per
side, so solving every frame is cheap.

### 4.4 Free attackers, coordination and risk

Whether an attacker is free depends on how long the ball takes to reach them, not just how far away their
defender is. For each attacker $j$, we estimate the ball's arrival time $T_{\mathrm{ball}}(j)$ from the
carrier's position, using a typical pass speed and a short release time. Attacker $j$ is **covered** if
their matched defender $i_j$ can arrive no later than the ball, within a margin $\delta$:

```math
T(i_j, j) \le T_{\mathrm{ball}}(j) + \delta
```

The attacker is **free** if they are unmatched or this condition fails. As a robustness check, we will
replace the hard threshold with a logistic probability of reaching the attacker first, as in pitch control.

- **Coordination** is the share of near-ball attackers, excluding the carrier, who are covered. Some frames
  have more nearby attackers than defenders. To avoid simply counting players, we also report **relative
  coordination**: covered attackers divided by the most that could be covered given the number of
  defenders and their capacities.
- **Risk** is the sum over free attackers of a danger weight for their position, for example based on
  distance and angle to goal, or on SkillCorner's expected possession value.
- **Extrapolated positions.** Each frame records the share of near-ball players who are extrapolated rather
  than detected. We will repeat the main analysis on frames where every matched player is detected, to
  check that extrapolation is not driving the results.

### 4.5 Jump check

When a defender leaves their player to press the ball, we solve the problem again with them forced onto
the ball carrier.

- If **no new free attacker** appears, their teammates could cover behind them, so the jump was smart.
- If **a new free attacker** appears, the jump left a gap. We record that attacker's danger weight as the
  cost of the jump.

We also compare the optimal re-cover with what the defense actually did over the next second. This shows
whether teammates *could* have covered and whether they *did*.

### 4.6 From frames to episodes

Frames within an episode are strongly correlated, so we model outcomes at the episode level. For each
episode, we compute:

- coordination and risk at the moment of the first jump
- minimum coordination and maximum risk over the episode
- time-averaged coordination and risk
- the number of jumps and the share that were smart

We will choose the main feature before looking at outcomes and report the others as secondary analyses.

### 4.7 Linking to outcomes

The outcome labels do not use our definition of a free player, so the analysis is not circular. Outcomes
that favor the defense:

- a turnover within the episode or a few seconds after it
- SkillCorner's `force_backward` flag

Outcomes that favor the attack:

- SkillCorner's `beaten_by_possession` flag
- ball progression past the press, measured as meters gained toward goal
- change in expected possession value over the episode

We will fit logistic or linear regressions of these outcomes on the episode features, with controls for
pitch zone, engagement subtype and team. Standard errors will be clustered by match. We report "the ball
reached a player our model labels free" only as a description, not as an outcome.

## 5. Plan and risks

1. **Pipeline.** Smooth the tracking data and compute velocities. Cut frames into pressing episodes using
   the engagement event frames, split into high presses and `pressure`.
2. **Model.** Implement time-to-intercept, ball arrival times and the per-frame matching. Calibrate
   $R_A$, $R_D$, $\lambda$ and $\delta$.
3. **Validate.** Check that inferred jumps line up with SkillCorner's `pressing` engagement labels,
   measured as precision and recall within ±1 second of the labeled start. Use this step to tune the jump
   smoothing thresholds.
4. **Analyze and visualize.** Show coordination and risk over time within episodes, compare teams and
   players, and fit the outcome models.

**Risks:**

- Extrapolated positions add noise away from the ball. We mitigate this with the near-ball restriction and
  the detected-only check in Section 4.4.
- Time-to-intercept and ball arrival times depend on modeling choices, such as reaction time and pass
  speed. We will report how sensitive the results are to these parameters.
- The capacity and "uncovered" costs ($\lambda$ and the fixed cost) shape who counts as free. We will
  report results across a range of values.
- Tracking files are large, about 90 MB per match, so we will process matches one at a time.
- With only 20 matches, team-level comparisons will be noisy. Auckland FC appears in 7 matches and
  Newcastle in 1. Clustered standard errors will keep us from overstating these differences.
