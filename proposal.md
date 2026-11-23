# Pressing as a Matching Problem

**Using bipartite min-cost max flow to model optimal defensive coordination versus risk**

Project proposal — Morgan Mayer, Christian Asimou, Cole Pridgen

## 1. Question

When a team presses, one defender leaves her player to close down the ball, and the rest of the team has to
cover behind her. Pressing works when that cover happens and fails when it leaves an attacker free. We
want to measure this directly from tracking data:

1. At any moment, how well are the defenders near the ball **coordinated**? In other words, how many nearby
   attackers have someone who can reach them in time?
2. How much **risk** do the uncovered attackers create, given where they are on the pitch?
3. When a defender **jumps** to press, could her teammates have covered the gap, or did the jump open
   one?
4. Do these measures predict whether a press wins the ball or the ball reaches a free player?

## 2. Data

We use [SkillCorner Open Data](https://github.com/SkillCorner/opendata): 20 matches from the 2024/25
A-League with:

- **Broadcast tracking data** at 10 frames per second. It gives x and y positions in meters for all
  22 players and the ball, with a flag for whether each player was detected on camera or extrapolated.
- **Dynamic events.** These include SkillCorner's on-ball engagements, labeled `pressing`, `pressure`,
  `counter_press`, `recovery_press` or `other`, along with player possessions and passing options.

### Exploratory findings

There are 94,361 dynamic events across the 20 matches:

| Event type                     | Count  |
|--------------------------------|-------:|
| Passing options                | 48,308 |
| Player possessions             | 18,710 |
| On-ball engagements (pressing) | 17,445 |
| Off-ball runs                  |  9,898 |

![Dynamic events by type](figures/event_types.png)

Pressure clearly matters for the attacking team. Pass completion falls steadily as pressure on the passer
increases:

| Pressure on passer | Passes | Completion |
|--------------------|-------:|-----------:|
| None               |  4,623 |      93.4% |
| Low                |  3,268 |      89.6% |
| Medium             |  3,754 |      82.3% |
| High               |  2,368 |      72.4% |
| Very high          |    288 |      67.0% |

![Pass completion by pressure on the passer](figures/completion_by_pressure.png)

However, a press seldom wins the ball straight away. Here is how the pressed player's possession ends,
by engagement type:

| Engagement subtype | Count | Ends in pass | Ends in loss | Share in middle or attacking third |
|--------------------|------:|-------------:|-------------:|-----------------------------------:|
| `pressing`         | 3,847 |        93.4% |         5.1% |                                98% |
| `pressure`         | 4,636 |        78.3% |        13.6% |                                42% |
| `counter_press`    | 1,627 |        91.0% |         7.6% |                                98% |
| `recovery_press`   | 4,084 |        69.4% |        21.3% |                                60% |
| All possessions    |18,710 |        85.9% |         7.9% |                                  — |

High `pressing` engagements end in a pass 93% of the time. This means a press's success depends mostly on
where that pass goes: back into a covered player, or out to a free one. Possession outcomes alone can't
answer that, which is why we want to model coverage from the tracking data. SkillCorner also links
engagements into **pressing chains**, with 1,567 chains across the 20 matches, or about 78 per match. We
can use these chains to define team-level pressing episodes.

The tracking data is good enough near the ball. In one match we checked (Auckland FC vs Newcastle,
59,061 frames), all 22 players are present in every frame. Overall, only 59% of player positions are
camera-detected rather than extrapolated, but the detected share is **86% within 10 m of the ball** and
78% between 10 and 20 m. On average 9.3 players are within 20 m of the ball. We therefore restrict the
model to near-ball players, where the data is most reliable.

## 3. Method

### Defining pressing

- **Pressing episode (team level).** This is a stretch of the opponent's possession in which SkillCorner's
  on-ball engagement data records a `pressing` or `pressure` event. Pressing chains link consecutive
  engagements. The possession data gives each episode a start, an end and an outcome.
- **A press (player level).** A defender presses when her assignment in the min-cost flow solution
  switches from her own attacker to the ball carrier (the *jump*) and she is moving toward the carrier.
  - *Marking* means staying close to the assigned attacker. The line between them is short but not
    getting shorter.
  - *Pressing* means leaving the assigned attacker to close down the ball. The line swings to the
    carrier and shortens quickly.

### Matching model

For each frame in a pressing episode, we build a bipartite graph \(X \to Y\):

- \(X\): defenders within a radius \(R\) of the ball (for example 20 m).
- \(Y\): attackers within \(R\) of the ball, including the ball carrier.
- Edge cost \(c_{ij}\): the **time-to-intercept** for defender \(i\) to reach attacker \(j\). We will
  base this on their distance, the defender's current velocity (from smoothed frame-to-frame
  differences) and an assumed maximum speed that is the same for every defender (for example
  7 m/s), plus a short reaction time. We do not use player-specific physical data.
- Each defender and each attacker has capacity 1.

We solve min-cost max flow once per frame to get **who guards whom**. A near-ball attacker is **free** if
they have no assigned defender, or if their defender's time-to-intercept exceeds a threshold \(\tau\).

- **Coordination** is the share of near-ball attackers who are covered.
- **Risk** is the sum over free attackers of a danger weight for their position, for example based on
  distance and angle to goal, or on SkillCorner's expected possession value.

### Jump check

When a defender leaves her player to press the ball, we solve the problem again with her forced onto the
ball carrier.

- If **no new free player** appears, her teammates could cover behind her, so the jump was smart.
- If **a new free player** appears, the jump left a gap.

### Linking to outcomes

For each pressing episode, we compare outcomes that favor the defense (turnover, forced backward pass)
with outcomes that favor the attack (the ball reaching a free player, or progressing past the press).
We will test whether coordination, risk and the share of "smart" jumps predict these outcomes. We can
use SkillCorner's engagement flags, such as `force_backward` and `beaten_by_possession`, as
additional labels.

## 4. Plan and risks

1. **Pipeline.** Smooth the tracking data and compute velocities. Cut frames into pressing episodes using
   the engagement event frames.
2. **Model.** Implement the per-frame matching and calibrate \(R\) and \(\tau\). Each graph has only about
   5 players per side, so solving it every frame is cheap.
3. **Validate.** Check that inferred jumps line up with SkillCorner's `pressing` engagement labels and
   their timing.
4. **Analyze and visualize.** Show coordination and risk over time within episodes, compare teams and
   players, and model outcomes.

**Risks:**

- Extrapolated positions add noise away from the ball.
- Time-to-intercept depends on modeling choices.
- Tracking files are large, about 90 MB per match, so we will process matches one at a time.
- With only 20 matches, team-level comparisons will be noisy. Auckland FC appears in 7 matches and
  Newcastle in 1.
