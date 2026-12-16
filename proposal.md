# Pressing as a Matching Problem

**Using bipartite min-cost max flow to model optimal defensive coordination versus risk**

Project proposal — Morgan Mayer, Christian Asimou, Cole Pridgen

## 1. Question

When a team presses, one defender leaves her player to close down the ball, and the rest of the team has to
cover behind her. Pressing works when that cover happens and fails when it leaves an attacker free. We
study **team pressing**: presses linked into what SkillCorner calls a pressing chain, not one defender
putting pressure on the ball alone. We want to measure this directly from tracking data:

1. At any moment, how well are the defenders near the ball **coordinated**? In other words, how many nearby
   attackers have someone who can reach them in time?
2. How much **risk** do the uncovered attackers create, given where they are on the pitch?
3. When a defender **jumps** to press, could her teammates have covered the gap, or did the jump open
   one?
4. Do these measures predict whether a press wins the ball or the ball reaches a free player?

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
  the ball.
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

For each pressing episode, we compare outcomes that favor the defense (a `regain` or `disruption` at
the end of the chain, or a forced backward pass)
with outcomes that favor the attack (the ball reaching a free player, or progressing past the press).
We will test whether coordination, risk and the share of "smart" jumps predict these outcomes. We can
use SkillCorner's engagement flags, such as `force_backward` and `beaten_by_possession`, as
additional labels.

## 4. Plan and risks

1. **Pipeline.** Smooth the tracking data and compute velocities. Cut frames into pressing episodes using
   the engagement event frames.
2. **Model.** Implement the per-frame matching and calibrate \(R\) and \(\tau\). Each graph has only about
   5 players per side, so solving it every frame is cheap.
3. **Validate.**
   - Check that inferred jumps line up with SkillCorner's active engagements (`pressing`, `pressure` and
     `recovery_press`) and their timing. `pressing` and `pressure` are the same physical action and
     differ only in whether they are part of a chain, so a real jump can carry either label. We leave out
     `other`, which SkillCorner uses when the defender is not actively pressing.
   - Check the free-player measure against SkillCorner's `difficult_pass_target` flag, which marks
     passing options with under 65% predicted pass completion. Attackers the model marks as free
     should mostly not be difficult pass targets.
4. **Analyze and visualize.** Show coordination and risk over time within episodes, compare teams and
   players, and model outcomes.

**Risks:**

- Extrapolated positions add noise away from the ball.
- Time-to-intercept depends on modeling choices.
- Tracking files are large, about 80 MB per match (roughly 15 GB for the full season), so we will
  download every match's events once and process tracking one match at a time.
- SkillCorner withholds dynamic events for some matches because of tracking quality, so a few matches
  cannot be analyzed.
