# Study protocol

This file fixes the question, the methods and the measures before any result exists.
Changes are listed at the bottom with their reason.

## 1. The situation

A robot arm picks up an object by looking at two camera pictures and choosing how to move its hand.
The program that turns pictures into hand movements is the **policy**. It is trained by imitation:
it is shown recorded attempts by an **expert** and learns to copy them.

A policy trained this way works when the pictures resemble the ones it was trained on.
When the room is darker, the table has another surface, or the camera has moved, it often fails,
and it gives no sign that it is about to fail.

A **monitor** is a second, small program that watches the same pictures and gives each one a score.
A low score means "this resembles my training pictures". A high score means "this does not".
When the score passes a fixed **threshold**, the monitor fires.

## 2. The question

When the monitor fires, the expert can take control and finish the attempt, and those expert
movements can be recorded as new training data.

> Does expert data recorded after the monitor fires improve the policy more than the same amount
> of expert data recorded at other times?

"The same amount" is counted in **expert steps**: one step is one hand movement chosen by the expert.

## 3. The collection methods

All methods record exactly the same number of expert steps, under the same mix of room
appearances.

| Method | Who starts the attempt | When the expert takes over |
|---|---|---|
| Whole attempts | expert | from the first step |
| Novelty monitor | policy | when the monitor fires at the novelty threshold |
| Failure monitor | policy | when the monitor fires at the failure threshold |
| Random time | policy | in attempts and at steps drawn at random |

The monitor is the same in both monitor methods. Only the threshold differs (section 4).
The novelty threshold asks "is this picture unlike the training pictures?".
The failure threshold is higher and asks "is this attempt likely to fail?".

"Whole attempts" is the common practice of showing the expert the changed rooms from the start.

"Random time" is the control for "Failure monitor". It takes over in the same share of attempts,
at steps drawn from the takeover steps observed under "Failure monitor" with the same policy, but
it picks the attempts and the steps at random. If "Failure monitor" beats "Whole attempts" but
not "Random time", the benefit comes from the expert starting in states the policy reached, not
from the monitor's choice of attempts and moments. If the policy finishes the task before the
drawn step, nothing is recorded for that attempt.

## 4. Setup

- Simulator: MuJoCo through robosuite. Robot: Franka Panda arm. Control rate: 20 steps per second.
- Task: put a can in a bin (`PickPlaceCan`). If one policy training takes more than 2 hours on the
  study machine, the first result uses lifting a cube (`Lift`), and the can task follows.
- Policy input: two 84 x 84 colour pictures (a fixed camera and a camera on the hand) and the
  position of the hand and fingers. Policy output: the next 16 hand movements, of which 8 are used.
- Policy: Diffusion Policy (Chi et al., 2023) with a convolutional picture encoder.
- Expert: a scripted controller that reads the true object position from the simulator.
- Monitor: random network distillation (Burda et al., 2018) on the policy's picture features.
  The monitor fires after 3 consecutive steps above the threshold. It is not consulted during
  the first 16 steps of an attempt, which are the policy's first two plans.
- Novelty threshold: the lowest value at which the monitor fires in at most 5 percent of 200
  held-out successful policy attempts in the training look.
- Failure threshold: set on 100 policy attempts in collection looks (20 per kind of unfamiliar
  look) whose outcome is known. It is the value at which "the monitor fired" best matches "the
  attempt failed" (highest balanced accuracy). This method uses 100 success-or-failure labels
  that no other method uses, and every result says so.

### Room appearances ("looks")

A look is a full description of how the scene is drawn. Four things can change:

1. Lighting: position, brightness and colour of the lights.
2. Surfaces: the texture and colour of the table, bins and object.
3. Camera position: a shift and rotation of the fixed camera.
4. Camera sensor: exposure, noise, blur and lens distortion applied to the finished picture.

The **training look** fixes all four. **Unfamiliar looks** change one or more of them.
Collection draws looks from one set of ranges. Testing draws from a second set of values that
collection never used, so a method cannot win by having seen the test looks.

## 5. Procedure, per seed

1. Record expert attempts in the training look. Train the first policy on them.
2. Fit the monitor and set its two thresholds.
3. For each method and each budget (4,000 and 8,000 expert steps): run collection until the
   budget is spent. Collection attempts use the mix a deployed robot would meet: one attempt in
   six is in the training look, and the other five in six are split equally between the five
   kinds of unfamiliar look (lighting, surfaces, camera position, camera sensor, several at
   once). All methods are given the same sequence of starting conditions and looks.
4. Continue training the first policy on the old data plus the new data, for the same number of
   training updates in every method. One more run continues training with no new data.
5. Test each resulting policy on 200 attempts in the training look and 200 attempts in unfamiliar
   test looks. The 400 starting conditions are the same for every policy.

Seed 0 is the pilot. Design decisions were made while looking at it, so it is not part of any
reported comparison. First result: seeds 1 to 3, both budgets. Full study: seeds 1 to 5, both
budgets.

## 6. Measures

- Main measure: success rate on the 200 unfamiliar test attempts.
- Main comparisons: Failure monitor minus Whole attempts, and Failure monitor minus Random time,
  as differences in success rate with a 95 percent interval (bootstrap over seeds and test
  attempts, paired by starting condition).
- Secondary comparisons, reported the same way: Novelty monitor minus Whole attempts, and Failure
  monitor minus Novelty monitor. No correction is made for the number of comparisons, so the
  secondary ones are read as descriptions.
- Also reported: success in the training look (to see whether new data harms it), success in
  each kind of unfamiliar look, how often the monitor fires in each look, the step at which the
  expert took over, how each method's expert steps were divided over the kinds of look, how often
  the expert succeeds after taking over, and how many attempts each method needed to spend its
  budget.

The difference is also listed for each seed separately. With 3 to 5 seeds the interval is too
narrow when seeds disagree, and the per-seed list shows whether they do.

A difference whose interval includes zero is reported as "no difference measured".
Every number in the write-up is produced by a script in this repository from stored run files.

## 7. Tracing

Every recorded step stores: the attempt it came from, the look, who chose the movement
(expert or policy), the collection method, the policy version that was running, the monitor
version, the threshold and the monitor score at that step. Every trained policy stores the list
of dataset versions it was trained on. Any training sample can be followed back to the moment
that produced it.

## 8. What would count as each outcome

Read for "Failure monitor":

- Better than both Whole attempts and Random time: the monitor selects useful attempts and moments.
- Equal to Random time, both better than Whole attempts: starting from the policy's own
  states is what helps. The monitor adds nothing at this budget.
- All equal: at this budget the choice of collection method does not matter.
- Worse: the monitor concentrates data on a narrow set of looks. The per-look firing
  rates will show whether that is the cause.

All four are results and are reported the same way.

## 9. Extensions, each only after the full study is complete

1. A second task, to check the result is not specific to one task.
2. A second monitor, to check the result is not specific to random network distillation.
3. A second renderer (a ray tracer) as an unfamiliar look, to measure how much a policy trained
   on one renderer loses on another.
4. The camera sensor model rewritten as a GPU kernel, with its speed measured.

## Changes

### After the pilot seed's first policy and monitor, before any collection run

The first policy of the pilot seed succeeded in 199 of 200 training-look test attempts and in
108 of 200 unfamiliar ones. Watching the monitor on 150 of its attempts showed three things that
the first version of this protocol did not allow for.

1. The first steps of every attempt scored high, in the training look as well. With the
   threshold set so that 5 percent of training-look steps were above it, the monitor fired by
   step 2 in 30 of 50 training-look attempts. Change: the monitor is not consulted during the
   first 16 steps, and the novelty threshold is set per attempt (fires in at most 5 percent of
   successful training-look attempts) instead of per step.
2. At that threshold the monitor fired in every unfamiliar attempt, including all 40 attempts in
   camera and sensor looks, every one of which the policy completed. "Monitor" would have taken over at the
   start of every unfamiliar attempt and been almost the same method as "Whole attempts".
3. The size of the score did follow failure. Taking each attempt's average score after
   the opening steps, the median over failed attempts was 13 to 22 times the threshold, depending
   on the kind of look. Over unfamiliar attempts that succeeded it was 1 to 6 times the threshold. Change: a second, higher threshold set on attempts with known
   outcome ("Failure monitor") is added as a method, and "Random time" becomes its control.

Seed 0, on which this was seen, became the pilot and is excluded from reported comparisons.

### After the pilot seed's collection runs, before any study seed

The pilot seed ran all four methods at the 4,000 budget, and "Whole attempts" also at 8,000 and
16,000 expert steps. Successes on the 200 unfamiliar test attempts:

| Policy | Unfamiliar | Lighting | Surfaces | Several at once |
|---|---|---|---|---|
| No new data | 106 | 24 of 40 | 1 of 40 | 6 of 40 |
| Whole attempts, 4,000 | 125 | 38 | 2 | 10 |
| Novelty monitor, 4,000 | 126 | 38 | 2 | 9 |
| Failure monitor, 4,000 | 124 | 37 | 1 | 8 |
| Random time, 4,000 | 124 | 34 | 1 | 10 |
| Whole attempts, 8,000 | 138 | 39 | 10 | 15 |
| Whole attempts, 16,000 | 139 | 39 | 10 | 15 |

Camera and sensor looks were at 36 of 40 or more for every policy, the one with no new data
included.

What this showed, and what was decided:

1. At 4,000 expert steps every method gained the same amount, almost all of it in lighting looks.
   Surface looks did not improve under any method. They started to improve at 8,000.
   Decision: the first result reports both budgets for seeds 1 to 3, not the 4,000 budget alone.
2. To see whether surface looks stay low because test surfaces differ too much from collection
   surfaces, four pilot policies were also run on 20 new starting conditions per kind of look
   drawn from the collection ranges. Surface successes there were 0 of 20 (no new data), 2 (whole
   attempts, 4,000), 3 (failure monitor, 4,000) and 6 (whole attempts, 8,000), close to the test
   results. The cause is the amount of data, not the distance between the two sets of ranges.
   Decision: the look ranges and the test list stay as they are.
3. Success did not grow from 8,000 to 16,000 expert steps. Decision: the budgets stay at 4,000
   and 8,000, and continued training stays at 10,000 updates.
4. "Failure monitor" spent 3,363 of its 4,000 expert steps in surface looks and looks with
   several changes at once, the two
   kinds the policy fails in, and took over at a median of step 70. Its data therefore holds no
   expert steps for the first part of an attempt in those looks. Section 6 now also reports the
   takeover step and the division of expert steps over the kinds of look.

### After the first result (seeds 1 to 3)

The methods, the looks, the budgets, the test list and the planned comparisons did not change.
Two things were added to the report, and one gap in section 8 is recorded.

1. The planned bootstrap draws test attempts separately for each seed. The test list is the same
   for every seed, so the report now also gives the interval in which one draw of attempts is
   used for all seeds. The planned interval stays the one the verdicts are read from. Where the
   two disagree, the write-up says so.
2. The report now prints the step of takeover, the monitor's firing in each kind of look and the
   totals over seeds, which section 6 promised.
3. Section 8 did not list the outcome that was measured: "Failure monitor" equal to "Whole
   attempts" and above "Random time". "Random time" against "Whole attempts" was not a planned
   comparison and is reported without an interval.

### One method added after the first result

Written before this method was run on any seed.

**What the first result left open.** "Failure monitor" recorded more expert steps in surface
looks than any other method, and its policy did not improve there. Its expert steps begin where
the monitor fired (a median of step 37 to 52), so its data holds no expert steps for the first
part of those attempts. The first result cannot tell two readings apart: the monitor picks
attempts that are not worth more than others, or it picks useful attempts and the data it keeps
from them is missing the part that matters.

**The added method: "Failure monitor, from the start".** The policy starts the attempt and the
monitor watches it at the failure threshold, as in "Failure monitor". When the monitor fires,
the policy's attempt is thrown away, the scene is set back to the same starting condition, and
the expert performs the whole attempt from the first step. Those expert steps are recorded. When
the monitor does not fire, nothing is recorded. The budget, the sequence of starting conditions
and looks, the continued training and the test are the same as for the four planned methods.

So the monitor still chooses which attempts are recorded, and every recorded attempt is whole.
For the same starting condition the expert's attempt is the one "Whole attempts" would record.

**Comparisons**, reported like the planned ones, at both budgets and for study seeds 1 to 5:

- "Failure monitor, from the start" minus "Failure monitor": does recording the start of the
  chosen attempts help?
- "Failure monitor, from the start" minus "Whole attempts": is the monitor's choice of attempts
  worth more than the plain mix of looks?

**Reading.** Above "Whole attempts": the monitor's choice of attempts is worth more once the
attempts are whole. Equal to "Whole attempts": choosing attempts by the monitor adds nothing
over the plain mix at these budgets. Below: concentrating the data on the looks the policy fails
in costs more than it gains. All three are results.

This method was designed after seeing seeds 1 to 3. Its comparisons are therefore reported
apart from the planned ones and named as added afterwards.

