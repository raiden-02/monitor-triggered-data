# Study protocol

This file fixes the question, the methods and the measures before any result exists.
Changes after the first result are listed at the bottom with their reason.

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

## 3. The three collection methods

All three record exactly the same number of expert steps, under the same mix of room appearances.

| Method | Who starts the attempt | When the expert takes over |
|---|---|---|
| Whole attempts | expert | from the first step |
| Random time | policy | at a step drawn at random |
| Monitor | policy | when the monitor fires |

"Whole attempts" is the common practice of showing the expert the changed rooms from the start.
"Random time" is the control that separates two explanations. If "Monitor" beats "Whole attempts"
but not "Random time", the benefit comes from the expert starting in states the policy reached,
not from the monitor.

In "Random time", takeover steps are drawn from the takeover steps observed under "Monitor"
with the same policy, so both methods take over equally early on average.

## 4. Setup

- Simulator: MuJoCo through robosuite. Robot: Franka Panda arm. Control rate: 20 steps per second.
- Task: put a can in a bin (`PickPlaceCan`). If one policy training takes more than 2 hours on the
  study machine, the first result uses lifting a cube (`Lift`), and the can task follows.
- Policy input: two 84 x 84 colour pictures (a fixed camera and a camera on the hand) and the
  position of the hand and fingers. Policy output: the next 16 hand movements, of which 8 are used.
- Policy: Diffusion Policy (Chi et al., 2023) with a convolutional picture encoder.
- Expert: a scripted controller that reads the true object position from the simulator.
- Monitor: random network distillation (Burda et al., 2018) on the policy's picture features.
  The threshold is set on held-out successful attempts in the training room so that 5 percent of
  those steps are above it. The monitor fires after 3 consecutive steps above the threshold.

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
2. Fit the monitor and set its threshold.
3. For each method and each budget (4,000 and 8,000 expert steps): run collection until the
   budget is spent. Collection attempts use the mix a deployed robot would meet: one attempt in
   six is in the training look, and the other five in six are split equally between the five
   kinds of unfamiliar look (lighting, surfaces, camera position, camera sensor, several at
   once). All three methods are given the same sequence of starting conditions and looks.
4. Continue training the first policy on the old data plus the new data, for the same number of
   training updates in every method. A fourth run continues training with no new data.
5. Test each resulting policy on 200 attempts in the training look and 200 attempts in unfamiliar
   test looks. The 400 starting conditions are the same for every policy.

First result: 3 seeds, the 4,000 budget. Full study: 5 seeds, both budgets.

## 6. Measures

- Main measure: success rate on the 200 unfamiliar test attempts.
- Main comparison: Monitor minus Random time, and Monitor minus Whole attempts, as differences in
  success rate with a 95 percent interval (bootstrap over seeds and test attempts, paired by
  starting condition).
- Also reported: success in the training look (to see whether new data harms it), how often the
  monitor fires in each look, how often the expert succeeds after taking over, and how many
  attempts each method needed to spend its budget.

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

- Monitor better than both: the monitor selects useful moments.
- Monitor equal to Random time, both better than Whole attempts: starting from the policy's own
  states is what helps. The monitor adds nothing at this budget.
- All three equal: at this budget the choice of collection method does not matter.
- Monitor worse: the monitor concentrates data on a narrow set of looks. The per-look firing
  rates will show whether that is the cause.

All four are results and are reported the same way.

## 9. Extensions, each only after the full study is complete

1. A second task, to check the result is not specific to one task.
2. A second monitor, to check the result is not specific to random network distillation.
3. A second renderer (a ray tracer) as an unfamiliar look, to measure how much a policy trained
   on one renderer loses on another.
4. The camera sensor model rewritten as a GPU kernel, with its speed measured.

## Changes after the first result

None.
