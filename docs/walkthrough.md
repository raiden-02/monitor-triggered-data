# Walkthrough: the study from the ground up

This page explains the whole study to a reader who can program and knows a little machine
learning, and who has never worked with robots. It is ordered so that no word is used before it
has been explained.

Every chapter has the same four steps. An everyday picture. A diagram drawn from the study's own
run files. What really happens. The words the field uses for it, so that papers and
conversations become readable. The [glossary](#glossary) at the end collects those words.

The exact rules of the study are in [the protocol](protocol.md). Every number of the outcome is
in [the results](results.md).

---

## Part 1. A robot that learns by copying

### 1. One attempt

**Picture.** A person sits at a table and is asked to put a can into a box. They get 20 seconds.
They look, reach, grip, lift, move and let go.

![One expert attempt as the two cameras saw it. It took 128 steps, a little over 6 seconds.](figures/walkthrough/attempt_strip.png)

**What really happens.** The robot is a simulated arm with seven joints and a hand with two
fingers. A simulator computes the physics and draws the pictures. Twenty times per second
something has to choose how the hand moves next. One such choice is a **step**. An **attempt**
is at most 400 steps, which is 20 seconds. It succeeds when the can lies in the bin, and it
fails when the time runs out.

At every step there is something to look at and something to decide.

- **What is seen:** two colour pictures of 84 x 84 pixels, one from a fixed camera in front of
  the table and one from a camera on the hand. With them come 9 numbers that say where the hand
  is, how it is turned and how far the fingers are open.
- **What is decided:** 7 numbers. Three move the hand (left or right, forward or back, up or
  down), three turn it, and one opens or closes the fingers.

**Terms.** An attempt is an *episode* or *rollout*. A step is a *control step*. What is seen is
the *observation*. What is decided is the *action*. The hand is the *end effector*. The arm is a
Franka Panda, the simulator is MuJoCo, used through the robosuite library, and the task is
robosuite's `PickPlaceCan`.

### 2. The policy, and how it learns

**Picture.** An apprentice watches a craftsman do the same job two hundred times, then does it
alone by doing what the craftsman did in situations that looked the same.

![Side view of the hand's path. Grey: all 200 expert attempts, with a dot where the fingers closed on the can. Black: three attempts the trained policy drove alone.](figures/walkthrough/expert_paths.png)

**What really happens.** The **policy** is the program that turns what is seen into what is
decided. Here it is a neural network with about 41 million adjustable numbers. Nobody writes its
rules. It is trained by **imitation**: it is shown recorded attempts by an **expert** and is
adjusted, a little at a time, until its decisions match the expert's decisions for the same
pictures.

The expert in this study is not a person. It is a hand-written program that reads the true
position of the can from the simulator and moves the hand there. A real robot has no such
access, which is exactly why the expert is useful as a teacher and useless as the final product.
The policy has to do the same job from pictures alone.

The first policy of every repetition of the study is trained on 200 successful expert attempts
in one fixed scene, about 26,500 steps, which is 22 minutes of expert movement. Training takes
30,000 small adjustments and about 22 minutes on one graphics card.

**Terms.** Learning from recorded expert attempts is *imitation learning*, and this plain form
of it is *behaviour cloning*. The recorded attempts are *demonstrations*. The adjustable numbers
are *weights* or *parameters*. One small adjustment is a *training update* or *gradient step*.

### 3. How the policy chooses a movement

**Picture.** A sculptor starts from a rough block and removes what does not belong, looking at
the model in front of them after every cut.

![One plan after 0, 2, 4, 6, 8 and 10 cleaning passes. Square: where the hand is. Filled dots: the 8 movements that are carried out. Grey line: what the expert did from the same moment.](figures/walkthrough/denoising.png)

**What really happens.** The policy does not compute one movement directly. It starts from 16
movements made of pure random noise. Then it cleans them in 10 passes. In every pass the network
looks at the last two observations and at the noisy movements, and says which part of them is
noise. That part is removed. What is left after the last pass is a plan of 16 movements.

The robot carries out the first 8 movements of the plan, which takes 0.4 seconds. Then the
policy looks again and makes a new plan. So it never commits further ahead than it can see.

Training runs the same idea backwards. Take 16 real expert movements, add a known amount of
noise, and adjust the network until it names that noise correctly.

Why this detour? Often there are several good ways to do the same thing, such as passing an
obstacle on the left or on the right. A network that outputs one movement directly tends to
output the average of the good ways, which can be a bad way. Removing noise ends in one of the
good ways.

**Terms.** A policy that produces actions by removing noise is a *diffusion policy* (Chi et al.,
2023). The cleaning is *denoising*, done here with the *DDIM* sampler. The plan is an *action
chunk*. Carrying out part of a plan and then planning again is *receding-horizon control*.

---

## Part 2. The problem

### 4. The same scene, drawn differently

**Picture.** You can make coffee in your own kitchen half asleep. In a friend's kitchen, with
other cupboards and other light, you hesitate and reach for the wrong door.

![The same scene in the six kinds of look. Bar: test attempts passed by a policy trained only in the training look, over five seeds.](figures/walkthrough/looks.png)

**What really happens.** A **look** is the full description of how the scene is drawn. The
study changes four things about it.

1. **Lighting:** where the lights are, how bright and what colour.
2. **Surfaces:** the texture and colour of the floor, the bins and the can.
3. **Camera:** the fixed camera is shifted and turned a little.
4. **Sensor:** exposure, noise, blur and lens distortion applied to the finished picture.

The **training look** fixes all four. An **unfamiliar look** changes one of them, or several at
once. The task itself does not change. The can, the bin and the physics are the same.

A policy trained only in the training look succeeds there in 965 of 1,000 test attempts. With
other lighting it succeeds in 124 of 200. With other surfaces it succeeds in 9 of 200. The
policy gives no sign of this. It keeps moving as if nothing were different.

One more reason makes this worse than it sounds. A small early mistake puts the hand in a place
the expert never visited. The picture from there is unlike any training picture too, so the next
decision is worse, and the errors feed each other.

**Terms.** Inputs unlike the training data are *out of distribution*. The change between
training and use is *distribution shift*, and for pictures *visual domain shift*. Errors feeding
each other is *compounding error*, or *covariate shift* in the imitation learning literature.

### 5. The usual fix, and what it costs

**Picture.** When the apprentice fails in a new workshop, the craftsman comes over. The
craftsman's time is the expensive part, so the question is what to do with it. Show whole jobs
from the beginning? Or let the apprentice work and step in when it goes wrong?

![Two attempts in a surface look. Grey: the policy moves the hand. Dot: the monitor fires. Green: the expert takes over and finishes. Thin lines: expert attempts in the training look.](figures/walkthrough/takeover_path.png)

**What really happens.** The fix is to record more expert steps in the unfamiliar looks and
train the policy further on the old and the new data together. Expert time is what limits this,
so the study counts cost in **expert steps**: one step is one movement chosen by the expert. The
two budgets are 4,000 expert steps (about 30 whole attempts, a little over 3 minutes of expert
movement) and 8,000 (about 61 attempts).

There are two ways to spend a budget.

- **Whole attempts.** The expert does the job from the first step, in a mix of looks.
- **Takeover.** The policy starts. At some step the expert takes control and finishes. Only the
  expert's part counts against the budget.

A takeover puts expert steps exactly where the policy went wrong, in situations the policy
itself got into. That sounds like better value per step. It needs one thing that whole attempts
do not need: something has to decide when to take over.

**Terms.** A takeover is an *intervention*. Collecting expert data in the situations the policy
itself reaches is the idea behind *DAgger* (Ross et al., 2011), and the form in which a
supervisor decides when to step in is *HG-DAgger* (Kelly et al., 2019). The family is called
*interactive imitation learning*. [Prior work](prior_work.md) lists the papers closest to this
study.

---

## Part 3. The monitor

### 6. A score for "I have not seen this before"

**Picture.** A teacher makes up a list of questions whose answers follow no rule anyone could
guess. A student learns the answers to the practice questions by heart. On a practice question
the student matches the teacher. On a new question the student has to guess, and misses. How far
the student misses tells you how new the question is.

![The score at every step of real attempts by the first policy. Grey: 191 successful attempts in the training look. Red: 18 failed attempts in surface looks. Green dots: where the monitor fires at the failure threshold.](figures/walkthrough/monitor_trace.png)

**What really happens.** The **monitor** is a second, small program that runs beside the policy
and gives every step a score. A low score means "this resembles what I was trained on". A high
score means "this does not".

It is built from two small networks.

- The **teacher** network has random numbers in it and is never trained. Its output for any
  input is fixed and follows no pattern.
- The **student** network is trained to give the teacher's output on the training steps.

On steps like the training ones the student has practised, so the two outputs are close. On
unfamiliar steps the student has not practised, so they are far apart. The score of a step is
the squared distance between the two outputs.

The monitor does not look at the pictures themselves. It looks at the policy's own summary of
its last two observations: 274 numbers (64 per picture, plus the 9 hand numbers, for each of the
two). So the monitor measures "unfamiliar to this policy", and it costs almost nothing to run. Fitting
it takes about 15 seconds.

**Terms.** This monitor is *random network distillation* (Burda et al., 2018). The teacher is
the *target network* and the student is the *predictor network*. The policy's summary is its
*features* or *embedding*. Scoring unfamiliarity is *novelty detection* or *out-of-distribution
detection*. A program that watches a learned system while it runs is a *runtime monitor*.

### 7. When the monitor fires

**Picture.** A smoke alarm set too sensitive goes off when you make toast. Set too dull, it
sleeps through a fire. The place where you set it decides what it is an alarm for.

![One dot per attempt: the highest score it held for 3 steps in a row. Each threshold is a vertical line.](figures/walkthrough/thresholds.png)

**What really happens.** A score alone does nothing. The monitor **fires** when the score has
been above a **threshold** for 3 steps in a row. It is not asked during the first 16 steps of an
attempt, because every attempt scores high there, in the training look as well.

The same monitor is used with two thresholds, and they ask different questions.

- The **novelty threshold** asks "is this picture unlike the training pictures?". It is the
  lowest value at which the monitor fires in at most 5 percent of successful attempts in the
  training look. No knowledge of failures is needed to set it.
- The **failure threshold** asks "is this attempt likely to fail?". It is set on 100 policy
  attempts in unfamiliar looks whose outcome is known, at the value where "the monitor fired"
  best matches "the attempt failed". It is four to six times higher. In every repetition of the
  study it fired in every failed attempt of those 100 and in 1 to 4 of the successful ones.

The failure threshold costs something the novelty threshold does not: 100 attempts that somebody
has to watch and label as success or failure.

**Terms.** Choosing a threshold on held-out attempts is *calibration*. Firing on a good attempt
is a *false alarm* or *false positive*. "Best matches" is the highest *balanced accuracy*, the
average of the share of failures caught (*sensitivity*) and the share of successes left alone
(*specificity*).

---

## Part 4. The experiment

### 8. Five ways to spend the same budget

**Picture.** Five ways the craftsman could spend the same two hours with the apprentice. Show
whole jobs. Step in the moment anything looks unusual. Step in when the job is going wrong. Step
in at moments drawn from a hat. Or, when the job is going wrong, stop it and show that whole job
from the beginning.

![One row per attempt, with the same starting situation in the same row of every panel. Grey: the policy moved the hand. Colour: the expert moved it, and those steps were recorded. Every panel holds 8,000 coloured steps. Black ticks in the last panel: where the monitor had fired.](figures/walkthrough/collection_timelines.png)

**What really happens.** The question of the study is this.

> Does expert data recorded after the monitor fires improve the policy more than the same amount
> of expert data recorded at other times?

Each method below records exactly the same number of expert steps.

| Method | Who starts | When the expert takes over | What is recorded |
|---|---|---|---|
| Whole attempts | expert | from the first step | the whole attempt |
| Novelty monitor | policy | when the monitor fires at the novelty threshold | from that step on |
| Failure monitor | policy | when the monitor fires at the failure threshold | from that step on |
| Random time | policy | in attempts and at steps drawn at random | from that step on |
| Failure monitor, from the start | policy | when the monitor fires at the failure threshold | the attempt is thrown away and the expert does it again from the first step |

**Random time** exists to answer one objection. Suppose the failure monitor wins. Is that
because the monitor chose well, or only because the expert started from situations the policy
had got itself into? Random time takes over in the same share of attempts and at the same kind
of step as the failure monitor, but picks both at random. If the failure monitor beats it, the
monitor's choice mattered.

**Failure monitor, from the start** was added after the first three repetitions had been seen,
to test one explanation of what they showed. Chapter 13 comes back to it. Its comparisons are
kept apart from the planned ones for that reason.

**Terms.** Whole attempts are *full demonstrations*. Takeover data is *intervention data*. A
method that exists only to rule out an explanation is a *control*.

### 9. Making the comparison fair

**Picture.** To compare five fertilisers you use the same seeds, the same soil, the same water
and the same days. You also plant several plots, because one plot can be lucky.

![Seed 1 at 8,000 expert steps. Each strip is one policy's 400 test attempts in the same order. Filled: passed.](figures/walkthrough/study_tree.png)

**What really happens.** One repetition of the study goes like this.

1. Train the first policy on 200 expert attempts in the training look.
2. Fit the monitor and set its two thresholds.
3. Let every method collect its budget. One attempt in six is in the training look and the rest
   are split equally over the five kinds of unfamiliar look, as a robot in use might meet them.
4. Continue training the first policy on the old data plus each method's new data.
5. Test every resulting policy on 400 attempts: 200 in the training look and 200 in unfamiliar
   looks, 40 per kind.

These things are held equal so that only the collection method differs.

- **The same starting situations in the same order** for every method.
- **The same number of expert steps.**
- **The same amount of further training:** 10,000 adjustments for every policy.
- **A policy that gets the further training and no new data.** Without it, a gain could come
  from the extra training alone.
- **The same 400 test attempts** for every policy.
- **Test looks that collection never used.** Collection draws its looks from one set of values
  and the test from another, so no method can win by having seen the test.

The whole procedure is repeated five times from scratch with different random numbers. One
repetition is a **seed**. A sixth one, the **pilot**, was used to make design decisions and is
left out of every reported number, because decisions made while looking at data fit that data
too well.

The question was written down in the protocol before any result existed. The pilot then shaped the
methods, and the rules were fixed before the first of the five seeds. Every change is listed there
with its reason.

Those five seeds trained 60 policies and ran 22,000 test attempts. Five more seeds of the same
size came later, for a check that chapter 14 explains.

**Terms.** Holding everything equal except one thing is a *controlled experiment*. The policy
with no new data is a *baseline*. Test data the methods never saw is *held out*. Writing the
analysis down before the results is *pre-specification*, and *pre-registration* is its formal
version.

### 10. Reading a difference

**Picture.** Two archers shoot 200 arrows each. One hits 130 times and the other 138. Is the
second one better, or was it a good day? The useful question is how much the gap of 8 would move
if they shot again.

![Small dots: the difference in each seed. Large dot: the mean. Bar: the interval. Black rows have an interval that excludes zero. The two rows below the line are the added comparisons.](figures/walkthrough/comparisons.png)

**What really happens.** The main measure is the share of the 200 unfamiliar test attempts a
policy passes. Two methods are compared by the **difference** of those shares, in percentage
points.

How much would that difference move if the study were run again? The study answers with a
simple computer experiment on its own results. Draw five seeds at random from the five, with
repeats allowed. For each drawn seed, draw 200 test attempts from the 200 the same way. Compute
the difference on that draw. Do this 10,000 times. The range that holds the middle 95 percent of those differences
is the **interval**.

- If the interval lies entirely above zero, the first method is reported as **higher**.
- If it lies entirely below zero, **lower**.
- If it includes zero, **no difference measured**. This does not say the methods are equal. It
  says this study cannot tell them apart.

Three more habits keep the reading honest.

- The difference is listed for every seed, so disagreement between seeds is visible.
- Two comparisons were named in advance as the main ones. The others are read as descriptions,
  because the more comparisons one makes, the more likely one of them looks real by chance.
- The interval is computed a second, stricter way, and the results say where the two disagree.

**Terms.** The computer experiment is the *bootstrap*. The interval is a *95 percent confidence
interval*. Comparing two policies on the same test attempts is a *paired* comparison. The
problem of many comparisons is *multiple comparisons*.

---

## Part 5. What came out

### 11. The planned answer

![Unfamiliar test attempts passed, per seed and method](figures/unfamiliar_success.png)

Each dot is one seed. Read the first five columns. The last one is the added method.

1. **Every method helps.** With no new data a policy passes about 105 of 200 unfamiliar test
   attempts. With 8,000 expert steps from any method it passes 123 to 136.
2. **The failure monitor equals whole attempts.** At 8,000 expert steps the difference is +0.1
   points, with an interval from -3.8 to +4.3.
3. **The failure monitor beats random time.** It is ahead by 3.7 points, with an interval from
   +1.3 to +6.3, and ahead in all five seeds at both budgets. So the monitor's choice does carry
   information.
4. **The novelty monitor has the highest mean, and its lead is not established.** It is about
   3 points above whole attempts and the interval touches zero.

So the answer to the question is: **not more than whole attempts, and more than random
moments.**

### 12. Where the steps went

![Expert steps recorded in surface looks, against surface test attempts passed](figures/surface_steps.png)

The failure monitor did what it was built for. It put 82 percent of its expert steps into the
two kinds of look the policy fails in most. In surface looks it recorded almost three times as
many expert steps as whole attempts did. Its policy still passed only 17 of 200 surface test
attempts, against 34 for whole attempts.

Look back at the diagram in chapter 8 for the reason the study proposes. The failure monitor's
recordings begin where the monitor fired, a median of about 2 seconds into the attempt, after the
policy has already gone wrong. They hold no expert steps for the beginning of an attempt in those
looks. A policy that goes wrong at the beginning is never shown how to begin.

At this point that was only a reading that fit the numbers.

### 13. The added method

To test the reading, one method was added: **failure monitor, from the start**. The monitor
still picks the attempts. When it fires, the attempt is thrown away and the expert does the same
attempt again from the first step.

Now the two failure monitor methods record about the same number of steps in the same looks.
The difference by design is whether the recordings include the beginning. One more came with it: a
few takeovers ended without success and stayed in the training data (chapter 15).

- Against **whole attempts** it is ahead by 4.3 points at 8,000 expert steps, with an interval
  from +2.2 to +6.5, and ahead in all five seeds at both budgets.
- Against the **failure monitor** it is ahead by 4.2 points at 8,000 expert steps. This is less
  firm: the stricter interval touches zero.
- In **surface looks** its policy passed 59 of 200 test attempts. The failure monitor's passed
  17, with about the same number of expert steps there.

So choosing attempts with the monitor is worth more than a plain mix, once the chosen attempts
are recorded whole.

### 14. The check on new seeds

Someone who throws darts at a wall and then draws the target around them always looks accurate.
The fair test is to leave the target where it is and throw again.

The added method was designed after looking at the first seeds, so those seeds could flatter it.
The novelty monitor was planned before seed 1 ran, but its lead was singled out only after the
results were seen. So five new repetitions, seeds 6 to 10, were run. What would count as "confirmed" was written down before the first of them started:
both intervals, on the new seeds alone, must lie above zero.

![Lead over whole attempts in seeds 1 to 5 and in seeds 6 to 10](figures/confirming_run.png)

The long black line is whole attempts. Each dot is one seed, and the short black tick is their
mean. The thick and the thin bar are the two intervals of chapter 10.

- **Failure monitor, from the start: confirmed.** All five new dots lie right of the line. The
  lead is 5.1 points, with an interval from +3.0 to +7.3.
- **Novelty monitor: not confirmed.** The mean is about where it was, 2.7 points, but the dots
  spread over both sides of the line. The interval runs from -1.5 to +6.9. That does not show the
  lead is absent. It shows that five seeds are too few to tell.

The new seeds also made one earlier finding weaker. The failure monitor's lead over random time
was 2.6 points at 8,000 expert steps, and this time the interval includes zero (-0.3 to +6.3).

### 15. What the study does and does not show

It shows, for one task in simulation:

- A monitor that fires when the policy is about to fail does choose useful attempts.
- Recording only from the moment it fires wastes that choice. The data is then worth no more
  than whole attempts in a plain mix of looks.
- Recording the chosen attempts from the beginning is worth more than the plain mix. This held
  again in five new seeds.

It does not show:

- **That this holds on a real robot.** Everything is simulated. The added method also needs the
  scene put back exactly as it was, which a simulator does for free and a real robot cannot do.
- **That it holds for other tasks or other monitors.** There is one of each.
- **Whether the novelty monitor beats whole attempts.** Its mean is higher in both sets of five
  seeds, and the check on new seeds did not confirm it.
- **Which part of the beginning matters.**
- **That the missing beginning is the whole reason.** Over the ten seeds, 31 of 615 failure monitor
  takeovers ended without success, and those recordings, 9 percent of the expert steps, stayed in
  the training data. No attempt recorded from the start failed.

---

## Glossary

| Word on this page | Word in the field |
|---|---|
| attempt | episode, rollout |
| step | control step, timestep |
| what is seen | observation |
| what is decided, a movement | action |
| hand | end effector, gripper |
| policy | policy (a visuomotor policy when it works from pictures) |
| expert attempts | demonstrations |
| learning by copying | imitation learning, behaviour cloning |
| adjustable numbers | weights, parameters |
| removing noise to get a plan | diffusion policy, denoising |
| plan of 16 movements | action chunk |
| look | visual appearance, visual domain |
| unfamiliar look | out-of-distribution input, distribution shift |
| errors feeding each other | compounding error, covariate shift |
| the expert takes over | intervention |
| collecting where the policy goes | DAgger, interactive imitation learning |
| monitor | runtime monitor, out-of-distribution detector |
| teacher and student networks | random network distillation: target and predictor |
| the policy's summary of the pictures | features, embedding |
| the monitor fires on a good attempt | false alarm, false positive |
| setting the threshold | calibration |
| budget in expert steps | supervision budget, sample budget |
| policy with no new data | baseline |
| repetition of the study | seed |
| the interval | bootstrap confidence interval |
| no difference measured | not statistically distinguishable |
