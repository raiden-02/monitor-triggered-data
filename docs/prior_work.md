# Prior work: what was known, and what this study adds

The ideas in this study are not new. Letting a robot ask for help when it is unsure, checking
that against random moments, and having the expert redo a failed attempt from its start were all
published before. This study is a controlled comparison of them in one setting. This page says
which paper did what.

Words used below:

- A **policy** turns camera pictures into hand movements. An **expert** shows it how.
- An **expert step** is one hand movement chosen by the expert.
- A **whole attempt** is recorded by the expert from the first step.
- A **takeover** is the expert taking control from the running policy. In this study the expert
  then finishes the attempt. In some of the papers control goes back to the policy.
- A **monitor** is a program that scores how unfamiliar the situation is and fires above a
  threshold.
- The **look** is how the scene is drawn: lighting, surfaces, camera position,
  and camera sensor effects such as noise and blur.

This study planned four ways of recording the same number of expert steps. **Whole attempts** is
the first. **Novelty monitor** and **Failure monitor** are takeovers when the monitor fires, at a
lower and at a higher threshold. **Random time** is the control for "Failure monitor": it takes
over in the same share of attempts, with the attempts and the moments picked at random. A fifth,
**Failure monitor, from the start**, was added after the first result: when the monitor fires, the
attempt is thrown away and the expert redoes it from its first step. The
[walkthrough](walkthrough.md) explains each from the ground up.

## The overlap at a glance

Each column is one ingredient of this study. A dot means the paper has it. A dash means it was
not found in the paper.

| | A program decides when the expert takes over | Compared with takeovers at random moments | Takeovers compared with whole attempts at an equal amount of | The expert redoes the attempt from the same start | The look of the scene changes |
|---|:---:|:---:|:---:|:---:|:---:|
| SAFARI [1] | ● | ● | demonstrations | – | – |
| ThriftyDAgger [2] | ● | – | expert steps, roughly, in simulation | – | – |
| Diff-DAgger [3] | ● | – | demonstrations | – | – |
| RND-DAgger [4] | ● | – | – | – | – |
| TimelyDAgger [5] | ● | – | expert steps | – | which object, not the scene |
| RoboCopilot [6] | in simulation | – | demonstrations | – | – |
| RaC [7] | – | – | recorded steps | – | – |
| Mulligan [8] | – | – | attempts, in part | ● | – |
| Factored Scaling Curves [9] | – | – | – | – | ● |
| **This study** | ● | ● | expert steps | ● | ● |

## The two closest papers

**SAFARI [1] asked the main question of this study in 2020.** The robot follows its policy and
stops when its uncertainty passes a threshold, and then asks the expert for a demonstration. That
is compared with the same number of demonstrations recorded beforehand, and with stopping at a
random step. The random control has the same purpose as "Random time" here: to separate the value
of choosing the moment from the value of starting where the policy went. In three simulated tasks
the chosen moments beat the random ones in 63 to 80 percent of the repetitions, and the
demonstrations recorded beforehand in 75 to 88 percent. Here the failure monitor beat random
moments too, but it only equalled whole attempts. SAFARI counts demonstrations, and this study
counts expert steps, so the two results cannot be compared directly. SAFARI does not change how
the scene looks.

**Mulligan [8] contains the idea behind "Failure monitor, from the start".** It begins some of its
new attempts where the policy failed before. After correcting an attempt, the operator can set
the scene back to the same starting condition and demonstrate the whole task. With these whole
demonstrations, success on one real task was 38 percent after the first round against 14 percent
without them, and 47 against 48 percent after the second. So they helped early, and the gap
closed. On real robots the full method beat starting conditions drawn at random. The choice of
starting conditions alone was compared in simulation.

Three things differ here:

- In Mulligan a person decides to redo an attempt. Here a monitor decides, while the policy runs.
- Mulligan keeps the correction and the whole demonstration, at an equal number of attempts.
  Here only the whole attempt is kept, at an equal number of expert steps.
- Mulligan studies where the objects start. This study varies how the scene looks. The can's
  position varies here too, but it is not what is studied.

## The other parts, and where they come from

- **The monitor.** This study's monitor learns to imitate a fixed random network on familiar
  pictures, and its error grows on unfamiliar ones (random network distillation). RND-DAgger [4]
  uses the same signal to decide when the expert takes over, on state measurements instead of
  pictures. FIPER [10] uses it on the policy's own picture features, as this study does, together
  with how undecided the policy's actions are, to predict failures. It records no expert data.
- **Takeovers for this kind of policy.** The policy here is a diffusion policy, which produces
  movements by removing noise. Diff-DAgger [3] calls the expert when such a policy's training
  error on its own movement is unusually high.
- **The moment matters.** TimelyDAgger [5] tested six fixed takeover steps at an equal number of
  expert steps. On one simulated task success was 42 percent with takeover at once and 78
  percent with takeover at step 80.
- **Takeovers against whole demonstrations.** The papers disagree, and the trigger matters.
  RoboCopilot [6] and RaC [7] report that takeover data is worth more at an equal amount, with a
  person deciding when to take over on the real robots. In TimelyDAgger [5] whole
  demonstrations beat takeovers triggered by failure in 12 of 15 settings, and its own
  better-timed takeovers beat whole demonstrations in all 15. Here takeovers by the failure
  monitor equalled whole attempts.
- **Choosing which looks to record.** Factored Scaling Curves [9] measures how fast a policy
  improves with data for each change of the scene, such as lighting, table texture and camera
  position, and collects where it improves fastest. Predictive Red Teaming [11] predicts which
  changes will hurt a policy most and collects data there.

## What this study adds

No paper found in the search combines these four in one experiment:

1. The situations differ in how the scene looks.
2. Every method gets the same number of expert steps.
3. A control takes over in the same share of attempts, at random.
4. The same monitor chooses the attempts in two methods, and only what the expert records
   differs: everything after the takeover, or the whole attempt from the same start.

The fourth gives the observation that stands out most. In looks with changed table, bin and
object surfaces, "Failure monitor, from the start" recorded 17,052 expert steps and "Failure
monitor" 17,742, summed over the five repetitions of the study at 8,000 expert steps each. The
first one's policies passed 59 of 200 tests in such looks, and the second one's passed 17.

This observation has limits. The method was added after the first result, so this is not a
planned comparison. Over all unfamiliar looks its lead over "Failure monitor" is 4.2 points at
8,000 expert steps, and the wider of the two intervals reaches just below zero (-0.1 to +8.9). At
4,000 no difference was measured. Five new seeds showed the same pattern in looks with changed
surfaces (60 of 200 tests against 10) and a lead of 5.4 points over all unfamiliar looks, with
both intervals above zero (+1.6 to +9.0 and +0.9 to +10.3). It comes from one task in one
simulator.
The results page gives every number, for [the first five
seeds](results.md#one-method-added-after-the-first-result) and for [the five new
ones](results.md#the-confirming-run-seeds-6-to-10).

The search was made in December 2026, after the study was designed and its five repetitions
(seeds 1 to 5) were run. It covered papers found by web search, and some were read in their main
text without every appendix. A paper that does the same may exist.

## References

1. N. Di Palo and E. Johns. SAFARI: Safe and Active Robot Imitation Learning with Imagination.
   arXiv:2011.09586, 2020.
2. R. Hoque, A. Balakrishna, E. Novoseller, A. Wilcox, D. S. Brown and K. Goldberg. ThriftyDAgger:
   Budget-Aware Novelty and Risk Gating for Interactive Imitation Learning. CoRL, 2021.
   arXiv:2109.08273.
3. S.-W. Lee, X. Kang and Y.-L. Kuo. Diff-DAgger: Uncertainty Estimation with Diffusion Policy for
   Robotic Manipulation. ICRA, 2025. arXiv:2410.14868.
4. E. Biré, A. Kobanda, L. Denoyer and R. Portelas. Efficient Active Imitation Learning with
   Random Network Distillation. ICLR, 2025. arXiv:2411.01894.
5. Z. Zhao, P. Li and others. TimelyDAgger: Timing-Aware Expert Querying for VLA Policy
   Improvement. arXiv:2609.33157, 2026.
6. P. Wu and others. RoboCopilot: Human-in-the-loop Interactive Imitation Learning for Robot
   Manipulation. arXiv:2503.07771, 2025.
7. Z. Hu and others. RaC: Robot Learning for Long-Horizon Tasks by Scaling Recovery and
   Correction. arXiv:2509.07953, 2025.
8. L. Ankile, P. Dong, R. Bhowmik, A. Muppidi, D. D. Yuan, S. Song and C. Finn. Mulligan:
   Performance-Guided Data Collection for Efficient On-Robot Learning. arXiv:2610.05882, 2026.
9. L. Zha and others. Guiding Data Collection via Factored Scaling Curves. arXiv:2505.07728, 2025.
10. R. Römer, A. Kobras, L. Worbis and A. P. Schoellig. Failure Prediction at Runtime for
    Generative Robot Policies. NeurIPS, 2025. arXiv:2510.09459.
11. A. Majumdar and others. Predictive Red Teaming: Breaking Policies Without Breaking Robots.
    arXiv:2502.06575, 2025.

The methods this study is built from (Diffusion Policy, random network distillation, DAgger,
HG-DAgger) and its simulator are listed in the [README](../README.md#references).
