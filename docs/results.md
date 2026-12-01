# Result of the full study: seeds 1 to 5

This is the full study named in [the protocol](protocol.md), section 5: five seeds, at both
budgets. The pilot seed is not part of it.

Words used below, all defined in the protocol: a **policy** turns camera pictures into hand
movements. A **look** is how the scene is drawn. The **monitor** scores how unfamiliar a picture
is and fires above a threshold. An **expert step** is one hand movement chosen by the expert.
A **seed** is one full repetition of the study with its own first policy.

## What was run

For each seed: a first policy was trained on expert attempts in the training look. Each of the
four collection methods then recorded the same number of expert steps (4,000, and again 8,000).
The first policy was trained further on each method's data, and once more with no new data.
Every resulting policy ran the same 400 test attempts: 200 in the training look and 200 in
unfamiliar looks (40 per kind).

## The answer to the study question

> Does expert data recorded after the monitor fires improve the policy more than the same amount
> of expert data recorded at other times?

**Not more than whole attempts. More than random moments.**

![Successes on the unfamiliar test attempts](figures/unfamiliar_success.png)

Unfamiliar test attempts passed, of 200, for seeds 1, 2, 3, 4, 5:

| Policy | 4,000 expert steps | 8,000 expert steps |
|---|---|---|
| No new data | 106, 100, 113, 102, 103 | 106, 100, 113, 102, 103 |
| Whole attempts | 125, 127, 127, 115, 127 | 130, 125, 132, 124, 138 |
| Novelty monitor | 125, 135, 131, 131, 130 | 134, 138, 137, 135, 135 |
| Failure monitor | 131, 126, 133, 131, 128 | 129, 124, 131, 139, 127 |
| Random time | 120, 104, 130, 121, 116 | 118, 110, 129, 132, 124 |

Differences in success rate on unfamiliar looks, in percentage points, with the 95 percent
interval of the protocol and the difference in each seed:

| Comparison | Budget | Difference | Interval | Verdict | Seeds 1, 2, 3, 4, 5 |
|---|---|---|---|---|---|
| Failure monitor minus Whole attempts (main) | 4,000 | +2.8 | -0.1 to +6.1 | no difference measured | +3.0, -0.5, +3.0, +8.0, +0.5 |
| | 8,000 | +0.1 | -3.8 to +4.3 | no difference measured | -0.5, -0.5, -0.5, +7.5, -5.5 |
| Failure monitor minus Random time (main) | 4,000 | +5.8 | +2.7 to +9.1 | higher | +5.5, +11.0, +1.5, +5.0, +6.0 |
| | 8,000 | +3.7 | +1.3 to +6.3 | higher | +5.5, +7.0, +1.0, +3.5, +1.5 |
| Novelty monitor minus Whole attempts | 4,000 | +3.1 | +0.3 to +6.3 | higher (see the check below) | 0.0, +4.0, +2.0, +8.0, +1.5 |
| | 8,000 | +3.0 | -0.1 to +5.9 | no difference measured | +2.0, +6.5, +2.5, +5.5, -1.5 |
| Failure monitor minus Novelty monitor | 4,000 | -0.3 | -3.1 to +2.2 | no difference measured | +3.0, -4.5, +1.0, 0.0, -1.0 |
| | 8,000 | -2.9 | -5.7 to +0.2 | no difference measured | -2.5, -7.0, -3.0, +2.0, -4.0 |

What the table says:

1. **Failure monitor equals whole attempts.** At both budgets the interval includes zero. At
   8,000 expert steps the mean difference is one tenth of a point, and the seeds disagree in
   both directions.
2. **Failure monitor beats random time.** The control took over in the same share of attempts
   and at the same kind of step, but chose both at random. Its policy passed fewer attempts in
   all five seeds at both budgets. So the monitor's choice of attempts and moments does carry
   information. It makes data recorded from the middle of an attempt as good as whole attempts,
   not better.
3. **The novelty monitor has the highest mean at both budgets, and its lead is not
   established.** At 8,000 expert steps it is 3.0 points above whole attempts in the mean and
   above it in four of five seeds. The interval reaches just below zero. These are the secondary
   comparisons, so they are read as descriptions.

The protocol, section 8, listed four possible outcomes. This one is not among them: the failure
monitor is equal to whole attempts and above random time, because random time fell below whole
attempts in four of five seeds (118, 110, 129, 132, 124 against 130, 125, 132, 124, 138 at
8,000 expert steps). That last comparison was not planned, so no interval is given for it.

No method lowered success in the training look. Of 1,000 training-look attempts at 8,000 expert
steps: 965 with no new data, 970 whole attempts, 986 novelty monitor, 983 failure monitor, 976
random time. Both monitor methods ended above whole attempts there (+1.6 and +1.3 points, both
intervals above zero).

### A check on the intervals

The planned bootstrap draws test attempts separately for each seed. The 200 test attempts are
the same for every seed, so a second interval was computed in which one draw of attempts is used
for all seeds. It is a little wider. One verdict changes: novelty monitor minus whole attempts
at 4,000 becomes -0.1 to +6.9, "no difference measured". Every other verdict in the table stays
the same. The last column lists every seed so that disagreement between seeds can be seen
directly.

### What changed from the first result

The first result (seeds 1 to 3) is the stage the protocol names before the full study. Two
secondary verdicts at 8,000 expert steps were different there: novelty monitor "higher" than
whole attempts, and failure monitor "lower" than the novelty monitor. With five seeds both are
"no difference measured". The two main comparisons kept their verdicts.

## Where the gains are, by kind of look

![Share of test attempts passed, per kind of look, at 8,000 expert steps](figures/success_by_look.png)

Test attempts passed over the five seeds at 8,000 expert steps, of 200 per kind of look:

| Policy | Lighting | Surfaces | Camera | Sensor | Several at once |
|---|---|---|---|---|---|
| No new data | 124 | 9 | 174 | 188 | 29 |
| Whole attempts | 190 | 34 | 176 | 186 | 63 |
| Novelty monitor | 196 | 31 | 192 | 190 | 70 |
| Failure monitor | 189 | 17 | 185 | 193 | 66 |
| Random time | 173 | 9 | 180 | 193 | 58 |

- Lighting looks are fixed by whole attempts and by both monitor methods, and only partly by
  random time.
- Sensor looks were already near the top with no new data.
- Surface looks stay hard for every method. Whole attempts and the novelty monitor move them
  from 9 to a little over 30 of 200. The failure monitor moves them to 17, and 9 of those 17
  come from one seed. Random time does not move them.
- Camera looks improve under the two monitor methods and not under whole attempts.

## Where each method spent its expert steps

Expert steps over the five seeds at 8,000 per seed (40,000 per method):

| Method | Training look | Lighting | Surfaces | Camera | Sensor | Several at once |
|---|---|---|---|---|---|---|
| Whole attempts | 6,815 | 6,673 | 6,578 | 6,615 | 6,767 | 6,552 |
| Novelty monitor | 944 | 6,461 | 12,634 | 4,776 | 3,572 | 11,613 |
| Failure monitor | 529 | 4,444 | 17,742 | 1,287 | 1,061 | 14,937 |
| Random time | 4,883 | 4,793 | 9,758 | 6,382 | 5,239 | 8,945 |

The failure monitor put 82 percent of its expert steps into the two kinds of look the policy
fails in most (surfaces, and several changes at once). In surface looks that bought little:

![Expert steps in surface looks against surface test attempts passed](figures/surface_steps.png)

The failure monitor recorded the most expert steps in surface looks of any method (17,742 over
the five seeds at 8,000) and its policy passed 17 of 200 surface test attempts, against 9 with
no new data. Whole attempts recorded 6,578 steps there and passed 34.

When the expert took over (step of the attempt, median for seeds 1, 2, 3, 4, 5 at 8,000 expert
steps. One attempt lasts at most 400 steps):

| Method | Median takeover step | Attempts started to spend the budget |
|---|---|---|
| Whole attempts | 0, 0, 0, 0, 0 | 61, 61, 61, 60, 62 |
| Novelty monitor | 18, 18, 18, 18, 18 | 129, 123, 132, 110, 129 |
| Failure monitor | 37.5, 38, 52, 18, 44 | 162, 153, 153, 171, 178 |
| Random time | 36, 39, 52, 22, 45.5 | 203, 155, 214, 173, 205 |

The monitor is not consulted during the first 16 steps and needs 3 steps above the threshold,
so step 18 is the earliest possible takeover. The novelty monitor took over there in most
attempts in unfamiliar looks. Its data is therefore close to whole attempts in unfamiliar looks
with the first 18 steps missing.

In seed 4 the failure monitor also took over at step 18 in the median. That is the one seed in
which its policy passed more surface test attempts (9 of 40) than whole attempts did (4 of 40),
and the one seed in which it was clearly ahead overall.

The expert finished the task after almost every takeover: 307 of 314 attempts after a failure
monitor takeover, 342 of 356 after a random-time takeover and all 349 after a novelty monitor
takeover.

How well the failure threshold separated attempts when it was set (100 attempts with known
outcome per seed): it fired in every failed attempt in every seed (39, 39, 39, 39 and 42), and
in 1, 4, 2, 4 and 3 of the attempts that succeeded (61, 61, 61, 61 and 58).

## What is not established

- **Whether the novelty monitor is better than whole attempts.** Its mean is higher at both
  budgets and the intervals sit at the edge of zero. Five seeds do not settle it.
- **Why the failure monitor's surface data helped so little** has not been tested. One reading
  is that its data begins after the policy has already gone wrong, so it holds no expert steps
  for the first part of an attempt in those looks, where whole attempts and the novelty monitor
  do. The takeover steps and seed 4 fit this reading. They do not prove it. The protocol
  describes one added method that tests it.
- **Why random time falls below whole attempts** has not been tested either.
- **The failure threshold needs 100 attempts with known outcome** that no other method uses.
- **One task, one monitor, one simulator.** The protocol lists the extensions that would test
  each of these.
- **Training is not repeatable bit for bit** on the GPU. Rerunning a seed gives nearby numbers,
  not identical ones.

## Reproducing

```
uv run python scripts/run_study.py --study-seeds 1 2 3 4 5 --budgets 4000 8000
uv run python scripts/report_seed.py --study-seeds 1 2 3 4 5 --budget 4000
uv run python scripts/report_seed.py --study-seeds 1 2 3 4 5 --budget 8000
uv run python scripts/plot_result.py --study-seeds 1 2 3 4 5 --budgets 4000 8000
```

The first command takes about 16 hours on one RTX 4080 SUPER and writes about 34 GB. Every
number on this page is printed by the two report commands or stored in the .json files they
write.
