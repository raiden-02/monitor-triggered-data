# Results

> **This study is still in progress.** A new ten-seed run with updated settings and fresh tests is
> under way. Its results will replace the ones on this page, so treat these as provisional.

This page first reports the full study named in [the protocol](protocol.md), section 5: seeds 1 to
5, at both budgets. The pilot seed is not part of it. Five more seeds were then run to test two
leads seen in the first five. They have [their own section](#the-confirming-run-seeds-6-to-10),
and unless a sentence names them, the numbers on this page are those of seeds 1 to 5.

Words used below, all defined in the protocol: a **policy** turns camera pictures into hand
movements. A **look** is how the scene is drawn. The **monitor** scores how unfamiliar a picture
is and fires above a threshold. An **expert step** is one hand movement chosen by the expert.
A **seed** is one full repetition of the study with its own first policy.

## What was run

The task is the one the protocol names first, putting a can in a bin (robosuite's
`PickPlaceCan`). One policy training took about 22 minutes, well under the protocol's limit of
2 hours for this task.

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

The last column of the figure is a method added after the first result. It is reported in
[its own section](#one-method-added-after-the-first-result) and is not part of the planned
comparisons. Five new seeds later [confirmed its lead over whole
attempts](#the-confirming-run-seeds-6-to-10).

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

## One method added after the first result

The planned result left a question open. The failure monitor recorded the most expert steps in
surface looks, and its policy improved little there. Its expert steps begin where the monitor
fired, so its data holds no expert steps for the first part of those attempts. Either the
monitor picks attempts that are not worth more than others, or it picks useful attempts and the
data kept from them is missing the part that matters.

**"Failure monitor, from the start"** separates the two. The policy starts the attempt and the
failure monitor watches it, as before. When the monitor fires, the policy's attempt is thrown
away, the scene is set back to the same starting condition, and the expert performs the whole
attempt from the first step. Budget, sequence of starting conditions, continued training and
test are the same as for the planned methods. The protocol describes it in the section of the
same name, written before the method was run on any seed.

It was designed after seeing seeds 1 to 3 of the planned methods. Its comparisons are therefore
kept apart from the planned ones.

Unfamiliar test attempts passed, of 200, for seeds 1, 2, 3, 4, 5:

| Policy | 4,000 expert steps | 8,000 expert steps |
|---|---|---|
| Whole attempts | 125, 127, 127, 115, 127 | 130, 125, 132, 124, 138 |
| Failure monitor | 131, 126, 133, 131, 128 | 129, 124, 131, 139, 127 |
| Failure monitor, from the start | 126, 129, 134, 128, 138 | 137, 129, 142, 137, 147 |

| Comparison | Budget | Difference | Interval | Verdict | Seeds 1, 2, 3, 4, 5 |
|---|---|---|---|---|---|
| From the start minus Whole attempts | 4,000 | +3.4 | +0.9 to +6.0 | higher | +0.5, +1.0, +3.5, +6.5, +5.5 |
| | 8,000 | +4.3 | +2.2 to +6.5 | higher | +3.5, +2.0, +5.0, +6.5, +4.5 |
| From the start minus Failure monitor | 4,000 | +0.6 | -2.2 to +3.6 | no difference measured | -2.5, +1.5, +0.5, -1.5, +5.0 |
| | 8,000 | +4.2 | +0.6 to +8.1 | higher (see below) | +4.0, +2.5, +5.5, -1.0, +10.0 |

What the table says:

1. **Attempts chosen by the failure monitor and recorded whole beat the plain mix of whole
   attempts.** The difference is positive in all five seeds at both budgets, and the interval
   with shared test attempts agrees (+0.5 to +6.5 at 4,000, +1.6 to +7.2 at 8,000). Seeds 4
   and 5 had not been run when the method was designed. They show the largest differences at
   4,000 and differences of +6.5 and +4.5 at 8,000.
2. **Recording the start of the chosen attempts helps at 8,000 expert steps, and this is less
   firm.** The planned interval is above zero. The interval with shared test attempts is -0.1
   to +8.9, "no difference measured". At 4,000 no difference was measured.

In the protocol's reading this is the first outcome: the monitor's choice of attempts is worth
more once the attempts are whole.

The gain is in the looks the monitor sends the data to. Test attempts passed over the five seeds
at 8,000 expert steps, of 200 per kind of look:

| Policy | Lighting | Surfaces | Camera | Sensor | Several at once |
|---|---|---|---|---|---|
| Whole attempts | 190 | 34 | 176 | 186 | 63 |
| Failure monitor | 189 | 17 | 185 | 193 | 66 |
| Failure monitor, from the start | 192 | 59 | 178 | 187 | 76 |

Both failure monitor methods recorded about the same number of expert steps in surface looks
over the five seeds (17,052 from the start, 17,742 from the firing step). From the start, the
policy passed 59 of 200 surface test attempts. From the firing step, it passed 17.

Expert steps over the five seeds at 8,000 per seed: 560 in the training look, 5,210 lighting,
17,052 surfaces, 2,090 camera, 1,148 sensor, 13,940 several at once. The method started 147,
153, 162, 150 and 171 attempts and recorded 61, 59, 61, 61 and 61 of them. The monitor fired at
a median step of 38, 38, 53, 18 and 44. The expert finished the task in all 303 recorded
attempts. Where "Whole attempts" recorded the same starting condition (115 attempts), the
expert's attempt had the same length and outcome.

In the training look the method equals whole attempts (972 against 970 of 1,000). It is below
the failure monitor there by 1.1 points at 8,000 and 1.3 points at 4,000.

Limits of this added result:

- The method needs the scene set back to the same starting condition. A simulator does that
  exactly and for free. A real robot cannot, and the cost of the reset and of the thrown-away
  attempt is not counted in the budget.
- It was not compared with the novelty monitor by plan. The counts at 8,000 are 692 against 679
  of 1,000, and no interval is given.
- It shows that whole attempts in the chosen looks help where the same number of steps from the
  firing step do not. It does not show which part of the start of an attempt matters.

## The confirming run: seeds 6 to 10

Two leads over whole attempts were seen in seeds 1 to 5 and rested on less than the planned
comparisons do. "Failure monitor, from the start" was designed after part of those seeds had been
seen. The novelty monitor's interval sat at the edge of zero. So five new seeds were run, and how
their result would be read was fixed before any of them ran (the protocol's section "A confirming
run, planned before it is run").

**The lead of "Failure monitor, from the start" is confirmed. The lead of the novelty monitor is
not confirmed.**

![Lead over whole attempts in seeds 1 to 5 and in seeds 6 to 10](figures/confirming_run.png)

Each dot is one seed. The black tick is the mean, the thick line the planned interval, and the
thin line the interval in which all seeds share one draw of test attempts. A lead is confirmed
when both lines of the lower row lie right of zero.

Unfamiliar test attempts passed at 8,000 expert steps, of 200 per seed:

| Policy | Seeds 1, 2, 3, 4, 5 | Share | Seeds 6, 7, 8, 9, 10 | Share |
|---|---|---|---|---|
| No new data | 106, 100, 113, 102, 103 | 52.4% | 108, 104, 108, 107, 103 | 53.0% |
| Whole attempts | 130, 125, 132, 124, 138 | 64.9% | 134, 139, 133, 130, 123 | 65.9% |
| Novelty monitor | 134, 138, 137, 135, 135 | 67.9% | 136, 131, 143, 134, 142 | 68.6% |
| Failure monitor, from the start | 137, 129, 142, 137, 147 | 69.2% | 145, 144, 142, 141, 138 | 71.0% |

The two confirming comparisons, on seeds 6 to 10 alone, in percentage points:

| Comparison | Difference | Planned interval | Interval with shared attempts | Seeds 6, 7, 8, 9, 10 | Reading |
|---|---|---|---|---|---|
| From the start minus Whole attempts | +5.1 | +3.0 to +7.3 | +2.3 to +8.1 | +5.5, +2.5, +4.5, +5.5, +7.5 | confirmed |
| Novelty monitor minus Whole attempts | +2.7 | -1.5 to +6.9 | -2.1 to +7.6 | +1.0, -4.0, +5.0, +2.0, +9.5 | not confirmed |

- **From the start** is ahead of whole attempts in every new seed. With seeds 1 to 5 that makes
  ten of ten. The new difference is not smaller than the first one (+4.3), so the first lead was
  not a product of the seeds the method was designed on.
- **The novelty monitor's** lead seen in seeds 1 to 5 (+3.0) was not confirmed. The new mean is
  almost the same (+2.7), but the seeds disagree by up to 13.5 points, so five of them cannot
  tell it from zero. This does not show that the lead is absent. The protocol gave a true lead
  of the size seen in seeds 1 to 5 about 32 chances in 100 of being confirmed.
- No correction was made for there being two comparisons. Each is read alone.

### The other comparisons on the new seeds

These are descriptions. The result of the planned comparisons stays the one from seeds 1 to 5.
"Pooled" is seeds 1 to 10 together. It mixes the seeds that suggested the leads with the seeds
that tested them, and it mixes two computers.

| Comparison | Budget | Seeds 1 to 5 | Seeds 6 to 10 | Pooled |
|---|---|---|---|---|
| Failure monitor minus Whole attempts | 4,000 | +2.8 (-0.1 to +6.1) | -0.8 (-2.8 to +1.0) | +1.0 (-1.0 to +3.3) |
| | 8,000 | +0.1 (-3.8 to +4.3) | -0.3 (-4.8 to +4.5) | -0.1 (-3.2 to +3.1) |
| Failure monitor minus Random time | 4,000 | +5.8 (+2.7 to +9.1) | +1.1 (-0.8 to +3.1) | +3.5 (+1.3 to +6.0) |
| | 8,000 | +3.7 (+1.3 to +6.3) | +2.6 (-0.3 to +6.3) | +3.2 (+1.1 to +5.4) |
| Novelty monitor minus Whole attempts | 4,000 | +3.1 (+0.3 to +6.3) * | +2.6 (+1.0 to +4.2) | +2.9 (+1.3 to +4.7) |
| | 8,000 | +3.0 (-0.1 to +5.9) | +2.7 (-1.5 to +6.9) | +2.9 (+0.2 to +5.5) * |
| Failure monitor minus Novelty monitor | 4,000 | -0.3 (-3.1 to +2.2) | -3.4 (-5.4 to -1.7) | -1.9 (-3.7 to +0.1) |
| | 8,000 | -2.9 (-5.7 to +0.2) | -3.0 (-5.6 to -0.7) | -3.0 (-4.9 to -1.0) |
| From the start minus Whole attempts | 4,000 | +3.4 (+0.9 to +6.0) | +3.4 (+1.5 to +5.4) | +3.4 (+1.8 to +5.1) |
| | 8,000 | +4.3 (+2.2 to +6.5) | +5.1 (+3.0 to +7.3) | +4.7 (+3.2 to +6.2) |
| From the start minus Failure monitor | 4,000 | +0.6 (-2.2 to +3.6) | +4.2 (+1.6 to +6.8) | +2.4 (+0.2 to +4.7) * |
| | 8,000 | +4.2 (+0.6 to +8.1) * | +5.4 (+1.6 to +9.0) | +4.8 (+2.2 to +7.6) |

The brackets hold the planned interval. A star marks a difference whose interval with shared test
attempts reaches zero although the planned one does not.

The same differences in each new seed:

| Comparison | 4,000, seeds 6, 7, 8, 9, 10 | 8,000, seeds 6, 7, 8, 9, 10 |
|---|---|---|
| Failure monitor minus Whole attempts | -1.5, -0.5, -3.0, +0.5, +0.5 | -3.5, -6.5, -1.5, +2.0, +8.0 |
| Failure monitor minus Random time | +3.5, -1.0, +2.0, +2.0, -1.0 | +9.0, +1.0, -0.5, 0.0, +3.5 |
| Novelty monitor minus Whole attempts | +3.0, +1.5, +2.5, +3.5, +2.5 | +1.0, -4.0, +5.0, +2.0, +9.5 |
| Failure monitor minus Novelty monitor | -4.5, -2.0, -5.5, -3.0, -2.0 | -4.5, -2.5, -6.5, 0.0, -1.5 |
| From the start minus Whole attempts | +4.5, +5.5, +3.0, +1.5, +2.5 | +5.5, +2.5, +4.5, +5.5, +7.5 |
| From the start minus Failure monitor | +6.0, +6.0, +6.0, +1.0, +2.0 | +9.0, +9.0, +6.0, +3.5, -0.5 |

What the new seeds add:

1. **Failure monitor equals whole attempts, again.** The mean is within one point of zero at both
   budgets.
2. **The lead of the failure monitor over random time is smaller in the new seeds, and there its
   interval includes zero** at both budgets. At 8,000 expert steps most of it comes from seed 6.
   In seeds 1 to 5 the lead was clear, and pooled it is about 3 points with an interval above
   zero. Whether the true lead is smaller than seeds 1 to 5 showed was not tested.
3. **Recording the start of the chosen attempts helps, and this is firmer than before.** In the
   new seeds both intervals lie above zero at both budgets. At 8,000 the one with shared test
   attempts is +0.9 to +10.3, and at 4,000 it is +0.9 to +7.9.
4. **The difference is in the surface looks again.** At 8,000 expert steps the two failure
   monitor methods recorded about the same number of expert steps there (16,158 from the start,
   17,082 from the firing step). From the start, the policy passed 60 of 200 surface test
   attempts. From the firing step, it passed 10. Whole attempts passed 31.

### How the confirming run was run

All five seeds ran on one rented cloud computer with an NVIDIA L4, as the protocol says. The
provider stopped that computer once, just after the last test of seed 10 had begun: the policy
"Failure monitor, from the start" at 8,000 expert steps. A test writes its result only when it
ends, so no part of a result existed. The test was run again from its start on the same computer.
No other stage was interrupted or failed. No report on the new seeds was run until every stage
had finished.

## What is not established

- **That any of the ideas is new.** They were published before. [Prior work](prior_work.md) says
  where.
- **Whether the novelty monitor is better than whole attempts.** Its mean is about 3 points
  higher in both sets of five seeds, and the confirming run did not confirm it.
- **How much the failure monitor gains over random time.** It was clear in seeds 1 to 5 and
  smaller in seeds 6 to 10.
- **Why random time falls below whole attempts** has not been tested either.
- **Why the failure monitor does worse than "Failure monitor, from the start".** The missing start
  of the attempts is one possible reason. Failed takeovers are another. At 8,000 expert steps over the
  ten seeds, 31 of 615 failure monitor takeovers ended without success. Their recordings, 6,929 of
  80,000 expert steps, stayed in the training data. For random time it was 38 of 731 takeovers and
  9,569 steps. No attempt recorded from the start failed. A run without the failed recordings would
  be needed to tell the two reasons apart.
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

The first command takes about 19 hours on one RTX 4080 SUPER and writes about 41 GB. The
confirming run is the same three steps with `--study-seeds 6 7 8 9 10`, except that its figure
comes from `scripts/plot_confirmation.py`. The pooled numbers come from the report commands with
all ten seeds. Every number on this page is printed by the report commands or stored in the .json
files they write, except the chance of being confirmed, which `scripts/confirmation_chance.py`
prints.
