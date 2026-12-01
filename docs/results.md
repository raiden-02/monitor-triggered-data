# First result: study seeds 1 to 3

This is the first result named in [the protocol](protocol.md), section 5: three of the five
planned seeds, at both budgets. The pilot seed is not part of it.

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

Unfamiliar test attempts passed, of 200, for seeds 1, 2, 3:

| Policy | 4,000 expert steps | 8,000 expert steps |
|---|---|---|
| No new data | 106, 100, 113 | 106, 100, 113 |
| Whole attempts | 125, 127, 127 | 130, 125, 132 |
| Novelty monitor | 125, 135, 131 | 134, 138, 137 |
| Failure monitor | 131, 126, 133 | 129, 124, 131 |
| Random time | 120, 104, 130 | 118, 110, 129 |

Differences in success rate on unfamiliar looks, in percentage points, with the 95 percent
interval of the protocol and the difference in each seed:

| Comparison | Budget | Difference | Interval | Verdict | Seeds 1, 2, 3 |
|---|---|---|---|---|---|
| Failure monitor minus Whole attempts (main) | 4,000 | +1.8 | -1.2 to +4.5 | no difference measured | +3.0, -0.5, +3.0 |
| | 8,000 | -0.5 | -2.8 to +1.8 | no difference measured | -0.5, -0.5, -0.5 |
| Failure monitor minus Random time (main) | 4,000 | +6.0 | +1.3 to +11.2 | higher | +5.5, +11.0, +1.5 |
| | 8,000 | +4.5 | +1.0 to +8.0 | higher | +5.5, +7.0, +1.0 |
| Novelty monitor minus Whole attempts | 4,000 | +2.0 | -0.7 to +4.8 | no difference measured | 0.0, +4.0, +2.0 |
| | 8,000 | +3.7 | +0.5 to +7.0 | higher (see the check below) | +2.0, +6.5, +2.5 |
| Failure monitor minus Novelty monitor | 4,000 | -0.2 | -4.3 to +3.5 | no difference measured | +3.0, -4.5, +1.0 |
| | 8,000 | -4.2 | -7.3 to -1.3 | lower | -2.5, -7.0, -3.0 |

What the table says:

1. **Failure monitor equals whole attempts.** At both budgets the interval includes zero. At
   8,000 expert steps the failure monitor's policy passed one attempt fewer in every seed.
2. **Failure monitor beats random time.** The control took over in the same share of attempts
   and at the same kind of step, but chose both at random. Its policy passed fewer attempts in
   all three seeds at both budgets. So the monitor's choice of attempts and moments does carry
   information. It makes data recorded from the middle of an attempt as good as whole attempts,
   not better.
3. **The novelty monitor is ahead at 8,000 expert steps.** It is above whole attempts and above
   the failure monitor in all three seeds. These are the secondary comparisons, so they are
   read as descriptions.

The protocol, section 8, listed four possible outcomes. This one is not among them: the failure
monitor is equal to whole attempts and above random time, because random time fell below whole
attempts (118, 110, 129 against 130, 125, 132 at 8,000 expert steps). That last comparison was
not planned, so no interval is given for it.

No method lowered success in the training look. Of 600 training-look attempts at 8,000 expert
steps: 574 with no new data, 579 whole attempts, 591 novelty monitor, 587 failure monitor, 581
random time.

### A check on the intervals

The planned bootstrap draws test attempts separately for each seed. The 200 test attempts are
the same for every seed, so a second interval was computed in which one draw of attempts is used
for all seeds. It is a little wider. One verdict changes: novelty monitor minus whole attempts
at 8,000 becomes -0.2 to +7.7, "no difference measured". The two main comparisons and failure
monitor minus novelty monitor keep their verdicts. With three seeds either interval is too
narrow when seeds disagree, which is why the last column lists every seed.

## Where the gains are, by kind of look

![Share of test attempts passed, per kind of look, at 8,000 expert steps](figures/success_by_look.png)

Test attempts passed over the three seeds at 8,000 expert steps, of 120 per kind of look:

| Policy | Lighting | Surfaces | Camera | Sensor | Several at once |
|---|---|---|---|---|---|
| No new data | 76 | 6 | 105 | 113 | 19 |
| Whole attempts | 112 | 19 | 106 | 112 | 38 |
| Novelty monitor | 116 | 20 | 118 | 113 | 42 |
| Failure monitor | 111 | 7 | 113 | 115 | 38 |
| Random time | 96 | 5 | 108 | 116 | 32 |

- Lighting looks are fixed by whole attempts and by both monitor methods, and only partly by
  random time.
- Sensor looks were already near the top with no new data.
- Surface looks stay hard for every method. Whole attempts and the novelty monitor move them
  from 6 to about 20 of 120. The failure monitor and random time do not move them.
- Camera looks improve under the two monitor methods and not under whole attempts.

## Where each method spent its expert steps

Expert steps over the three seeds at 8,000 per seed (24,000 per method):

| Method | Training look | Lighting | Surfaces | Camera | Sensor | Several at once |
|---|---|---|---|---|---|---|
| Whole attempts | 4,110 | 3,906 | 3,988 | 3,966 | 4,079 | 3,951 |
| Novelty monitor | 678 | 3,843 | 7,848 | 2,709 | 1,575 | 7,347 |
| Failure monitor | 288 | 2,335 | 10,537 | 836 | 793 | 9,211 |
| Random time | 3,086 | 2,438 | 6,222 | 3,515 | 2,840 | 5,899 |

The failure monitor put 82 percent of its expert steps into the two kinds of look the policy
fails in most (surfaces, and several changes at once). In surface looks that bought nothing:

![Expert steps in surface looks against surface test attempts passed](figures/surface_steps.png)

The failure monitor recorded the most expert steps in surface looks of any method (10,537 over
the three seeds at 8,000) and its policy passed 7 of 120 surface test attempts, against 6 with
no new data. Whole attempts recorded 3,988 steps there and passed 19.

When the expert took over (step of the attempt, median for seeds 1, 2, 3 at 8,000 expert steps;
one attempt lasts at most 400 steps):

| Method | Median takeover step | Attempts started to spend the budget |
|---|---|---|
| Whole attempts | 0, 0, 0 | 61, 61, 61 |
| Novelty monitor | 18, 18, 18 | 129, 123, 132 |
| Failure monitor | 37.5, 38, 52 | 162, 153, 153 |
| Random time | 36, 39, 52 | 203, 155, 214 |

The monitor is not consulted during the first 16 steps and needs 3 steps above the threshold,
so step 18 is the earliest possible takeover. The novelty monitor took over there in most
attempts in unfamiliar looks. Its data is therefore close to whole attempts in unfamiliar looks
with the first 18 steps missing.

The expert finished the task after almost every takeover: 177 of 182 attempts after a failure
monitor takeover, 198 of 209 after a random-time takeover and all 202 after a novelty monitor
takeover.

How well the failure threshold separated attempts when it was set (100 attempts with known
outcome per seed): it fired in all 39 failed attempts in every seed, and in 1, 4 and 2 of the 61
attempts that succeeded.

## What is not established

- **Three seeds.** The full study has five. The verdicts above can change.
- **Why the failure monitor's surface data did not help** has not been tested. One reading is
  that its data begins after the policy has already gone wrong, so it holds no expert steps for
  the first part of an attempt in those looks, where whole attempts and the novelty monitor do.
  The takeover steps fit this reading. They do not prove it.
- **Why random time falls below whole attempts** has not been tested either.
- **The failure threshold needs 100 attempts with known outcome** that no other method uses.
- **One task, one monitor, one simulator.** The protocol lists the extensions that would test
  each of these.
- **Training is not repeatable bit for bit** on the GPU. Rerunning a seed gives nearby numbers,
  not identical ones.

## Reproducing

```
uv run python scripts/run_study.py --study-seeds 1 2 3 --budgets 4000 8000
uv run python scripts/report_seed.py --study-seeds 1 2 3 --budget 4000
uv run python scripts/report_seed.py --study-seeds 1 2 3 --budget 8000
uv run python scripts/plot_result.py --study-seeds 1 2 3 --budgets 4000 8000
```

The first command takes about 9 hours on one RTX 4080 SUPER and writes about 21 GB. Every number
on this page is printed by the two report commands or stored in the .json files they write.
