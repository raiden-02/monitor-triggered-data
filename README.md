# monitor-triggered-data

A robot policy that learned from camera pictures fails when the room looks different from its
training data. A monitor can notice that the pictures are unfamiliar. This study asks one question:

**Is expert data recorded when the monitor fires worth more than the same amount of expert data
recorded at other times?**

Four ways of collecting expert data are compared at an equal number of expert steps, on a
simulated Franka Panda arm in MuJoCo. The full design is in [docs/protocol.md](docs/protocol.md).
The question was written down before any result existed. A pilot seed, left out of every reported
number, then shaped the methods, and they were fixed before the first reported seed.

> **This study is still in progress.** A new ten-seed run with updated settings and fresh tests is
> under way. Its results will replace the ones below, so treat these as provisional.

## Result

![Successes on the unfamiliar test attempts](docs/figures/unfamiliar_success.png)

Each dot is one seed, which is one full repetition of the study. The picture shows seeds 1 to 5.
Each policy ran the same 200 test attempts in unfamiliar looks.

- Data recorded after the failure monitor fired was worth the same as whole expert attempts.
- It was worth more than data recorded at random moments, so the monitor's choice does carry
  information. In five further seeds this lead was smaller and not clear of zero.
- The failure monitor put 82 percent of its expert steps into the looks the policy fails in
  most, and the policy still fails in one of them.
- A monitor that takes over earlier, at the first unfamiliar picture, has a lead of about 3
  points over whole attempts that is not established.
- One method was added after the first three seeds (last column): when the failure monitor
  fires, the expert records that attempt from its first step. Its policy passed 4.3 points more
  unfamiliar test attempts than whole attempts at 8,000 expert steps, and more in all five
  seeds. It relies on setting the scene back to the same starting condition, which a real robot
  cannot do exactly.

The last two leads were then tested on five new seeds, with the reading fixed before they ran:

![Lead over whole attempts in seeds 1 to 5 and in seeds 6 to 10](docs/figures/confirming_run.png)

- **Recording the chosen attempts from the start: confirmed.** 5.1 points ahead of whole
  attempts in the new seeds (interval +3.0 to +7.3), and ahead in every one of them.
- **The earlier monitor: not confirmed.** 2.7 points ahead (interval -1.5 to +6.9).

The study covers one task, one monitor and one simulator, with ten seeds. Its ideas were
published before, most closely in SAFARI (2020) and Mulligan (2026).
[docs/prior_work.md](docs/prior_work.md) says which paper did what and what this comparison adds.
[docs/results.md](docs/results.md) has every number, the checks on them and what is not
established.

## Where to start

| | |
|---|---|
| [docs/walkthrough.md](docs/walkthrough.md) | The study explained from the ground up, for a reader new to robot learning, with diagrams drawn from the run files |
| [docs/protocol.md](docs/protocol.md) | The question, the methods and the measures, with every later change and its reason |
| [docs/results.md](docs/results.md) | Every number of the outcome |
| [docs/prior_work.md](docs/prior_work.md) | Which published papers asked the same questions, and how this study differs |
| [The video](docs/media/monitor_triggered_data.mp4) | The study in 30 seconds |
| [The attempt viewer](#attempt-viewer) | A page that replays recorded attempts step by step |

## Setup

Install [uv](https://docs.astral.sh/uv/). It fetches Python 3.12 and the pinned versions of
every dependency.

```
uv sync
uv run pytest
```

The tests take about five minutes. Tests that need a CUDA device are skipped on a machine
without one. Running the study, exporting the viewer's data and rendering the video need an
NVIDIA GPU. The study was built and run on Windows 11, and seeds 6 to 10 ran on Windows Server.
The tests that need no simulator also run on Linux on every push.

## Checking the numbers without running the study

[records/](records) holds the small result files of every run: whether each test attempt of
each policy passed, the summary of each collection run, and the attempts each threshold was set
on. The report reads them and prints the numbers of the results page. Together these commands take
about two minutes:

```
uv run python scripts/report_seed.py --runs records --study-seeds 1 2 3 4 5 --budget 4000
uv run python scripts/report_seed.py --runs records --study-seeds 1 2 3 4 5 --budget 8000
uv run python scripts/report_seed.py --runs records --study-seeds 6 7 8 9 10 --budget 4000
uv run python scripts/report_seed.py --runs records --study-seeds 6 7 8 9 10 --budget 8000
uv run python scripts/report_seed.py --runs records --study-seeds 1 2 3 4 5 6 7 8 9 10 --budget 4000
uv run python scripts/report_seed.py --runs records --study-seeds 1 2 3 4 5 6 7 8 9 10 --budget 8000
uv run python scripts/plot_result.py --study-seeds 1 2 3 4 5 --budgets 4000 8000
uv run python scripts/plot_confirmation.py
```

The last two commands draw the four figures of the results page from what the reports wrote.

## Running the study

One command runs every stage for the given seeds and budgets. It can be stopped and started
again, and it skips every stage whose output exists.

```
uv run python scripts/run_study.py --study-seeds 1 2 3 4 5 --budgets 4000 8000
```

This takes about 19 hours on one RTX 4080 SUPER and writes about 41 GB to `runs/`. The confirming
run is the same command with seeds 6 to 10. Training on a
GPU is not repeatable bit for bit, so a new run gives numbers close to the published ones, not
the same ones. The report reads `runs/` when `--runs` is left out, and this command draws the
figures of the walkthrough from the run files:

```
uv run python scripts/plot_walkthrough.py
```

## Attempt viewer

[viewer/index.html](viewer/index.html) replays recorded attempts. It shows one starting
situation as the five collection methods recorded it, side by side and in step with the
monitor's score. It also shows where each method's expert steps went and how the policy trained
on them did on the test attempts in that look. Its data, six situations of seed 1, is in the
repository, so the page runs without the study:

```
uv run python -m http.server --directory viewer 8765
```

Then open http://localhost:8765. This command writes the data again from the run files:

```
uv run python scripts/export_viewer.py
```

## Video

[docs/media/monitor_triggered_data.mp4](docs/media/monitor_triggered_data.mp4) shows the study
in 30 seconds: the policy passing in the training look, failing when the surfaces change, the
two ways of recording after the monitor fires, and the result over five seeds. The four attempts
in it are recorded attempts of seed 1. They are replayed in the simulator to draw a larger view,
and every replayed step is checked against the recording. This command renders the video again
from the run files:

```
uv run python scripts/make_video.py
```

## The code

`src/mtd/` is the library, `scripts/` holds one command per stage, `configs/` the settings and
`tests/` the tests.

| Part | Modules |
|---|---|
| The simulated arm and how the scene is drawn | `env`, `looks`, `sensor`, `contract` |
| The scripted expert | `expert` |
| Recorded attempts, with the trace of every step | `dataset` |
| The policy (Diffusion Policy) | `policy/model`, `policy/scheduler`, `policy/train`, `policy/runner` |
| The monitor and its two thresholds | `monitor` |
| One attempt, and the collection methods | `rollout`, `collect` |
| Testing a policy, reading stored test results, and the intervals | `evaluate`, `records`, `stats` |
| Starting conditions, settings and where files go | `seeds`, `study` |
| The viewer's data and the video | `viewer`, `rescore`, `replay`, `video` |
| Names and colours shared by every picture | `labels` |

| Script | What it does |
|---|---|
| `run_study.py` | Runs the stages below in order for some seeds and budgets |
| `collect_base.py`, `train_policy.py`, `fit_monitor.py`, `collect_round.py`, `continue_policy.py`, `evaluate_policy.py` | The stages: expert attempts in the training look, the first policy, the monitor and its thresholds, one collection run, continued training, the test |
| `report_seed.py`, `plot_result.py`, `plot_confirmation.py` | The tables and figures of the results page |
| `plot_walkthrough.py`, `export_viewer.py`, `make_video.py` | The walkthrough's diagrams, the viewer's data and the video |
| `copy_records.py` | Copies the small result files from `runs/` to `records/` |
| `confirmation_chance.py` | How often the confirming run of the protocol would confirm a lead |
| `expert_check.py`, `look_sheet.py`, `show_attempts.py`, `time_training.py` | Checks used while building: how reliable the expert is, what each kind of look does to the picture, a video of chosen test attempts, and how long training and planning take |

## References

- C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel and S. Song. Diffusion Policy:
  Visuomotor Policy Learning via Action Diffusion. Robotics: Science and Systems, 2023.
- Y. Burda, H. Edwards, A. Storkey and O. Klimov. Exploration by Random Network Distillation.
  arXiv:1810.12894, 2018.
- S. Ross, G. Gordon and D. Bagnell. A Reduction of Imitation Learning and Structured Prediction
  to No-Regret Online Learning. AISTATS, 2011.
- M. Kelly, C. Sidrane, K. Driggs-Campbell and M. Kochenderfer. HG-DAgger: Interactive Imitation
  Learning with Human Experts. ICRA, 2019.
- Y. Zhu and others. robosuite: A Modular Simulation Framework and Benchmark for Robot Learning.
  arXiv:2009.12293, 2020.
- E. Todorov, T. Erez and Y. Tassa. MuJoCo: A Physics Engine for Model-Based Control. IROS, 2012.

## Licence

MIT.
