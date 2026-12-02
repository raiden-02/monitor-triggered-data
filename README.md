# monitor-triggered-data

A robot policy that learned from camera pictures fails when the room looks different from its
training data. A monitor can notice that the pictures are unfamiliar. This study asks one question:

**Is expert data recorded when the monitor fires worth more than the same amount of expert data
recorded at other times?**

Four ways of collecting expert data are compared at an equal number of expert steps, on a
simulated Franka Panda arm in MuJoCo. The full design is in [docs/protocol.md](docs/protocol.md).
It was written before any result existed.

## Status

The full study is complete: five seeds, at both budgets. Full numbers, the checks and the open
points are in [docs/results.md](docs/results.md).

New to robot learning? [docs/walkthrough.md](docs/walkthrough.md) explains the study from the
ground up, with diagrams drawn from the run files.

![Successes on the unfamiliar test attempts](docs/figures/unfamiliar_success.png)

Each dot is one seed. Each policy ran the same 200 test attempts in unfamiliar looks.

- Data recorded after the failure monitor fired was worth the same as whole expert attempts.
- It was worth more than data recorded at random moments, so the monitor's choice does carry
  information.
- The failure monitor put 82 percent of its expert steps into the looks the policy fails in
  most, and the policy still fails in one of them.
- A monitor that takes over earlier, at the first unfamiliar picture, has a lead of about 3
  points over whole attempts that is not established: the interval sits at the edge of zero.
- One method was added after the first three seeds (last column): when the failure monitor
  fires, the expert records that attempt from its first step. Its policy passed 4.3 points more
  unfamiliar test attempts than whole attempts at 8,000 expert steps, and more in all five
  seeds. It is reported apart from the planned comparisons, and it relies on setting the scene
  back to the same starting condition, which a real robot cannot do exactly.

## Setup

Requires an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```

## Running the study

One command runs every stage for the given seeds and budgets and can be restarted after a stop:

```
uv run python scripts/run_study.py --study-seeds 1 2 3 4 5 --budgets 4000 8000
uv run python scripts/report_seed.py --study-seeds 1 2 3 4 5 --budget 4000
uv run python scripts/report_seed.py --study-seeds 1 2 3 4 5 --budget 8000
uv run python scripts/plot_result.py --study-seeds 1 2 3 4 5 --budgets 4000 8000
uv run python scripts/plot_walkthrough.py
```

The reports print every table of the results page. The last two commands draw the figures of the
results page and of the walkthrough.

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

## Licence

MIT.
