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

![Successes on the unfamiliar test attempts](docs/figures/unfamiliar_success.png)

Each dot is one seed. Each policy ran the same 200 test attempts in unfamiliar looks.

- Data recorded after the failure monitor fired was worth the same as whole expert attempts.
- It was worth more than data recorded at random moments, so the monitor's choice does carry
  information.
- The failure monitor put 82 percent of its expert steps into the looks the policy fails in
  most, and the policy still fails in one of them.
- A monitor that takes over earlier, at the first unfamiliar picture, has the highest mean at
  both budgets. Its lead over whole attempts is about 3 points and is not established: the
  interval sits at the edge of zero.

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
```

The reports print every table of the results page. The last command draws its figures.

## Licence

MIT.
