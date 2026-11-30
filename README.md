# monitor-triggered-data

A robot policy that learned from camera pictures fails when the room looks different from its
training data. A monitor can notice that the pictures are unfamiliar. This study asks one question:

**Is expert data recorded when the monitor fires worth more than the same amount of expert data
recorded at other times?**

Three ways of collecting expert data are compared at an equal number of expert steps, on a
simulated Franka Panda arm in MuJoCo. The full design is in [docs/protocol.md](docs/protocol.md).
It was written before any result existed.

## Status

In progress. No results yet.

## Setup

Requires an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```

## Licence

MIT.
