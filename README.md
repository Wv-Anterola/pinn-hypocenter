# Locating small earthquakes with a physics-informed network

A neural network that learns seismic traveltimes and the position of an earthquake at the same time, compared with a plain search on the same data.

[![A wave spreading from an earthquake through layered rock to receivers at the surface, then the search and the networks closing in on where it started](docs/demo.gif)](https://wv-anterola.github.io/pinn-hypocenter/)

[Move the earthquake in your browser](https://wv-anterola.github.io/pinn-hypocenter/). The search runs live there, and the networks' answers are saved from the paper.

The search is better. With a correct velocity model it misses the source by about 2 m and the network by about 5.5 m, in a section 2.4 km wide. The network's own uncertainty, computed the quick way, is far too small. The paper is in [`paper/paper.pdf`](paper/paper.pdf).

![Location errors, and how often the stated regions contain the source](paper/location.png)

This started as my final project for APMA 2070 at Brown, on a problem contributed by Umair bin Waheed (KFUPM). The course version trained a handful of networks and had no exact solution to compare with. It also explained one failure wrongly. This version trains 850 networks and checks each one against a solver.

## Results

| Median error, 21 receivers | Network (m) | Direct search (m) |
|---|---|---|
| Correct velocity | 5.5 | 1.9 |
| Velocity 5% too low | 50 | 73 |
| Velocity 5% too low, differences between receivers | 161 | 22 |

| Regions said to contain the source 90% of the time | Contain it |
|---|---|
| Direct search | 92% |
| Network, weights fixed | 16% |
| Network, retrained many times | 90% |

## Running it

```
pip install -r requirements.txt
```

The velocity model comes from [izzatum/laplace-hypopinn](https://github.com/izzatum/laplace-hypopinn) and belongs to its owners. That project's MIT license doesn't cover it, so it isn't copied here. Save its Otway section as `data/otway2.csv`, then:

```
pytest
python experiments.py     # all networks; a GPU is strongly recommended
python summary.py
python figures.py
```

`python experiments.py noise start` runs only some of the experiments.

## Files

- `eikonal.py`: exact first-arrival times by fast sweeping
- `reference.py`: the direct search and its uncertainty
- `pinn.py`: the network, trained in batches of up to 100
- `experiments.py`, `summary.py`, `figures.py`: the experiments, tables and figures
- `docs/`: the web page, with the search in JavaScript; `page_data.py` writes the networks' answers
