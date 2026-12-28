# Locating small earthquakes with physics-informed networks

Two ways to find an earthquake with a neural network, tested on 100 random earthquakes in each of three sections of rock and 30 in each of 200 random ones, next to a plain search on the same data.

[![A wave spreading from an earthquake through layered rock to receivers at the surface, then the search and the network closing in on where it started](docs/demo.gif)](https://wv-anterola.github.io/pinn-hypocenter/)

[Move the earthquake in your browser](https://wv-anterola.github.io/pinn-hypocenter/). The search and the network both run live there, for any place you choose.

One network per earthquake has to learn how the wave travels and find the source at the same time, and it often misses. One network trained once for the whole section does much better, and in simple rock it is as good as the search. It never clearly beats the search. The paper is in [`paper/paper.pdf`](paper/paper.pdf).

![Share of the 100 earthquakes located to within a given distance, for each method and section](paper/accuracy.png)

This started as my final project for APMA 2070 at Brown, on a problem contributed by Umair bin Waheed (KFUPM). The course version located one earthquake. An earlier version of this repository did too, and its 5.5 m error for the network came from that one position. Over random positions the same network misses by 20 m at the median.

## Results

How far the located source is from the true one, at the median of 100 earthquakes in a section 2.4 km wide, when the speed of the rock is known:

| | Smooth | Faulted | Otway | 200 random sections |
|---|---|---|---|---|
| Direct search | 2.2 m | 2.4 m | 2.3 m | 2.2 m |
| One network for all, physics and examples | 2.1 m | 2.9 m | 3.5 m | 2.4 m |
| One network for all, physics only | 2.2 m | 13.5 m | 19.8 m | 3.8 m |
| Interpolation between the same examples | 2.1 m | 4.4 m | 4.0 m | 2.7 m |
| One network per earthquake | 16.8 m | 52.3 m | 20.2 m | 11.2 m |

The last column is the median over the sections, each with 30 earthquakes of its own.

![Median location error of each method in each of the 200 random sections](paper/many.png)

Much of the error of one network per earthquake comes from stopping its training too early. Sixteen times as many steps bring 16.8, 52.3 and 20.2 m down to 3.6, 7.9 and 10.8 m, which is still behind the search.

The examples are exact travel times from 300 points. In layered rock most of the improvement comes from them and not from the physics.

When the assumed speeds are 5% off, every method misses by about 100 m, so a good model of the rock matters more than the choice of method.

One network per earthquake also claims more certainty than it has. A region that should hold the true source 90% of the time holds it for this share of the earthquakes:

| | Smooth | Faulted | Otway |
|---|---|---|---|
| Direct search | 88% | 83% | 88% |
| One network for all, physics and examples | 88% | 68% | 55% |
| One network per earthquake, trained ten more times | 46% | 29% | 30% |
| One network per earthquake, weights kept fixed | 10% | 7% | 2% |

## Running it

```
pip install -r requirements.txt
```

The Otway velocity model comes from [izzatum/laplace-hypopinn](https://github.com/izzatum/laplace-hypopinn) and belongs to its owners. That project's MIT license doesn't cover it, so it isn't copied here. Save it as `data/otway2.csv`. The smooth and faulted sections need no download.

```
pytest
python anywhere.py picks smooth                # arrival times; run this first
python anywhere.py single smooth               # one network per earthquake
python anywhere.py shared smooth both 0        # one network for all
python many.py picks 0 200                      # the 200 random sections; run this first
python many.py networks 0 200
python compare.py
python many.py
python figures.py
```

`anywhere.py` lists its other experiments at the top of the file. Each takes a section: `smooth`, `faulted` or `Otway`. `many.py` takes the first and last section to run, so the 200 can be split over many machines. A graphics card is strongly recommended. The random sections alone add up to about 210 hours of training, which I split over many cards.

## Files

- `eikonal.py`: exact first-arrival times by fast sweeping
- `reference.py`: the direct search and its uncertainty
- `pinn.py`: one network per earthquake, trained up to 100 at a time
- `shared.py`: one network for all earthquakes in a section
- `sections.py`: the three sections
- `anywhere.py`, `compare.py`, `figures.py`: the experiments, tables and figures
- `many.py`: the main comparison again in 200 random sections
- `experiments.py`, `summary.py`: the earlier runs on a single position in the Otway section
- `docs/`: the web page; `page_data.py` writes the network's weights for it
