# Signal Lab

How many numbers does it take to drive a rally car?

A simulated rally car that sees 20 metres ahead drives with eight learned numbers. A co-driver with a map can send it one bit a second, for two more. This repo has the simulator, the training code, every saved result and the article.

## Look around

You need a C compiler, `make` and [uv](https://docs.astral.sh/uv/).

```sh
make rally
```

- Article: http://127.0.0.1:8090/ten.html
- 3D replay of a one-bit driver: http://127.0.0.1:8090/rally.html?driver=y

## Check it

```sh
make native check
OMP_NUM_THREADS=1 uv run --locked --group search python -m unittest discover -s tests
```

## Train from scratch

```sh
make native
OMP_NUM_THREADS=1 uv run --locked --group search scratch.py
```

This trains eight solo drivers and eight driver/co-driver pairs. It took about ten minutes on a 10-core Mac, including evaluation. With `make rally` running, watch at http://127.0.0.1:8090/training.html.

## What's where

| Path | What it is |
|---|---|
| `ocean/rally/` | Physics, roads and sensors in C, plus the PufferLib Ocean adapter |
| `src/` | Batch simulator for training and the WebAssembly build |
| `train.py` | PPO training |
| `scratch.py`, `ten_numbers.py` | The main CMA-ES experiments in the article |
| `runs/` | Saved results |
| `log.md` | Research log, including what failed |

## How it was made

AI coding agents wrote all of the code. Adarsh Solanki directed the project.

## License

[MIT](LICENSE), except for these third-party assets:

- Ground, rock, bark, asphalt and sky images are adapted from [Poly Haven](https://polyhaven.com) (CC0). Sources are named in `web/forest.js`, `web/road.js` and `web/stage.js`.
- The Barlow font is under the SIL Open Font License (`web/alpine/OFL.txt`).
- `make` downloads three.js and the PufferLib and raylib headers. They aren't stored here.
