# MovieLens recommender

Predicting movie ratings on [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/), starting with two simple baselines that later models have to beat.

## Results

| Model | Validation RMSE |
|---|---|
| Global mean | 1.1253 |
| User and movie bias | 0.9415 |

Adding user and movie biases lowers validation RMSE by about 16% compared with the global mean, so 0.9415 is the score later models have to beat.

Run `python evaluate.py` to reproduce these results.

## Baselines

| Model | Prediction | Idea |
|---|---|---|
| Global mean | $\hat r_{ui} = \mu$ | Every rating is the training average |
| User and movie bias | $\hat r_{ui} = \mu + b_u + b_i$ | Adjust for generous users and well-liked movies |

Models are scored by root mean squared error, in stars (lower is better):

$$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{(u,i)}\left(r_{ui} - \hat r_{ui}\right)^2}$$

## Method

- Random 80/10/10 split into train, validation and test, with a fixed seed.
- $\mu$, $b_u$ and $b_i$ are computed from training ratings only, so nothing leaks from validation or test.
- Models are compared on validation. The test set is kept for the final comparison.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
python evaluate.py
```

The first run downloads the dataset into `data/`, which is not committed.

## Files

- `src/data.py`: download, load and split
- `src/baselines.py`: RMSE and both baselines
- `evaluate.py`: scores both baselines on validation
- `notebooks/01_explore.ipynb`: ratings per user and per movie
- `tests/`: checks against small examples worked out by hand

## Data

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19. https://doi.org/10.1145/2827872
