import numpy as np
import pandas as pd
import pytest

from src.baselines import GlobalMean, UserMovieBias, rmse
from src.data import split

TRAIN = pd.DataFrame({"user_id": [1, 1, 2, 2], "movie_id": [10, 20, 10, 20], "rating": [5, 3, 3, 1]})


def test_rmse_by_hand():
    assert rmse([1, 2], [1, 4]) == pytest.approx(np.sqrt(2))


def test_global_mean():
    assert GlobalMean().fit(TRAIN).predict(TRAIN).tolist() == [3, 3, 3, 3]


def test_biases_by_hand():
    # mu = 3, movie biases are +1 and -1, user biases are +1 and -1.
    model = UserMovieBias().fit(TRAIN)
    assert model.b_i.to_dict() == {10: 1, 20: -1}
    assert model.b_u.to_dict() == {1: 1, 2: -1}
    assert model.predict(TRAIN).tolist() == [5, 3, 3, 1]


def test_unseen_user_and_movie_get_the_mean():
    new = pd.DataFrame({"user_id": [99], "movie_id": [99]})
    assert UserMovieBias().fit(TRAIN).predict(new).tolist() == [3]


def test_split_is_80_10_10_without_overlap():
    ratings = pd.DataFrame({"row": range(1000)})
    parts = split(ratings)
    assert [len(p) for p in parts] == [800, 100, 100]
    assert sorted(pd.concat(parts)["row"]) == list(range(1000))
