"""Download, load and split MovieLens 100K."""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = Path (__file__). resolve(). parents [1] / "data"
COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]

def download (data_dir = DATA_DIR):
    """Download the dataset once. Later calls reuse the saved copy."""
    path = Path (data_dir) / "ml-100k" / "u.data"
    if not path.exists ():
        with urllib.request.urlopen (URL) as response:
            zipfile.ZipFile (io.BytesIO (response.read())). extractall (data_dir)
    return path

def load_ratings (path = None):
    """Return one row per rating: user_id, movie_id, rating, timestamp."""
    return pd.read_csv (path or download(), sep = "\t", names = COLUMNS)

def split (ratings, seed = 42):
    """Shuffle, then split 80 / 10 / 10 into train, validation and test."""
    df = ratings.sample (frac = 1, random_state = seed). reset_index (drop = True)
    a, b = int (len (df) * 0.8), int (len (df) * 0.9)
    train, val, test = df [:a], df [a:b], df [b:]
    return train, val, test
