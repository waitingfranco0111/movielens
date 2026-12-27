"""Two baselines. Both learn only from the training ratings."""
import numpy as np

def rmse (actual, predicted):
    """Root mean squared error, in rating points (stars)."""
    error = np.asarray (actual, dtype = float) - np.asarray (predicted, dtype = float)
    return float (np.sqrt (np.mean (error ** 2)))

class GlobalMean:
    """Predict the average training rating for every user and movie."""

    def fit (self, train):
        self.mu = train ["rating"]. mean()
        return self

    def predict (self, ratings):
        return np.full (len (ratings), self.mu)

class UserMovieBias:
    """Predict mu + b_u + b_i.
    b_i: how far a movie's ratings sit from mu, on average.
    b_u: how far a user's ratings sit from mu + b_i, on average.
    """

    def fit (self, train):
        self.mu = train ["rating"]. mean()
        residual = train ["rating"] - self.mu
        self.b_i = residual.groupby (train ["movie_id"]). mean()
        residual = residual - train ["movie_id"]. map (self.b_i)
        self.b_u = residual.groupby (train ["user_id"]). mean()
        return self

    def predict (self, ratings):
        # A user or movie missing from training gets a bias of 0.
        b_u = ratings ["user_id"]. map (self.b_u). fillna (0)
        b_i = ratings ["movie_id"]. map (self.b_i). fillna (0)
        return (self.mu + b_u + b_i). to_numpy()
