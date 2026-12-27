"""Fit both baselines on train and score them on validation.
The test set stays unused until the final model comparison.
"""
from src.baselines import GlobalMean, UserMovieBias, rmse
from src.data import load_ratings, split

def main():
    ratings = load_ratings()
    train, val, test = split (ratings)
    print (f"{len (ratings):,} ratings: {len (train):,} train, {len (val):,} validation, {len (test):,} test\n")
    print ("| Model | Validation RMSE |\n|---|---|")
    for name, model in [("Global mean", GlobalMean()), ("User and movie bias", UserMovieBias())]:
        score = rmse (val ["rating"], model.fit (train). predict (val))
        print (f"| {name} | {score:.4f} |")

if __name__ == "__main__":
    main()
