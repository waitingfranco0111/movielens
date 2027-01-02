"""Fit both baselines on train and score them on validation.
The test set stays unused until the final model comparison.
"""
from src.baselines import GlobalMean, UserMovieBias, rmse
from src.data import load_ratings, split

def main():
    ratings = load_ratings()
    train, valid, test = split(ratings)
    print (f"{len(ratings):,} ratings: {len(train):,} train, {len(valid):,} validation, {len(test):,} test\n")
    print ("| Model | Validation RMSE |\n|---|---|")
    models = [("Global Mean", GlobalMean()), ("User Movie Bias", UserMovieBias())]
    for name, model in models:
        trained = model.fit (train)
        predicted = trained.predict (valid)
        score = rmse (valid["rating"], predicted)
        print (f"| {name} | {score:.4f} |")

if __name__ == "__main__":
    main()
