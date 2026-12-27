"""Backtest and train the FreshSense AI grocery sales forecast."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


def features(rows):
    dates = rows["date"].dt
    return rows[["store_nbr", "family", "onpromotion"]].assign(
        weekday=dates.weekday, day_of_month=dates.day, month=dates.month, year=dates.year
    )


def predict(history, future):
    start = future.date.min()
    assert history.date.max() < start
    x, target = features(history), features(future)
    for col in ["store_nbr", "family"]:
        dtype = pd.CategoricalDtype(x[col].unique())
        x[col] = x[col].astype(dtype)
        target[col] = target[col].astype(dtype)
    model = LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63,
                          random_state=42, n_jobs=-1, verbosity=-1)
    model.fit(x, np.log1p(history.sales), categorical_feature=["store_nbr", "family"])
    model_log = np.maximum(0, model.predict(target))

    recent = history.loc[history.date >= start - pd.Timedelta(days=28)]
    keys = ["store_nbr", "family", "weekday"]
    averages = recent.assign(weekday=recent.date.dt.weekday).groupby(
        keys, observed=True
    ).sales.mean().rename("baseline")
    rows = future.assign(weekday=future.date.dt.weekday).join(averages, on=keys)
    if rows.baseline.isna().any():
        raise ValueError("Some store, family and weekday groups lack recent sales.")
    rows["lightgbm"] = np.expm1(model_log)
    rows["blend"] = np.expm1((model_log + np.log1p(rows.baseline)) / 2)
    return rows


def run(data_dir, output_dir):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    options = dict(parse_dates=["date"], dtype={"family": "category"})
    train = pd.read_csv(data_dir / "train.csv", **options)
    test = pd.read_csv(data_dir / "test.csv", **options)
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    horizon = pd.Timedelta(days=16)
    scores = []
    for periods_back in [2, 1]:
        start = test.date.min() - periods_back * horizon
        window = train.loc[(train.date >= start) & (train.date < start + horizon)]
        result = predict(train.loc[train.date < start], window)
        score = {"start": start.date(), "end": result.date.max().date()}
        for name in ["baseline", "lightgbm", "blend"]:
            error = np.log1p(result[name]) - np.log1p(result.sales)
            score[name] = np.sqrt(np.mean(error ** 2))
        scores.append(score)
    comparison = pd.DataFrame(scores)
    print(comparison.to_string(index=False))
    comparison.to_csv(output_dir / "validation.csv", index=False)

    final = predict(train, test)[["id", "blend"]].rename(columns={"blend": "sales"})
    submission = sample[["id"]].merge(final, on="id", how="left", validate="one_to_one")
    assert len(submission) == len(final) and submission.id.equals(sample.id)
    assert np.isfinite(submission.sales).all() and submission.sales.ge(0).all()
    output = output_dir / "submission.csv"
    submission.to_csv(output, index=False)
    saved = pd.read_csv(output)
    assert saved.id.equals(sample.id)
    np.testing.assert_allclose(saved.sales, submission.sales)
    print(f"Verified {len(saved):,} forecasts in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
