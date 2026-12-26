"""Reproducible bike demand benchmark. Fit on past dates only; select on validation."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/day.csv"
OUT = ROOT / "results"
ASSETS = ROOT / "docs/assets"
CATEGORICAL = ["season", "yr", "mnth", "holiday", "weekday", "workingday", "weathersit"]
NUMERIC = ["temp", "atemp", "hum", "windspeed"]
FEATURES = CATEGORICAL + NUMERIC
SEED = 42
COLORS = {"navy": "#153c44", "teal": "#138578", "amber": "#b87832", "gray": "#9aaeb0", "purple": "#79638e"}


def load_data(path=DATA):
    df = pd.read_csv(path, parse_dates=["dteday"]).sort_values("dteday").reset_index(drop=True)
    assert len(df) == 731 and df.dteday.nunique() == len(df)
    assert df[FEATURES + ["cnt"]].isna().sum().sum() == 0
    assert (df.casual + df.registered == df.cnt).all()
    assert not {"casual", "registered", "cnt", "instant", "dteday"}.intersection(FEATURES)
    return df


def split_data(df):
    """60/20/20, matching the earlier teaching notebook (438/146/147)."""
    a, b = int(len(df) * .6), int(len(df) * .8)
    train, val, test = df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()
    assert train.dteday.max() < val.dteday.min() <= val.dteday.max() < test.dteday.min()
    return train, val, test


def preprocessor(pca_components=None):
    numeric = StandardScaler() if pca_components is None else Pipeline([
        ("scale", StandardScaler()), ("pca", PCA(n_components=pca_components))
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("calendar_weather", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def make_model(name, **params):
    if name == "Dummy mean":
        return DummyRegressor(strategy="mean")
    estimators = {
        "Linear regression": lambda: LinearRegression(),
        "Ridge regression": lambda: Ridge(**params),
        "Random forest": lambda: RandomForestRegressor(n_estimators=250, random_state=SEED, n_jobs=1, **params),
    }
    return Pipeline([("preprocess", preprocessor()), ("model", estimators[name]())])


def score(y, pred):
    return {"rmse": float(root_mean_squared_error(y, pred)), "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred))}


def xy(df):
    return df[FEATURES], df.cnt


def fit_and_measure(model, train, eval_frame):
    x, y = xy(train)
    model.fit(x, y)
    xx, yy = xy(eval_frame)
    return model, score(yy, model.predict(xx))


def savefig(fig, name):
    fig.savefig(ASSETS / name, dpi=160, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def set_style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .15, "axes.axisbelow": True,
                         "font.family": "DejaVu Sans", "figure.facecolor": "white",
                         "axes.facecolor": "white", "axes.labelcolor": "#304d51",
                         "xtick.color": "#304d51", "ytick.color": "#304d51"})


def run():
    OUT.mkdir(exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    set_style()
    df = load_data()
    train, val, test = split_data(df)
    dev = pd.concat([train, val], ignore_index=True)
    tx, ty = xy(train); vx, vy = xy(val); ex, ey = xy(test)
    grids = {"Dummy mean": [{}], "Linear regression": [{}],
             "Ridge regression": [{"alpha": a} for a in [.1, 1., 10., 100., 1000.]],
             "Random forest": [{"max_depth": d, "min_samples_leaf": l} for d in [4, 8, None] for l in [2, 5, 10]]}
    trials, chosen, rows = [], {}, []
    selected_models = {}
    for name, grid in grids.items():
        candidates = []
        for params in grid:
            model, vm = fit_and_measure(make_model(name, **params), train, val)
            tm = score(ty, model.predict(tx))
            entry = {"model": name, "params": params, "train_rmse": tm["rmse"], **{f"validation_{k}": v for k,v in vm.items()}}
            trials.append(entry)
            candidates.append((vm["rmse"], params, model, tm, vm))
        _, params, model, tm, vm = min(candidates, key=lambda item: item[0])
        chosen[name] = params
        selected_models[name] = model
        rows.append({"model": name, "parameters": params, "train": tm, "validation": vm})
    # Select the champion without inspecting test observations or metrics.
    champion = min(rows, key=lambda row: row["validation"]["rmse"])["model"]
    pred = pd.DataFrame({"date": test.dteday.dt.strftime("%Y-%m-%d"), "actual": ey.to_numpy()})
    for row in rows:
        name = row["model"]
        final, tm = fit_and_measure(make_model(name, **chosen[name]), dev, test)
        row["test"] = tm
        pred[name] = final.predict(ex)
    pd.DataFrame(trials).assign(params=lambda f: f.params.map(json.dumps)).to_csv(OUT / "validation_trials.csv", index=False)
    pred.to_csv(OUT / "test_predictions.csv", index=False)
    pd.DataFrame([{"model": r["model"], **{f"{s}_{m}": v for s in ["train","validation","test"] for m,v in r[s].items()}} for r in rows]).to_csv(OUT / "model_metrics.csv", index=False)

    # Controlled ablation: same categorical encoding, only reduce the four weather features.
    pca_model = Pipeline([("preprocess", preprocessor(2)), ("model", LinearRegression())])
    pca_model, pca_val = fit_and_measure(pca_model, train, val)
    pca_fit = pca_model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["pca"]
    pca_report = {"components": 2, "variance_ratio": pca_fit.explained_variance_ratio_.tolist(),
                  "validation": pca_val, "baseline_validation": next(r["validation"] for r in rows if r["model"] == "Linear regression")}

    # Unsupervised weather regimes: no rental counts in features or selection.
    weather_scaler = StandardScaler().fit(train[NUMERIC])
    wtrain, wval = weather_scaler.transform(train[NUMERIC]), weather_scaler.transform(val[NUMERIC])
    pca_weather = PCA(n_components=2).fit(wtrain)
    k_trials = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(wtrain)
        k_trials.append((float(silhouette_score(wtrain, km.labels_)), k, km))
    train_sil, best_k, km = max(k_trials, key=lambda r: r[0])
    vlabels = km.predict(wval)
    val_sil = float(silhouette_score(wval, vlabels)) if len(set(vlabels)) > 1 else None
    profiles = train.assign(cluster=km.labels_).groupby("cluster", as_index=False).agg(
        count=("cnt", "size"), avg_rentals=("cnt", "mean"), temp=("temp", "mean"),
        atemp=("atemp", "mean"), hum=("hum", "mean"), windspeed=("windspeed", "mean"))
    profiles.to_csv(OUT / "weather_clusters.csv", index=False)
    clustering = {"k": best_k, "train_silhouette": train_sil, "validation_silhouette": val_sil,
                  "candidates": [{"k": k, "silhouette": s} for s,k,_ in k_trials],
                  "profiles": profiles.to_dict(orient="records"),
                  "weather_pca_variance_ratio": pca_weather.explained_variance_ratio_.tolist()}

    curves = []
    for frac in [.25, .5, .75, 1.]:
        sub = train.iloc[:int(len(train)*frac)]
        for name in ["Linear regression", "Ridge regression", "Random forest"]:
            model, m = fit_and_measure(make_model(name, **chosen[name]), sub, val)
            curves.append({"model": name, "training_days": len(sub), "train_rmse": score(sub.cnt, model.predict(sub[FEATURES]))["rmse"],
                           "validation_rmse": m["rmse"]})
    curve_df = pd.DataFrame(curves)
    curve_df.to_csv(OUT / "learning_curve.csv", index=False)

    err = test.assign(predicted=pred[champion].to_numpy())
    err["residual"] = err.cnt - err.predicted
    err["abs_error"] = err.residual.abs()
    error_season = err.groupby("season", as_index=False).agg(days=("cnt", "size"), mae=("abs_error", "mean"), mean_residual=("residual","mean"))
    error_season.to_csv(OUT / "season_errors.csv", index=False)
    summary = {"seed": SEED, "dataset": {"rows": len(df), "columns": len(df.columns), "missing": int(df.isna().sum().sum()),
               "start": str(df.dteday.min().date()), "end": str(df.dteday.max().date())},
               "splits": {n: {"rows": len(f), "start": str(f.dteday.min().date()), "end": str(f.dteday.max().date()),
                               "mean_rentals": float(f.cnt.mean())} for n,f in [("train",train),("validation",val),("test",test)]},
               "models": rows, "champion": champion, "pca": pca_report, "clustering": clustering,
               "season_errors": error_season.to_dict(orient="records")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))

    # Figures. Test metrics are descriptive only, not used for selecting the model.
    fig, ax = plt.subplots(figsize=(9,3))
    for name, frame, color in [("Training",train,COLORS["teal"]),("Validation",val,COLORS["amber"]),("Held-out benchmark",test,COLORS["navy"])]:
        ax.plot(frame.dteday, frame.cnt, color=color, lw=.9, label=name)
    ax.set(ylabel="Rentals/day", xlabel="Date"); ax.legend(frameon=False, ncol=3, loc="upper left")
    fig.autofmt_xdate(); savefig(fig, "demand-split.png")
    fig, ax = plt.subplots(figsize=(8,3.5))
    labels = [r["model"] for r in rows]; x = np.arange(len(rows)); width=.34
    ax.bar(x-width/2, [r["validation"]["rmse"] for r in rows], width, color=COLORS["teal"], label="Validation")
    ax.bar(x+width/2, [r["test"]["rmse"] for r in rows], width, color=COLORS["navy"], label="Held-out benchmark")
    ax.set_xticks(x, labels); ax.set_ylabel("RMSE (rentals/day)"); ax.legend(frameon=False)
    savefig(fig, "model-comparison.png")
    fig, ax = plt.subplots(figsize=(9,3.5))
    dates = pd.to_datetime(pred.date)
    ax.plot(dates, pred.actual, color=COLORS["gray"], lw=1.2, label="Actual")
    ax.plot(dates, pred[champion], color=COLORS["teal"], lw=1.5, label=champion)
    ax.set(ylabel="Rentals/day", xlabel="Date"); ax.legend(frameon=False); fig.autofmt_xdate()
    savefig(fig, "test-prediction.png")
    fig, ax = plt.subplots(figsize=(8,3.6))
    for name, color in [("Linear regression",COLORS["navy"]),("Ridge regression",COLORS["teal"]),("Random forest",COLORS["amber"])]:
        q = curve_df[curve_df.model==name]
        ax.plot(q.training_days, q.validation_rmse, marker="o", color=color, label=name)
    ax.set(xlabel="Prefix of training data (days)", ylabel="Fixed-validation RMSE"); ax.legend(frameon=False)
    savefig(fig, "learning-curve.png")
    fig, ax = plt.subplots(figsize=(6.5,3.8))
    proj = pca_weather.transform(wtrain)
    for i in range(best_k):
        subset = proj[km.labels_==i]
        ax.scatter(subset[:,0], subset[:,1], s=12, alpha=.7, label=f"Regime {i+1}")
    ax.set(xlabel=f"Weather PC1 ({clustering['weather_pca_variance_ratio'][0]:.0%})",
           ylabel=f"Weather PC2 ({clustering['weather_pca_variance_ratio'][1]:.0%})")
    ax.legend(frameon=False); savefig(fig, "weather-regimes.png")
    fig, ax = plt.subplots(figsize=(7.4,3.2))
    ax.scatter(err.predicted, err.residual, s=15, alpha=.65, color=COLORS["teal"]); ax.axhline(0,color=COLORS["amber"],lw=1.5)
    ax.set(xlabel="Predicted rentals/day",ylabel="Actual − predicted"); savefig(fig, "residuals.png")

    fig, ax = plt.subplots(figsize=(6.8,3.2))
    rr = [t for t in trials if t["model"] == "Ridge regression"]
    ax.plot([t["params"]["alpha"] for t in rr], [t["train_rmse"] for t in rr], marker="o", color=COLORS["gray"], label="Training")
    ax.plot([t["params"]["alpha"] for t in rr], [t["validation_rmse"] for t in rr], marker="o", color=COLORS["teal"], label="Validation")
    ax.set(xscale="log", xlabel="Ridge alpha (log scale)", ylabel="RMSE (rentals/day)")
    ax.legend(frameon=False); savefig(fig, "ridge-complexity.png")
    print(json.dumps({"champion": champion, "models": rows, "pca": pca_report, "clustering": clustering}, indent=2))
    return summary

if __name__ == "__main__":
    run()
