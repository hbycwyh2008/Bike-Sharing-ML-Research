# Bike Sharing ML Research

Independent preparation project: time-ordered daily bike-share demand estimation with weather and calendar features. Extends the earlier Bike Sharing regression learning exercise without changing its teaching notebook, website, or student workflows.

The report follows the **Proposal → Midterm checkpoint → Final report** organization from [Prof. Max Mahdi Roozbahani's published campus CS4641/7641 project guidance](https://mahdi-roozbahani.github.io/CS46417641-fall2026/docs/grading/project-breakdown/). This is not an official OMSCS submission.

## Research

- Supervised: mean baseline, Linear Regression, Ridge, Random Forest; train-only preprocessing, chronological 60/20/20 split, validation-only selection, fixed benchmark reporting.
- Unsupervised: train-only weather PCA ablation and K-means clustering, evaluated independently.
- Evaluation: RMSE, MAE, R², expanding-prefix validation, ridge complexity, residual and seasonal error analysis.

## Run

Python 3.12 recommended. In the repository root:

```bash
python -m venv .venv
# activate .venv
pip install -r requirements.txt
python src/experiment.py
python src/build_site.py
python -m unittest discover -s tests -v
python -m http.server 8000 -d docs
```

The notebook `notebooks/bike_sharing_research.ipynb` references the same source and output, so the report and experiments share one implementation. In Jupyter, open from the repo root or the notebook directory; install requirements first, and install Jupyter separately with `pip install jupyter` if needed.

## Files

- `docs/`: static report, with Proposal, Midterm, Final and Reproduce pages.
- `src/`: experiment and static-site builder.
- `data/day.csv`: UCI original data (731 rows).
- `results/`: reproducible data artifacts, full trial scores and predictions.
- `tests/`: dataset, leakage, outputs, notebook and relative-link checks.

## Data attribution

H. Fanaee-T, *Bike Sharing* [Dataset], 2013, UCI Machine Learning Repository. DOI: [10.24432/C5W894](https://doi.org/10.24432/C5W894), CC BY 4.0. The copy was obtained from the existing Bike Sharing teaching project and preserved for reproducibility. See [DATA_LICENSE.md](data/DATA_LICENSE.md).

## Pages deployment

After pushing this project to a standalone repository, enable GitHub Pages: Settings → Pages → Build and deployment → Deploy from a branch → `main` → `/docs` → Save.

The site uses relative links, static HTML/CSS and generated figures. It does not require a server or credentials. GitHub Pages publication exposes its repository content for a public deployment. Do not submit the reference study as course work; confirm current institutional rules and independently reproduce the experiments.

## Study limits

This is a retrospective benchmark, not an untouched external test. The original split was previously used for instruction. Daily observed weather is not necessarily available ahead of time. Actual future demand forecasting requires forecast-time features and a new evaluation period.
