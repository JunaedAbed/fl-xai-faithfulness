# Explanation consistency in federated learning

When clients in federated learning hold uneven (non-IID) data, do the Grad-CAM explanations of their local models still agree with those of the global model?

**Status:** the baseline and federated training code are ready. The agreement metrics and the full experiment are ready to run. No final results yet.

## Run the baseline

**On Kaggle:** open [`notebooks/01_baseline_gradcam.ipynb`](notebooks/01_baseline_gradcam.ipynb), add the `abdallahalidev/plantvillage-dataset` input, turn on the GPU and internet, and run all cells. The notebook also explains each step.

**On your own machine**, with the dataset downloaded:

```bash
pip install -r requirements.txt
python -m src.train_central --data-root path/to/dataset --out results/central_original_seed0
```

Add `--background removed` to train on the copies with a black background.

## Run one federated experiment

[`notebooks/02_federated.ipynb`](notebooks/02_federated.ipynb) explains the federated part and runs one seed of each setting. For a single run:

```bash
python -m src.fl_sim --data-root path/to/dataset --alpha 0.1 --algorithm fedprox
```

Leave out `--alpha` for an even (IID) split. `--algorithm` is `fedavg`, `fedprox` or `local` (each client trains alone).

## Run the full experiment

[`notebooks/03_full_experiment.ipynb`](notebooks/03_full_experiment.ipynb) does all 48 runs, measures agreement and draws the charts. To do only the runs:

```bash
python -m src.run_all --data-root path/to/dataset
```

Finished runs are skipped, so it can continue after an interruption.

**Tests** use a small generated dataset, so they need no download: `python -m pytest`

## Code

| File | Purpose |
|---|---|
| `src/data.py` | loads ten tomato classes; splits them while keeping likely photos of one leaf together |
| `src/models.py` | small CNN with GroupNorm and a 16×16 final feature map |
| `src/train_central.py` | training, scoring and saving a run |
| `src/partition.py` | shares the training photos between clients, evenly or by a Dirichlet draw |
| `src/client.py` | what one client does in a round; adds the FedProx term |
| `src/fl_sim.py` | runs FedAvg, FedProx or the client-only baseline, and saves every model's heatmaps |
| `src/explain.py` | Grad-CAM through Captum |
| `src/metrics.py` | Spearman correlation and top-20% overlap between two heatmaps |
| `src/run_all.py` | does every run and skips finished ones |
| `src/analyse.py` | builds the agreement and accuracy tables |
| `src/background.py` | checks whether the model relies on the photo background |

## Known limitations

- Leaf identity is estimated from file names, so some photos of one leaf may still fall on both sides of the split.
- PlantVillage backgrounds are known to give away the class ([Noyan, 2022](https://arxiv.org/abs/2206.04374)).
- Agreement between two models' heatmaps shows consistency. It does not prove that either explanation is faithful.
