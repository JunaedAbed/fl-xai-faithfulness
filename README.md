# Explanation consistency in federated learning

When clients in federated learning hold uneven (non-IID) data, do the Grad-CAM explanations of their local models still agree with those of the global model?

**Status:** the centralised baseline and Grad-CAM code are ready. The federated experiments come next. No final results yet.

## Run the baseline

**On Kaggle:** open [`notebooks/01_baseline_gradcam.ipynb`](notebooks/01_baseline_gradcam.ipynb), add the `abdallahalidev/plantvillage-dataset` input, turn on the GPU and internet, and run all cells. The notebook also explains each step.

**On your own machine**, with the dataset downloaded:

```bash
pip install -r requirements.txt
python -m src.train_central --data-root path/to/dataset --out results/central_original_seed0
```

Add `--background removed` to train on the copies with a black background.

**Tests** use a small generated dataset, so they need no download: `python -m pytest`

## Code

| File | Purpose |
|---|---|
| `src/data.py` | loads ten tomato classes; splits them while keeping likely photos of one leaf together |
| `src/models.py` | small CNN with GroupNorm and a 16×16 final feature map |
| `src/train_central.py` | training, scoring and saving a run |
| `src/explain.py` | Grad-CAM through Captum |
| `src/background.py` | checks whether the model relies on the photo background |

## Known limitations

- Leaf identity is estimated from file names, so some photos of one leaf may still fall on both sides of the split.
- PlantVillage backgrounds are known to give away the class ([Noyan, 2022](https://arxiv.org/abs/2206.04374)).
- Agreement between two models' heatmaps shows consistency. It does not prove that either explanation is faithful.
