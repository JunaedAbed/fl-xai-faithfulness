# Explanation consistency in federated learning

**Question:** when clients in federated learning hold uneven (non-IID) data, do the Grad-CAM explanations of their local models still agree with those of the global model?

**Short answer from this experiment:** yes for moderately uneven data, less so for very uneven data. With FedAvg, agreement stays high at α = 0.5 and falls at α = 0.1. The fall is much larger when the photo background, a known shortcut in this dataset, is removed. Clients that train alone lose agreement quickly.

![Agreement between client and global heatmaps](results/main_agreement.png)

## Method

- **Data:** ten PlantVillage tomato classes, about 1,000 photos per class at most, 128×128. Every experiment runs twice: on the original photos, and on copies with the background painted black.
- **Clients:** five, with the training photos split evenly (IID) or by a Dirichlet draw per class (α = 0.5 and α = 0.1; smaller means more uneven).
- **Model:** a small CNN with GroupNorm, trained from scratch.
- **Training:** FedAvg on every split, and FedProx (μ = 0.1) at α = 0.1. 40 rounds, one local epoch per round, all clients in every round, using Flower.
- **Baselines:** a centralised model, and client-only models that are never averaged.
- **Explanations:** Grad-CAM at the last convolutional layer (16×16), always for the true class, on a fixed set of 200 test photos.
- **Client model:** the model a client has after local training in the last round, before averaging. Client-only models are compared with the FedAvg global model of the same split.
- **Main metric:** Spearman rank correlation between the two heatmaps over the leaf cells. A second metric is the overlap (IoU) of the hottest 20% of leaf cells.
- **Seeds:** three. Each changes the starting weights, the client split and the batch order.

## Results

Mean ± standard deviation over three seeds.

**Agreement with the global model** (Spearman, leaf cells)

| | IID | α = 0.5 | α = 0.1 |
|---|---|---|---|
| **Original photos** | | | |
| FedAvg | 0.940 ± 0.022 | 0.943 ± 0.005 | 0.843 ± 0.106 |
| FedProx | | | 0.873 ± 0.062 |
| Client-only | 0.792 ± 0.022 | 0.586 ± 0.004 | 0.225 ± 0.034 |
| **Background removed** | | | |
| FedAvg | 0.944 ± 0.004 | 0.896 ± 0.030 | 0.606 ± 0.095 |
| FedProx | | | 0.671 ± 0.054 |
| Client-only | 0.840 ± 0.031 | 0.446 ± 0.062 | 0.052 ± 0.116 |

For reference, two centralised models that differ only in their seed agree at 0.701 (original) and 0.783 (background removed). An untrained model agrees at about 0.

**Test accuracy of the global model**

| | Centralised | FedAvg, IID | FedAvg, α = 0.5 | FedAvg, α = 0.1 | FedProx, α = 0.1 |
|---|---|---|---|---|---|
| Original photos | 96.4 ± 0.2% | 90.2 ± 2.2% | 84.6 ± 4.2% | 66.8 ± 8.2% | 72.9 ± 2.2% |
| Background removed | 91.0 ± 0.3% | 73.5 ± 2.6% | 55.3 ± 16.0% | 25.2 ± 8.1% | 39.8 ± 8.0% |

**What the results support**

1. **Very uneven data lowers agreement.** From IID to α = 0.1, FedAvg agreement fell in all three seeds, for both kinds of photo. At α = 0.5 it barely changed on original photos and dropped slightly without the background.
2. **The drop is larger without the background.** At α = 0.1, agreement is 0.843 on original photos and 0.606 without backgrounds. This fits the idea that a shared background shortcut helps models agree. It is not proof, because the background-removed models are also much less accurate.
3. **Training together matters.** Client-only agreement falls far faster than FedAvg agreement as the data gets more uneven.
4. **Without backgrounds, agreement is lower for classes a client has hardly seen.** At α = 0.1, FedAvg agreement is 0.772 for classes with at least 10 training photos on the client and 0.449 for the rest, with a gap in every seed. On original photos the gap is smaller (0.884 and 0.792) and reversed in one seed.
5. **FedProx does not clearly improve agreement.** Its average is higher, but it beat FedAvg in only 2 of 3 seeds on original photos and 1 of 3 without backgrounds. It did raise accuracy without backgrounds in all three seeds.

![Test accuracy](results/accuracy.png)

### Example heatmaps

![Grad-CAM from the global model and each client](results/example_heatmaps.png)

One late blight photo at α = 0.1, from a shorter trial run (20 rounds, seed 0, original photos). Among the client-only models, only Client 2, which holds almost all the late blight photos, shows evidence for that class.

### The background shortcut

A classifier that sees only eight pixels from the photo border reaches 59.5% accuracy, where guessing gives about 10%. PlantVillage backgrounds are known to give away the class ([Noyan, 2022](https://arxiv.org/abs/2206.04374)). A centralised model trained on original photos fell from 94.8% to 13.9% when tested with black backgrounds. Part of that fall may be because it had never seen black backgrounds. These checks used one seed and 20 epochs.

## Limitations

- **Agreement is not faithfulness.** Two models can agree and both rely on the wrong clue. This experiment measures consistency only.
- **Federated clients start the last round from the global model**, so high agreement is partly built in. Client-only models share the global model's starting weights too, which also raises their agreement. The two centralised reference models do not share starting weights.
- **Accuracy and agreement change together.** At α = 0.1 without backgrounds, the FedAvg model is only 25.2% accurate, so its explanations carry little meaning.
- **Three seeds** are too few for small differences.
- **Some leakage may remain.** PlantVillage has several photos of the same leaf. Leaf identity is estimated from file names, so some may fall on both sides of the split.
- **One small CNN, one dataset, five clients and one explanation method.** Only the class mix differs between clients, not cameras or lighting.

## Reproduce it

Three notebooks run everything on Kaggle and explain each step. The tables, charts and the settings of all 48 runs are in [`results/`](results).

### Baseline

**On Kaggle:** open [`notebooks/01_baseline_gradcam.ipynb`](notebooks/01_baseline_gradcam.ipynb), add the `abdallahalidev/plantvillage-dataset` input, turn on the GPU and internet, and run all cells. The notebook also explains each step.

**On your own machine**, with the dataset downloaded:

```bash
pip install -r requirements.txt
python -m src.train_central --data-root path/to/dataset --out results/central_original_seed0
```

Add `--background removed` to train on the copies with a black background.

### One federated run

[`notebooks/02_federated.ipynb`](notebooks/02_federated.ipynb) explains the federated part and runs one seed of each setting. For a single run:

```bash
python -m src.fl_sim --data-root path/to/dataset --alpha 0.1 --algorithm fedprox
```

Leave out `--alpha` for an even (IID) split. `--algorithm` is `fedavg`, `fedprox` or `local` (each client trains alone).

### The full experiment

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
