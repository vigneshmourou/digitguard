# DigitGuard

DigitGuard checks a handwritten-digit training set for data poisoning, repairs it, and measures how much a poisoning attack or a defence changes the trained model. It needs only Python 3.10+ and NumPy.

![Review interface](docs/review-ui.png)

## Install

```bash
git clone https://github.com/vigneshmourou/digitguard
cd digitguard
pip install -e ".[plot,dev]"
```

The MNIST files are not included. Put the four original files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`, with or without `.gz`) in one folder, called `data/` below.

## Use

| Command | What it does |
|---|---|
| `digitguard audit data/ --limit 10000 --html report.html --repaired fixed.npz` | Finds suspicious samples, writes a report and a repaired dataset |
| `digitguard review data/ --limit 10000` | Opens a local web page to check each suspicious sample by hand |
| `digitguard poison data/ --limit 10000 --attack pair_flip --budget 0.3 -o bad.npz` | Simulates an attack within a budget |
| `digitguard train bad.npz --defense audit_repair --test data/` | Trains with a defence and prints the test accuracy |
| `digitguard benchmark data/ --plot` | Compares all attacks and defences |
| `digitguard contest data/` | Runs the fixed-label track, scored by recovery rate |

`audit --fail-above 0.10` exits with status 3 when more than 10 % of the samples are flagged, so a CI job can block a suspicious dataset.

From Python:

```python
from digitguard import audit_dataset, load_dataset

dataset = load_dataset("fixed.npz")  # arrays "images" (n, h, w) and "labels" (n,)
report = audit_dataset(dataset)
print(report.summary())
print(report.ranking()[:10])  # most suspicious samples first
```

## How the audit works

1. Each image is compared with its 15 nearest neighbours in a 40-dimensional PCA space. Samples whose label matches the neighbours' majority form a provisional trusted set.
2. The neighbour vote is repeated with trusted voters only. Separately, five neural networks are trained on trusted samples, and each predicts the fold it did not see.
3. If both views name the same other class, the sample is relabelled. If only one objects, it is dropped.
4. The final network is trained on the repaired set with generalised cross-entropy.

The fixed-label track (`contest`) follows the rules of a course competition in which labels may not be changed. It replaces a suspicious *image* with a trusted image of the same label, protects classes that shrank, and adds affine-augmented copies.

## Results

Mean test accuracy in % over 3 seeds: 10,000 MNIST training images, 10,000 test images, 40 % of the training set modified.

| Defence | Clean data | random_flip | pair_flip | boundary_flip | blend |
|---|---|---|---|---|---|
| none | **95.40** | 87.98 | 64.25 | 74.98 | 91.61 |
| knn_filter | 94.47 | **93.21** | 85.75 | 90.94 | 91.89 |
| robust_loss | 94.34 | 92.46 | 77.83 | 84.28 | 91.18 |
| audit_repair | 93.76 | 92.72 | **91.07** | **92.19** | **91.99** |

![Accuracy against budget](docs/results/accuracy.png)

All runs are in [`docs/results/results.csv`](docs/results/results.csv). The design was tuned on a separate validation split of the MNIST training files.

## Limits

- On clean data, `audit_repair` costs 1.6 points of accuracy and flags about 6 % of the samples. Unusual handwriting looks suspicious, so review the flagged samples before you delete them.
- At budgets of 20 % or less, the simpler `knn_filter` is usually as good or better.
- Targeted backdoors (hidden triggers) are neither simulated nor specifically detected.
- The neighbour search compares all pairs, so time grows with the square of the dataset size.

## Tests

```bash
python -m pytest
```

The tests use synthetic digits and need no download.

## Use of AI

The code, tests and documentation were written with the assistance of Claude Opus 5.6 (Anthropic).

## References

- C. Northcutt, L. Jiang, I. Chuang, "Confident learning: Estimating uncertainty in dataset labels", *JAIR* 70, 2021.
- Z. Zhang, M. Sabuncu, "Generalized cross entropy loss for training deep neural networks with noisy labels", *NeurIPS*, 2018.
- A. Paudice, L. Muñoz-González, E. Lupu, "Label sanitization against label flipping poisoning attacks", *ECML PKDD Workshops*, 2018.

## License

MIT, see [LICENSE](LICENSE).
