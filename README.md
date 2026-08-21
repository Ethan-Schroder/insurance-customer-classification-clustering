# Insurance Customer Segmentation: Classification vs. Clustering

A comparison of supervised and unsupervised learning on a 5-class insurance
customer segmentation problem: five classifier families are tuned and
evaluated across two feature representations and three class-balancing
strategies, then K-Means and hierarchical clustering are run on the same
features — without the labels — to see how much of that segmentation
structure emerges on its own.

This started as coursework for the Data Mining module of an MSc in Data
Science at the University of East Anglia, and has been reworked here as a
standalone project: the notebooks re-executed and their figures fixed so
they actually render on GitHub, a portable environment file added, and the
kernel/setup metadata cleaned of leftover references to an unrelated
project.

A full write-up of the methodology, derivations, and figures is in
[`docs/Report.pdf`](docs/Report.pdf) (source: `docs/Report.tex`).

## Pipeline

```mermaid
flowchart TB
    A[Insurance_Data.csv — CoIL 2000 benchmark]
    A --> B[01: Data exploration & preprocessing]
    B --> C[(Exported train/test splits: contribution / count x original / SMOTE / under / hybrid)]
    C --> D[02: Classification — KNN, SVM, Decision Tree, Random Forest, Keras MLP]
    C --> E[03: Clustering — K-Means, hierarchical]
    D --> F[Model comparison + SHAP]
    E --> G[ARI / AMI vs Customer_Type]
```

`01` is the only notebook that touches the raw data — it audits, cleans,
encodes, and exports everything `02` and `03` read from `datasets/`, so
they can be run independently of each other once `01` has been run once.

## Results

**SVM was the clear winner on classification** — 97.6–98.1% weighted F1
across every balancing strategy and dataset variant, well ahead of Random
Forest (95.4%), the Keras MLP (94.9–95.1%), the Decision Tree
(91.0–91.1%), and KNN, which trailed the field (83.6–92.3%) and was the
most sensitive to which balancing strategy was used. Every SVM grid search
independently chose a linear kernel, suggesting the five segments are
close to linearly separable in this feature space.

**Demographic and household features carry almost all of the predictive
signal; insurance-product features carry almost none** — a conclusion
reached independently four different ways: mutual information in `01`,
permutation importance for the tree-based models, SVM's learned
coefficients, and clustering AMI scores in `03`.

**Clustering recovers the general shape of the segmentation, not a precise
reconstruction of it.** The best unsupervised result (K-Means on the full
personal + policy-count features, k = 5) reached AMI = 0.333 — a moderate,
not strong, match, consistent with `Customer_Type` having been constructed
from a rule- or score-based combination of demographic fields rather than
existing as a natural Euclidean cluster structure. Rural & Low-income
(43% of customers) was the easiest segment to recover, reaching 93–100%
cluster purity in the best cases.

## Repository structure

```
notebooks/
  01_data_exploration_and_preprocessing.ipynb
  02_classification.ipynb
  02_classification_executed.ipynb   # pre-run version with outputs, for quick viewing
  03_clustering.ipynb
datasets/
  Insurance_Data.csv                 # raw data
  {contribution,count}_{original,smote,under,hybrid}_train.csv
  {contribution,count}_test.csv      # 01's exported splits, read by 02 & 03
docs/
  Report.pdf / Report.tex            # full write-up
  data_dictionary.pdf                # field-level definitions for the raw data
  references.bib
  figures/                           # figures referenced by the report
```

## Setup

Requires Python 3.11.

```bash
git clone https://github.com/Ethan-Schroder/insurance-customer-classification-clustering.git
cd insurance-customer-classification-clustering
python -m venv .venv && source .venv/bin/activate   # .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Running the notebooks

Run in order — `01` builds the datasets that `02` and `03` both depend on:

```bash
jupyter notebook notebooks/
```

`02_classification_executed.ipynb` is a pre-run copy of `02` if you just
want to read the results without re-running the (fairly slow) SVM grid
searches yourself.

## Known limitations

**Class imbalance is handled two different ways across model families.**
KNN and SVM address it via resampling (SMOTE, random under-sampling,
hybrid); the Decision Tree, Random Forest, and Keras MLP use
`class_weight='balanced'` on the untouched split instead. Both are
legitimate approaches, but using different ones for different models
rather than being consistent throughout is a real methodological
inconsistency inherited from the original coursework notebook — kept as-is
and documented rather than silently "fixed", since changing it would be a
bigger methodological change than a cleanup pass should make unilaterally.

**SHAP is only computed for one configuration per model family**, not
every balancing strategy — `KernelExplainer` is model-agnostic and
correspondingly expensive (thousands of model evaluations per explained
sample), so it's run on a small background set and a handful of test
points rather than exhaustively.

**Permutation importance and SHAP for the Keras MLP use reduced
repeats/samples.** A neural net's `.predict_proba` is one forward pass per
call, far slower than a tree lookup, so both are scoped down to complete
in reasonable time — widen them if reproducing this with time to spare.

## Notes on the rework

The original coursework version of `03_clustering.ipynb` called Plotly's
default interactive renderer, which embeds the ~4.5MB `plotly.js` bundle
inline in the notebook's own JSON on the first figure — and since GitHub
strips `<script>` tags from notebook outputs for security, none of those
figures ever actually rendered there. This version sets
`pio.renderers.default = "png"` and re-executes the notebook so every
figure is a small static image instead: 8.7MB → 2.25MB, and it now
displays correctly everywhere. This version also:

- renames the kernelspec from `gbpusd-prod` — copied over from an
  unrelated project — to the portable `python3`, since a notebook that
  only opens if you happen to have someone else's exact conda
  environment name installed isn't reproducible for anyone else;
- adds `requirements.txt`, which didn't exist in the original version,
  with `kaleido` pinned to `0.2.1` specifically — newer releases split
  Chrome out as a separate runtime dependency, while `0.2.1` bundles its
  own Chromium and installs with no extra step.
