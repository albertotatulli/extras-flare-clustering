# Can unsupervised clustering find stellar X-ray flares?

An **unsupervised learning** analysis of 13,855 variable X-ray sources observed by ESA's **XMM-Newton** telescope and characterized by the **EXTraS** project. The goal is to test whether a pipeline that never sees the labels (PCA, DBSCAN, k-Means) can recover the distinction between **stellar flares** and other kinds of X-ray variability.

Final project for the course *Laboratory of Machine Learning for the Empirical Sciences*, IUSS Pavia (A.Y. 2025/26).

---

## Scientific context

### XMM-Newton

[XMM-Newton](https://www.cosmos.esa.int/web/xmm-newton) (X-ray Multi-Mirror Mission) is ESA's flagship X-ray observatory, launched on 10 December 1999 on an Ariane 5. It flies on a highly elliptical 48-hour orbit (from about 7,000 to 114,000 km of altitude), which keeps it outside the Earth's radiation belts for about 40 hours per orbit and allows **long, uninterrupted observations**: exactly what is needed to study how sources vary in time.

Each of its three X-ray telescopes feeds a CCD camera of the **European Photon Imaging Camera (EPIC)**: two EPIC-MOS cameras and one EPIC-pn camera, sensitive in the soft X-ray band (roughly 0.1-12 keV). Besides the target of each pointing, every EPIC observation also detects hundreds of *serendipitous* sources in the field of view, so over more than 25 years the archive has accumulated an enormous sample of X-ray sources.

### The EXTraS project

[EXTraS](https://extras.inaf.it) (*Exploring the X-ray Transient and variable Sky*) was an EU FP7 project, led by INAF-IASF Milano with IUSS Pavia, CNR-IMATI, the University of Leicester, MPE and ECAP, that **systematically extracted the time-domain information** buried in the whole EPIC archive ([De Luca et al. 2021](https://arxiv.org/abs/2105.02895)). For hundreds of thousands of sources it searched for aperiodic variability, periodic signals and fast transients, and released all the results in a public database.

Each light curve is summarized by a set of numerical features: global statistics (standard deviation, median absolute deviation, amplitude, ...) and the best-fit parameters of simple phenomenological models (constant, linear and quadratic trends, flares, dips, eclipses), with their uncertainties.

### Stellar flares and the labels

Stellar X-ray flares are sudden brightenings of a star's corona, powered by the release of magnetic energy, with a fast rise and a slower decay. [Pasquato et al. (2026)](https://doi.org/10.1051/0004-6361/202553826) visually inspected EXTraS light curves, labelled them as **flare (`Y`)**, **non-flare (`N`)** or **not assigned (`-`)**, and trained a supervised classifier to build a catalog of X-ray stellar flares.

The dataset contains two label columns: `STAR_FLARE` (stellar flares only, the target of the paper) and the broader `FLARE` (stellar and non-stellar flares). This project uses the `FLARE` label: of its 1,063 `Y` labels, 953 are stellar flares and 110 are non-stellar.

### Why unsupervised?

This project asks the **opposite question**: is the structure already there? Can we recover it without supervision? Every step of the pipeline (scaling, dimensionality reduction, outlier detection, clustering) is fitted **without the `FLARE` column**, which is dropped at the very beginning. The labels come back only at the end, as an *external* validation: if the clusters found blindly correlate with the human annotations, then the feature space naturally separates flares from other kinds of variability.


---

## Method

### 1. Standardization

The 107 features span very different scales (fluxes, times, errors), so each feature $j$ is standardized:

$$
z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}
$$

### 2. PCA and dimensionality reduction

PCA diagonalizes the sample covariance matrix of the standardized data $Z$:

$$
\Sigma = \frac{1}{n-1} Z^\top Z = W \Lambda W^\top, \qquad T = Z W,
$$

where the columns $w_k$ of $W$ are the loading vectors, $\Lambda = \mathrm{diag}(\lambda_1 \ge \lambda_2 \ge \dots)$ and $T$ contains the PC scores. This project chooses the minimum number of components $k^\ast$ as the smallest integer achieving at least 80% of the variance:

```math
k^\ast = \min \left\{ k \;:\; \frac{\sum_{i=1}^{k} \lambda_i}{\sum_{i} \lambda_i} \ge 0.8 \right\} = 22.
```

<p align="center"><img src="figures/pca_scree.png" width="600"></p>

### 3. Exploring the PCA space with `PCAExplorer`

Interpreting a 22-dimensional (or 107-dimensional) PCA space is hard, so I wrote **`PCAExplorer`**, a small reusable class that wraps the PCA output (scores, explained variance ratio, feature names) and provides a toolkit for diagnostic visualizations:

| Method | What it does |
|---|---|
| `plot_3d` | 3D projection on (PC1, PC2, PC3) with custom camera angles, optionally colored by cluster labels |
| `plot_slice_2d` | shows the (PC $i$, PC $j$) plane restricted to a thin slice $c - w/2 \le \mathrm{PC}_k \le c + w/2$ of a third component |
| `plot_slice_3d_and_2d` | the same slice drawn as a transparent box inside the 3D cloud, next to the 2D section |
| `interactive_slice_slider` | **interactive** version (ipywidgets): move the slice along PC $k$ and rotate the 3D view, scanning the cloud layer by layer like a tomography |
| `plot_pc_histogram` | distribution of the scores along one PC, with optional percentile clipping of the bulk and summary statistics (mean, median, standard deviation) |
| `top_features_for_pc` | ranks the original features by $\lvert w_{jk} \rvert$, to interpret what a component measures |
| `plot_scree`, `plot_pc_pairs`, `show_rotation`, `show_explained_variance_ratio` | standard PCA diagnostics |

```python
explorer = PCAExplorer(scores, expl_var_ratio, features)
explorer.interactive_slice_slider(i=1, j=2, k=3, width=0.7, clip_to_bulk=True)
explorer.plot_pc_histogram(pc_to_plot=1, bins=50)
explorer.top_features_for_pc(R, pc_to_plot=1, top_n=15)
```

<p align="center">
  <img src="figures/slice_3d.png" height="380">
  <img src="figures/slice_2d.png" height="380">
</p>

*Example output of `interactive_slice_slider`.*

The slices are a way around the main limitation of PCA scatter plots: points that overlap in a 2D projection can be far apart along other components. `PCAExplorer` is what revealed the first key fact about this dataset: the score distributions have **extremely long tails**. Along PC1, almost all sources lie within a few units of zero, but some reach scores of almost 200. This called for a search of the outliers.

<p align="center"><img src="figures/pc1_histogram.png" width="750"></p>

<p align="center"><img src="figures/pc1_histogram_bulk.png" width="750"></p>

### 4. Outlier detection with DBSCAN

DBSCAN groups points in dense regions. A point $x$ is a *core point* if its $\varepsilon$-neighbourhood contains at least $\mathrm{minPts}$ points,

$$
\lvert N_\varepsilon(x) \rvert \ge \mathrm{minPts}, \qquad N_\varepsilon(x) = \{ y : \lVert x - y \rVert \le \varepsilon \},
$$

clusters are chains of core points within $\varepsilon$ of each other, and points reachable from no core point are labelled **noise**. DBSCAN is run on the 22 PC scores, both because density estimation in 107 dimensions suffers from the curse of dimensionality and for computational cost.

To choose $\varepsilon$ I follow Ester et al. (1996): for each point compute the distance $d_k(x)$ to its $k$-th nearest neighbour ($k = \mathrm{minPts} = 44$), sort these distances and look for the "elbow" of the curve. The elbow is located automatically, in the spirit of the Kneedle algorithm, as the point of the sorted curve $(x_i, y_i)$ farthest from the chord joining its endpoints:

$$
i^\ast = \arg\max_i \frac{\lvert (y_n - y_0)\, x_i - (x_n - x_0)\, y_i + x_n y_0 - y_n x_0 \rvert}{\sqrt{(y_n - y_0)^2 + (x_n - x_0)^2}}, \qquad \varepsilon = y_{i^\ast},
$$

and then refined by hand on a zoomed plot.

### 5. DBSCAN parameter scan

To check whether density-based clustering can find more than one cluster, DBSCAN is run on a grid of $26 \times 26 = 676$ pairs $(\varepsilon, \mathrm{minPts})$, with $\varepsilon \in [2, 27]$ and $\mathrm{minPts} \in [5, 30]$, recording the number of clusters and the noise fraction for each.

### 6. Effect of the outliers on PCA

After removing the outliers, PCA is refitted and the stability of each principal direction is measured by the cosine between old and new loading vectors:

$$
\lvert \cos \vartheta_j \rvert = \lvert \langle w_j^{\mathrm{old}}, w_j^{\mathrm{new}} \rangle \rvert .
$$

Since components with nearly degenerate eigenvalues can rotate into each other, the full similarity matrix $S = \lvert W_{\mathrm{old}}^\top W_{\mathrm{new}} \rvert$ is also used to match each new component with its closest old one.

### 7. k-Means

On the cleaned data, k-Means with $K = 2$ minimizes the within-cluster sum of squares

$$
\min_{C_1, C_2} \sum_{k=1}^{2} \sum_{x \in C_k} \lVert x - \mu_k \rVert^2 ,
$$

and the quality of the partition is measured by the mean silhouette coefficient, where $a(i)$ is the mean distance of point $i$ to its own cluster and $b(i)$ to the other one:

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}} \in [-1, 1] .
$$

The two clusters are then characterized by the symmetric relative difference of the feature means, $\mathrm{rel\_diff}_j = \dfrac{\lvert m_{0j} - m_{1j} \rvert}{\tfrac12 \left( \lvert m_{0j} \rvert + \lvert m_{1j} \rvert \right)}$.

### 8. Validation against the labels

Only at this point the `FLARE` labels are brought back, to compute conditional probabilities such as $P(\mathrm{flare} \mid \text{cluster})$ and $P(\text{cluster} \mid \mathrm{flare})$.

---

## Results

**DBSCAN finds essentially a single dense cluster.** With the parameters suggested by the k-distance plot, the data form one dense cloud plus a few outliers. Across the whole grid, the few cells with two or more clusters correspond either to a high noise fraction (small $\varepsilon$) or to tiny secondary clusters (less than 0.1% of the data).

<p align="center"><img src="figures/dbscan_grid.png" width="550"></p>

<p align="center"><img src="figures/dbscan_grid_zoom.png" width="800"></p>

**Thirty outliers are enough to distort the PCA.** After removing them, $\lvert \cos\vartheta_j \rvert$ is well below 0.5 for most components. The similarity matrix shows that the old PC1, dominated by the outliers, is demoted to PC7, while the old PC2-PC8 become the new leading components.

**k-Means with K=2 partially recovers the flare / non-flare split** (silhouette score 0.37, i.e. moderate separation):

| Group | Sources | Share of dataset | $P(\mathrm{flare} \mid \mathrm{group})$ | $P(\mathrm{group} \mid \mathrm{flare})$ |
|---|---:|---:|---:|---:|
| K0 | 11,795 | 85.1% | 2.9% | 32.0% |
| K1 | 2,030 | 14.7% | **35.5%** | **67.7%** |
| DBSCAN outliers | 30 | 0.2% | 10.0% | 0.3% |

The baseline flare fraction is $P(\mathrm{flare}) = 7.7\%$. Cluster K1 is about **4.6 times richer in flares** than the average and contains **two thirds of all flares**, although no label was ever used to build it. The numbers are consistent with Bayes' theorem:

$$
P(\mathrm{K1} \mid \mathrm{flare}) = \frac{P(\mathrm{flare} \mid \mathrm{K1})\, P(\mathrm{K1})}{P(\mathrm{flare})} = \frac{0.3547 \cdot 0.1465}{0.0765} \approx 0.68 .
$$

Feature by feature, K1 collects sources with much larger variability (standard deviation, amplitude) and larger parameters of the fitted flare, dip and eclipse models, often one or two orders of magnitude above K0: K1 is the "strongly variable" cluster, and flares are a large part of it.

<p align="center"><img src="figures/kmeans_vs_ground_truth.png" width="800"></p>

*k-Means regions (background), cluster membership and ground-truth labels, projected on the first three principal components.*

<p align="center"><img src="figures/kmeans_flare_vs_nonflare.png" width="800"></p>

---

## Limitations and future work

- The separation is moderate: K1 is richer in flares but still mostly made of non-flares. This is an exploratory result, not a classifier.
- Classical PCA is very sensitive to a handful of extreme points: robust PCA would be a natural next step.
- k-Means assumes roughly spherical clusters of similar size, which these data clearly do not have.
- Next steps: re-run k-Means with the outliers included, study the silhouette score as a function of $K$, and repeat the analysis with more components (31 components for 90% of the variance).

---

## Data

The `data/` folder contains the files used in the notebook, **redistributed with the permission of the authors** of [Pasquato et al. (2026)](https://doi.org/10.1051/0004-6361/202553826). The light-curve features are short-term aperiodic variability parameters from the [EXTraS Public Data Archive](https://extras.inaf.it); the visual flare labels were produced by the authors of Pasquato et al. (2026).

> **Note.** These files are the version of the data that was available during the course (A.Y. 2025/26) and are not final: the dataset has since been updated by the authors. They are included only to make this notebook reproducible. For the updated data, refer to the catalogue associated with Pasquato et al. (2026), available at the CDS as [J/A+A/708/A224](https://cdsarc.cds.unistra.fr/viz-bin/cat/J/A+A/708/A224) (stellar flare labels in the column `TrainFlare`).

### Two datasets

The analysis was carried out in two steps:

1. **Exploratory analysis on a reduced dataset** of about 4,500 sources, containing only a subset of the EXTraS features and no ground-truth labels.
2. **Full analysis on the complete dataset** of 13,855 sources, kindly provided by the authors of Pasquato et al. (2026), which includes the manual flare labels.

To compare the two analyses on the same footing, the features of the complete dataset that are not present in the reduced one were dropped, leaving 107 features. The only feature of the reduced dataset missing from the complete one, `RESCALED_MEDIAN`, is a derived quantity computed from other columns and was not reconstructed. The notebook contains the analysis of the complete dataset. The results obtained on the reduced one are quoted in the text for comparison.

```
data/
├── all_data.csv   # complete dataset: features + identifiers + FLARE / STAR_FLARE labels
└── reduced_data.csv           # reduced dataset (used only to select the common features)
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook extras_flare_clustering.ipynb
```

The data are already in `data/`, so the notebook runs as is. It also runs on Google Colab (see the first code cell to point `DATA_DIR` to Google Drive). The full DBSCAN grid scan is slow, so it is commented out in the notebook and its results are read from a cache in `cache/`.

## Repository structure

```
├── extras_flare_clustering.ipynb   # full analysis, with comments and discussion
├── data/                           # datasets (see Data)
├── figures/                        # figures used in this README
├── requirements.txt
└── README.md
```

## References

- A. De Luca et al., *The EXTraS project: Exploring the X-ray transient and variable sky*, A&A 650, A167 (2021). [arXiv:2105.02895](https://arxiv.org/abs/2105.02895)
- M. Pasquato et al., *Stellar flare detection in XMM-Newton with gradient-boosted trees*, A&A 708, A224 (2026). [doi:10.1051/0004-6361/202553826](https://doi.org/10.1051/0004-6361/202553826), [arXiv:2509.24954](https://arxiv.org/abs/2509.24954). Code: [m-a-r-i-o/supervised-flare-detection](https://github.com/m-a-r-i-o/supervised-flare-detection); catalogue: CDS [J/A+A/708/A224](https://cdsarc.cds.unistra.fr/viz-bin/cat/J/A+A/708/A224).
- M. Ester, H.-P. Kriegel, J. Sander, X. Xu, *A density-based algorithm for discovering clusters in large spatial databases with noise*, KDD-96 (1996).

## Acknowledgments

Thanks to Prof. Mario Pasquato and the co-authors of Pasquato et al. (2026) for kindly providing the complete labelled dataset and for permission to redistribute it.

This research has made use of data obtained from the EXTraS Public Data Archive v2.0, maintained at INAF-IASF Milano.
