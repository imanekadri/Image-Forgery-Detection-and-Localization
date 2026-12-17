# Dataset Splitting Analysis & Protocol (`CASIA 2.0`)

## 1. Provenance Structure of CASIA 2.0
Every image filename encodes its provenance:
- **Authentic (`Au`):** `Au_<category>_<number>.jpg` (e.g., `Au_ani_00001.jpg` → source `ani00001`).
- **Tampered (`Tp`):** `Tp_<S|D>_..._<source1>_<source2>_<id>.<tif|jpg>` where `S` indicates copy-move (`source_1 == source_2`, 3,265 files; 3,290 have `source_1 == source_2`) and `D` indicates splicing (`source_1` = host/background, `source_2` = donor).
- **Exact Duplicates:** `196` `Au` SHA-256 duplicate groups (`21` spanning different category prefixes) create hidden identity links between filenames.

## 2. Why `nat00032` Exists
When building the undirected provenance graph over all sources:
- Edges connect `source_1 <-> source_2` for every `Tp` image (`1,821` cross-source edges) and `dup_1 <-> dup_2` for exact `Au` duplicates (`196` edges).
- In CASIA 2.0's `0xxxx` numbering series, images were repeatedly cross-spliced pairwise across categories, creating a legitimate transitive connected component (`nat00032` root) containing **`3,892` images (`794 Au + 3,098 Tp`, `907` sources)**.
- Outside `nat00032`, there are:
  - **`876` smaller mixed `(Au+Tp)` components** (`~1,041 Au + 2,013 Tp`, including `980` `2xxxx`, `753` `0xxxx`, `280` `1xxxx` `Tp` images).
  - **`5,459` standalone `Au`-only components** (mostly `5,399` `3xxxx` authentic photos never used in any tampering).

## 3. Comparison of Splitting Strategies

| Strategy | Source Leakage | Non-Giant `Tp` in Train | Trade-off | Decision |
|---|---|---:|---|---|
| Random / Image-level Stratified | **High** (shared `Au`/`Tp` sources across splits) | ~1,409 | Inflates metrics via scene memorization | **Rejected** |
| Naive Graph Cut / Edge Removal | Moderate–High or ~1,400 dropped `Tp` | Variable | Either leaks `source_2` donors or discards ~28% of `Tp` | **Rejected** |
| Old `04` Unstratified Greedy Component Split | **0** | **29** | Starves Train of `2xxxx`/`1xxxx` `Tp` (`99.1%` in `nat00032`), dumps `96.7%` of mixed components into Val/Test | **Rejected** |
| **Corrected Two-Phase Stratified Component Split (`03`)** | **0** | **~480** | Keeps `nat00032` intact in Train (0 leakage) while allocating ~480 diverse non-giant `Tp` + stratified `Au` across Train/Val/Test | **Selected** |

## 4. Remaining Honest Limitation
Because `nat00032` alone comprises `60.6%` of all `Tp` images (`3,098 / 5,111`) and must stay in one split for strict zero transitive source overlap, `train` contains `nat00032` while `validation` and `test` do not. This is an inherent structural property of CASIA 2.0 when enforcing strict component-level isolation.
