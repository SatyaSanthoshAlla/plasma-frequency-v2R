# Method novelty check: ML prediction of 2D plasma frequency

Checked 19 Dec 2026 against the manuscript uploaded today. I used web search, Crossref keyword sweeps and the reference lists of two 2D-ML reviews.

## Answer

I found **no published ML prediction of the 2D plasma frequency, or of its x/y components, for monolayers.** That includes work trained on C2DB. Every ML plasma or Drude frequency work I found deals with **bulk 3D metals and a single scalar value** (the average of the diagonal, or the trace). The intro's sentence "machine-learning prediction of the 2D plasma frequency and its two in-plane components has not yet been reported" stands. The hybrid GNN plus gradient-boosting architecture is **not new on its own**, so don't claim it as a first.

## Closest prior work

### ML of plasma or Drude frequency (bulk only)

- [Shapera 2022](https://doi.org/10.1002/adom.202200158), already ref. [24]. Read via the DNB repository copy.
  - Predicted bulk ωp with ML, as well as plasmonic quality factors, for 970 DFT metals from Materials Project.
  - ωp test MAE was about 1.0 eV, using composition and symmetry descriptors.
  - Screened 7,445 candidates.
  - Reduces the ωp tensor to the mean of its diagonal.
  - No 2D materials.
  - **Two fixes for the manuscript:**
    - The intro says they predicted quality factors only. They also predicted ωp itself.
    - The intro says "random forests". The full text I read says they chose an AdaBoosted decision tree regressor (depth 6) over other scikit-learn methods, while the abstract page says random forest. Check the paper before you finalise the wording.
- [Großmann 2026](https://doi.org/10.1103/wv8r-7zr1), already ref. [25]. Read in its arXiv version.
  - A GNN (OptiMetal) trained on about 201k bulk intermetallics.
  - Predicts the interband dielectric function plus a **rotationally averaged scalar** Drude frequency, Tr(ω_D²)/3.
  - Non-magnetic, bulk only. No 2D materials or C2DB.

### DFT high-throughput plasmonics (not ML)

- [Gjerding 2017](https://doi.org/10.1038/ncomms15133): DFT screening of layered metals for low-loss plasmonics.
- [Prandini 2019](https://doi.org/10.1038/s41524-019-0266-0) (not read in full): Drude and interband optics of bulk metals.
- C2DB itself ([Haastrup 2018](https://doi.org/10.1088/2053-1583/aacfc1) (not read in full)) is the source of the 2D ωP labels.

### ML of optics or other properties for 2D materials (no plasma frequency)

- [Dau 2023](https://doi.org/10.1038/s41598-023-31928-7): RF, GB and XGB on C2DB descriptors, for band gap and work function only.
- [Zhang 2021](https://doi.org/10.1371/journal.pone.0255637) (not read in full), ref. [22]: C2DB band gaps.
- [Klimova 2026](https://doi.org/10.1021/acsnano.5c10644) (not read in full): a materials-informatics framework for high-refractive-index 2D materials. Worth citing as recent 2D optics ML, and worth a quick look to confirm it doesn't cover metals or Drude response.
- Optical-spectra GNNs for bulk materials: [Hung 2024](https://doi.org/10.1002/adma.202409175) (not read in full), ref. [23], and [Grunert 2024](https://doi.org/10.1103/PhysRevMaterials.8.L122201), which covers semiconductors only with no Drude term.
- Reviews of ML for 2D materials ([Lu 2024](https://doi.org/10.1002/advs.202305277); [Mishchenko 2026](https://doi.org/10.1039/d5dd00155b)) list no ML plasma-frequency, Drude or plasmonic work for 2D materials in the parts I could read.

### Hybrid GNN plus gradient boosting (prior art exists)

- [Aydın 2026](https://doi.org/10.1021/acs.jcim.6c00365): CGCNN, SchNet and MEGNet embeddings (PCA-reduced) plus each model's predicted gap, concatenated with Magpie and other tabular descriptors. These are fed to XGBoost, LightGBM and CatBoost, then stacked. Target is the band gap of about 136k bulk Materials Project crystals. **This is the closest architecture to ours.**
- [Deng 2021, XGraphBoost](https://doi.org/10.1021/acs.jcim.0c01489) (not read in full): GNN-extracted features fed to gradient boosting, for molecules.
- [Ting 2026](https://arxiv.org/abs/2612.11173) (arXiv preprint, Dec 2026): frozen crystal-GNN embeddings fused with another model's embedding. Classification tasks on JARVIS, not plasma frequency.

## How this work differs, and safe wording

What is new here, as far as I can find:
1. The target is the **2D** plasma frequency (the √q-dispersion coefficient, in eV Å^½) of monolayers, not bulk ωp.
2. It is **direction-resolved**. ωP,x and ωP,y are predicted separately, along with the anisotropy |A|. Earlier ML work averaged the tensor to a scalar.
3. It is trained on **C2DB** and applied to the 9,572 unlabelled C2DB monolayers.
4. It **jointly handles the zero (non-metallic) class**, reaching 96.6/96.1% classification accuracy alongside the regression.

Suggested sentence:

> "Previous machine-learning studies of plasma or Drude frequencies have addressed bulk metals and predicted a single, rotationally averaged value [24, 25]. To our knowledge, machine-learning prediction of the 2D plasma frequency of monolayers, resolved into its two in-plane components, has not been reported."

For the architecture, write something like "building on hybrid schemes that combine graph-network embeddings with gradient-boosted trees [Aydın 2026]" rather than presenting the hybrid itself as new.

## Minor

Crossref shows no retraction or notice for ref. [33] (Cui 2024, Chem. Sci.). However, a ResearchGate record titled "WITHDRAWN: Machine Learning-Assisted High-Throughput Screening of Transparent Organic Light-Emitting Diodes Anode Materials" turned up in a search. It is probably a withdrawn preprint and not the journal article, but it's worth a quick look.

Coverage: The search used web search and Crossref. I did not search Scopus, Web of Science or Google Scholar, so a recent conference paper could be missing. The papers I read came to me as an automatic summary of their full text, so check exact numbers against the paper before reusing them. Preprints from the last few weeks may be missing, and I can search arXiv directly if you need that.
