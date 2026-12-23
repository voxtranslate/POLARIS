# Literature audit: what POLARIS takes, and what it adds

Rule used here: a component is called new only if no paper found does the same thing for the same purpose. "Found" means searches in
Semantic Scholar-type indexes, arXiv listings and the ACL Anthology up to December 2026; absence of evidence is not proof. Entries marked
(abstract) were checked from the abstract or a search excerpt, not from the full text.

## 1. Sky chart + compass

| Prior work | What it does | What is different here |
|---|---|---|
| Contextual parameter generation (Platanios et al., EMNLP 2018) | A network generates all translation weights from a language embedding | We generate only low-rank updates, linearly, so that e = 0 is *exactly* the frozen model |
| MAD-G (Ansell et al., Findings EMNLP 2021), UDapter, Hyper-X, hyper-adapters for MT | Adapters generated from typological features or learned embeddings | Unseen languages need typology vectors or labels there; here a position is found from raw audio |
| EMEA (Wang et al., Findings EMNLP 2021) | Mixes trained adapters at test time by minimising output entropy | Objective is untrained entropy; we *train* the objective. EMEA is a baseline (`energy replaced by entropy`, `one LoRA per language`) |
| ZGUL (Rathore et al., EMNLP 2023) | Learns to fuse adapters with typology, for tagging | Same difference; text only |
| Test-time training (Sun et al., 2020), MT3 (Bartler et al., 2021) | Adapt weights with a self-supervised loss; MT3 meta-learns the initialisation | We move 16 coordinates, not weights, and train the loss, not the starting point |
| Self-Critique and Adapt (Antoniou & Storkey, NeurIPS 2019) | **Closest idea**: meta-learns a label-free loss by unrolling inner gradient steps | We need no unrolled gradients: the loss is trained only to *order* pairs of adapters; the critic is a JEPA prediction error; the use is locating a language |
| Conjugate pseudo-labels (Goyal et al., NeurIPS 2022) | Derives the right unsupervised loss from the supervised one | Analytic and for classifiers |
| Loss-prediction modules, quality estimation | Predict the loss of one output | They compare inputs under one model; the compass compares *models* (chart positions) on one input |
| JEPA family (I-JEPA, V-JEPA, LeJEPA/SIGReg) | Latent prediction as a pretraining objective | We show the raw JEPA energy does **not** order adapters (it is near chance), and how to make it do so |

**Claimed as new:** (a) teaching a JEPA prediction energy, with a pairwise order loss over positions in a linear adapter chart whose origin is
the frozen model, to agree with the translation loss; (b) using it to place a language from unlabelled speech alone.

## 2. Parallax gate

| Prior work | What it does | What is different here |
|---|---|---|
| Confidence, entropy, FixMatch-type thresholds; pseudo-label filtering for speech translation | One score per hypothesis | Uses several translations of the same audio jointly |
| Round-trip and agreement filters (Al-Shedivat & Parikh, 2019, for agreement as a training objective) | Agreement between views counts as evidence | Views come from one model and fail together. We estimate that error correlation and discount it |
| Multi-pivot ensembling (Mohammadshahi et al., 2023: averaging pivots can increase hallucination) | Averages output distributions | We triangulate a *meaning vector* by generalised least squares and use the misfit as a risk signal |
| Conformal risk control (Angelopoulos et al., 2022) | Calibrated thresholds | Used as is, but per language with the language left out of the risk model |

**Claimed as new:** generalised-least-squares triangulation of a sentence meaning from correlated pivot translations, with a Kronecker error
covariance estimated on held-out gold data, used to choose among n-best translations and to gate pseudo-labels at a calibrated risk.

## 3. Layer ledger (analysis, not claimed as new in principle)

Integrated gradients / Aumann-Shapley attribution over adapter scales has very recent relatives, as have layer-wise adapter studies. Ours differs only in that the
integration path is meaningful (the ray from the frozen spine to the language in the chart), completeness is reported, and every claim is
tested by removing layers.

## 4. Published systems on comparable tasks

The comparison table of the paper is generated from `LITERATURE` in `src/90_report.py`. Protocols differ (languages averaged, text
normalisation, training data), so the only controlled comparison is against the frozen spine and its cascade, which the notebook runs itself on the same files.
