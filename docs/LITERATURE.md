# Literature audit: what POLARIS takes, and what it adds

Rule used here: a component is called new only if no paper found does the same thing for the same purpose. "Found" means searches in
Semantic Scholar-type indexes, arXiv listings and the ACL Anthology up to December 2026; absence of evidence is not proof. Entries marked
(abstract) were checked from the abstract or a search excerpt, not from the full text.

## 1. Sky chart + compass

| Prior work | What it does | What is different here |
|---|---|---|
| Contextual parameter generation (Platanios et al., EMNLP 2018) | A network generates all translation weights from a language embedding | We generate only low-rank updates, linearly, so that e = 0 is *exactly* the frozen model |
| MAD-G (Ansell et al., Findings EMNLP 2021), UDapter, Hyper-X, hyper-adapters for MT | Adapters generated from typological features or learned embeddings | Unseen languages need typology vectors or labels there; here a position is found from raw audio |
| EMEA (Wang et al., Findings EMNLP 2021) | Mixes trained adapters at test time by minimising output entropy | Objective is untrained entropy; we *train* a correction to it. EMEA is a baseline (`compass: entropy alone`, `one LoRA per language`) |
| ZGUL (Rathore et al., EMNLP 2023) | Learns to fuse adapters with typology, for tagging | Same difference; text only |
| Test-time training (Sun et al., 2020), MT3 (Bartler et al., 2021) | Adapt weights with a self-supervised loss; MT3 meta-learns the initialisation | We move 16 coordinates, not weights, and train the loss, not the starting point |
| Self-Critique and Adapt (Antoniou & Storkey, NeurIPS 2019) | **Closest idea**: meta-learns a label-free loss by unrolling inner gradient steps | We need no unrolled gradients: the loss is trained only to *order* pairs of adapters; the learned part is a correction to entropy read from the encoder memory; the use is locating a language |
| Conjugate pseudo-labels (Goyal et al., NeurIPS 2022) | Derives the unsupervised loss from the supervised one; a loss meta-learned on the output scores comes out close to entropy | We let the learned part read the encoder memory, which the scores do not reveal, and train it as a residual to entropy |
| DeYO (Lee et al., 2024) (abstract) | Shows entropy is unreliable and adds a hand-designed test of the prediction | Our correction is learned from labelled languages |
| Meta-TTT (Tao et al., 2024), MGG (Deng et al., 2024) (abstracts) | Meta-learn a self-supervised task next to entropy; learn the optimiser | We learn which of two adapter positions translates better given their entropies, without unrolled gradients |
| LiST (Shao et al., 2026) (abstract) | Label-free fusion of a LoRA bank with a hand-designed energy, for text and vision-language models | Our energy is taught on labelled languages; the search space is a linear chart with the frozen model at its origin |
| Loss-prediction modules, quality estimation | Predict the loss of one output | They compare inputs under one model; the compass compares *models* (chart positions) on one input |
| JEPA family (I-JEPA, V-JEPA, LeJEPA/SIGReg) | Latent prediction as a pretraining objective | We show the raw JEPA energy does **not** order adapters (it is near chance), and how to make it do so |

**Claimed as new:** (a) teaching a latent prediction energy to *correct* the decoder's entropy, with a pairwise order loss over positions in a linear adapter chart
whose origin is the frozen model, so that the sum orders positions as the translation loss does; (b) using it to place a language from unlabelled speech alone.

## 2. Chart parallax

| Prior work | What it does | What is different here |
|---|---|---|
| Confidence, entropy, FixMatch-type thresholds; self-training for speech translation (Pino et al., 2020) | One look, one score per hypothesis | Several positions of the language chart propose, and all of them judge every proposal |
| Unsupervised quality estimation with Monte-Carlo dropout (Fomicheva et al., 2020); uncertainty-aware self-training (SeqUST, 2023) | Random perturbation of the network | The moves stay inside a low-dimensional chart of languages, and the error is learned from the shift. The direction of the move does not matter: random moves inside the chart did as well in the synthetic study |
| LoRA ensembles (Wang et al., 2023); ensemble diversity for self-training (Odonnat et al., 2023) | Several separately trained members | One set of weights; members are positions of one linear chart, so they cost no training or storage |
| Perturbation-based quality estimation (Dinh and Niehues, 2023) | Perturbs the input and compares outputs | Perturbs the adapter and compares likelihoods |
| Adapter teachers for unlabelled languages (USM, 2023) | One adapter labels new languages | The teacher is located per language, then checked from its neighbours |
| Conformal risk control (Angelopoulos et al., 2022) | Calibrated thresholds | Used as is, per language, with that language left out of the risk model |

**Claimed as new:** moving a speech translation model inside an adapter chart, and learning from the shift of the likelihoods, on labelled
languages placed as if they were new, which pseudo-label to pick and whether to admit it. We found no paper that does this; the search was not exhaustive.

## 3. Layer ledger (analysis, not claimed as new in principle)

Integrated gradients / Aumann-Shapley attribution over adapter scales has very recent relatives, as have layer-wise adapter studies. Ours differs only in that the
integration path is meaningful (the ray from the frozen spine to the language in the chart), completeness is reported, and every claim is
tested by removing layers.

## 4. Published systems on comparable tasks

The comparison table of the paper is generated from `LITERATURE` in `src/90_report.py`. Protocols differ (languages averaged, text
normalisation, training data), so the only controlled comparison is against the frozen spine and its cascade, which the notebook runs itself on the same files.
