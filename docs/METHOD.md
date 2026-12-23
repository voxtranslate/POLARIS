# How POLARIS works

```
speech -- frozen conformer (+ chart adapters) --+                         +--> text in ~96 languages --> speech (MMS-TTS)
text   -- frozen text encoder (+ adapters) -----+--> decoder memory ------+
image  -- frozen SigLIP 2 + small bridge -------+        |                +--> image (optional)
                                                 JEPA hub (K tokens)
```

**Why not DeepSeek/Qwen as the spine, as the first blueprint proposed?** Models that fit on two T4s are weak in Yoruba, Shona or Luo, and a
speech path would have to be learned from about 10 h per language. SeamlessM4T v2 large already hears or writes most of the labelled languages,
fits in half precision, and lets all three modalities meet in the decoder memory. The blueprint's five phases and exit gates are kept.

## Stages

| Stage | Trains | Data | Exit gate (`history.json`) |
|---|---|---|---|
| A hub warm-up | pooler, predictor | labelled speech + parallel text | effective rank of the hub |
| B bridge | chart adapters, positions, hub | labelled speech | best valid chrF++ on labelled languages is kept |
| K compass | compass pair only, all else frozen | pairs of chart positions on labelled speech | pairs ordered correctly |
| C1, C2 label-free rounds | as B, lower learning rate | half gold, half admitted pseudo-labels | labelled languages lose < 1 chrF++ (else B is restored) |
| V photos | image bridge only | COCO | CIDEr on held-out photos |

## The chart
`dW_l(e) = B_l diag(H_l e) A_l`, `e` in R^16. `e = 0` gives the frozen spine exactly, so high-resource languages are served without any change.

## The compass
`E(e; x) = w1 * H(e; x) + w2 * J(e; x)`. `H` is the decoder's token entropy at `e` along the text the model writes for the audio at the centre of the chart. `J` is the cosine error
when the masked utterance predicts the code of the whole utterance, both encoded with the adapter at `e`. For pairs `e0, e1` drawn in the chart, labels give `dL`; the latent pair and the two
weights are trained with `softplus(-sign(dL) dE)`, weighted by `|dL|`. Pairs that entropy already orders correctly give little gradient, so the latent part learns the correction. For a new
language: coarse look at the centre and the anchors, then gradient descent on the mean energy over `e`, with a weak Gaussian prior.
If `|E - (aL + b)| <= eps` on the searched set (`a > 0`), the position found loses at most `2 eps / a` against the best one.

## The parallax gate
Viewpoints: the position `e` of the language and `e + eta (a_v - e)` for its nearest labelled neighbours `a_v`. Each viewpoint translates the audio, and each scores
every proposal `c` with its mean token negative log-likelihood `l_v(c)`. Evidence: `l_0`, mean / min / max of the side views, their standard deviation, and the
posterior of `c` averaged over viewpoints. A ridge regression maps it to the error `1 - chrF/100`; it is fitted on calibration sentences, with the labelled languages placed
where the compass puts them when treated as new, and never looking from their own trained position. Ridge strength and threshold come from predictions for languages left out
of the fit, and the threshold must hold for the worst of them. The same rule can decode at test time ("parallax decoding").

An earlier version triangulated a meaning vector from translations into several pivot languages by generalised least squares. In the controlled world it ranked pseudo-labels no
better than plain confidence, so it was replaced.

## Data rules
* Official FLEURS splits, sentence-disjoint across languages (checked at every start). 6 % of training *sentences* are kept for calibration.
* Label-free languages: transcripts and translations are never read by training or by any decision. They are read afterwards to measure the gate.
* Unseen languages: nothing is downloaded but the test split. A third of its sentences (audio only) places the language and is then excluded from its score.

## Initialisation

No trainable weight starts at zero. The chart position `e = 0` gives the frozen spine for any value of the adapters, so the zero `B` of the original LoRA recipe is not needed, and it would block the first gradients of `A`, `H` and `E`.

| Weights | Start |
|---|---|
| adapter `A`, linear layers | Kaiming uniform |
| attention projections | Xavier uniform |
| adapter `B`, output layer of the hub feedback | normal, 0.02 / sqrt(2 x adapted layers in the tower) |
| tokens, queries, position embeddings, mask token | normal, 0.02 |
| `H`, `E`, hub feedback `H` | first axis 1, the others small and normal |
| biases | uniform (linear layers) or 0 (attention, normalisation) |

The hub feedback is multiplied by a linear function of `e`, so it is off at the origin as well. `init_table()` writes these values to `init.json` and to the `init` table, and stops the run if a weight is zero. `tests/check_init.py` checks the gradients of the first step and that the origin equals the spine. The ablation "zero initialisation" restores the zeros.

## How the compass was changed, and how the change is tested (written before the test was run)
* **Development** used synthetic worlds 1, 7 and 8 only. There the first compass (a taught latent energy) tied with entropy minimisation. The two make different mistakes,
  so the energy is now `entropy + w * latent energy`, and the latent part is taught to order positions *given* the entropy: it learns the correction.
* Tried on the same worlds and **dropped**: teaching on the search's own path, comparing whole languages instead of utterances, a council of heads that each skip some languages
  with the weight fitted on the skipped ones (too cautious: six languages are few), averaging three heads, shorter and longer stage K, several starting points, a longer search.
* **Test**: six new worlds, 11 to 16, never used before, one training seed each, five languages without labels per world. All rules place a language with the same weights, those from before
  any label-free round. Primary comparison: compass against entropy, paired over the 30 languages, in translation loss and chrF++. Whatever comes out is reported.
* **Result**: the compass has the lower loss for 29 of 30 languages (mean difference -0.127, 95 % interval -0.200 to -0.072; +2.3 chrF++). Against the nearest labelled language the interval includes zero.
* **Follow-up, not planned in advance**: `studies/compass_followup.py`, tables "variants" and "selftrain" of the paper. Teaching is essential (untaught: 45.1 chrF++). Repeated with entropy placement through both label-free rounds, the compass ends +5.0 chrF++ higher on label-free (16 of 18) and +7.1 on unseen languages (11 of 12). One training seed per world; the short-schedule ablation of world 11 does not show the gap.
