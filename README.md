# POLARIS

Speech, text and image translation for low-resource languages, including languages **without a single label**, around one frozen model (SeamlessM4T v2 large).

| | Idea | Why it is new |
|---|---|---|
| **Sky chart + compass** | A language is a point with 16 coordinates; its adapter is linear in the point. The decoder's entropy plus a latent correction, *taught* on labelled languages to fix what entropy gets wrong, locates new languages from raw audio. | Earlier work mixes adapters by minimising entropy (EMEA) or meta-learns a loss through unrolled gradients (Self-Critique and Adapt). The closest papers and the differences are in [docs/LITERATURE.md](docs/LITERATURE.md). |
| **Chart parallax** | The same audio is translated from several nearby points; how the likelihood of a translation shifts with the viewpoint predicts its error, picks pseudo-labels and sets the admission threshold. | Usual gates look once, with the model's own confidence. |
| **Layer ledger** (analysis) | Splits the improvement over layers so that the credits sum to it, then checks the claim by removing the layers. | Known attribution theory applied along the path from the spine to a language. |

Novelty was checked against the papers we could find; it is not a proof that nobody has done it.

## Run it on Kaggle

1. New notebook, accelerator **GPU T4 x2**, internet **on**.
2. Import `POLARIS_single_cell.ipynb` and run its only cell. For a first check set `PRESET = "kaggle_quick"` at the top.
3. A session ends after 12 h; the cell stops by itself after `11 h`. Run the same cell again to continue. If the session was closed, attach the previous version's output as an input; the run is found and copied back automatically.

Data go to `/kaggle/temp`, results to `/kaggle/working/polaris/<EXP_NAME>`. At most two step checkpoints are kept, besides the best and final weights.

## Update the paper with new results

```bash
python scripts/build_paper.py --real paper_bundle.zip
```

`paper_bundle.zip` is written by every run. All tables, figures and the published comparison are replaced and `POLARIS_paper.pdf` is rebuilt. Until then the paper marks these places as pending.

## Layout

| Path | Content |
|---|---|
| `POLARIS_single_cell.ipynb` | the deliverable, generated from `src/` |
| `src/` | source sections; edit these, then `python scripts/build_notebook.py` |
| `docs/METHOD.md`, `docs/LITERATURE.md` | method and literature audit |
| `paper/` | LaTeX source; `POLARIS_paper.pdf` is the built document |
| `studies/` | commands that reproduce the controlled study of the paper |
| `tests/smoke.sh` | whole pipeline on a tiny synthetic world, on CPU |

SeamlessM4T v2 is released under CC-BY-NC 4.0 (non-commercial).
