| Weights | Initialisation | Tensors | Values | RMS | All-zero tensors |
|---|---|---|---|---|---|
| adapter A | Kaiming uniform (He et al., 2015) | 72 | 64,512 | 0.0544 | 0 |
| adapter B | normal, 0.02 / sqrt(2 depth) (GPT-2) | 72 | 64,512 | 0.0091 | 0 |
| adapter H, feedback H | first axis 1, others N(0, 0.3^2) | 73 | 4,616 | 0.4495 | 0 |
| language positions E | first axis 1, others N(0, 0.15^2) | 1 | 72 | 0.3862 | 0 |
| hub feedback, output layer | normal, 0.02 / sqrt(2) (GPT-2) | 1 | 6,144 | 0.0142 | 0 |
| mask token | N(0, 0.02^2) (BERT) | 1 | 96 | 0.0200 | 0 |
| position, query and condition embeddings | N(0, 0.02^2) (BERT, ViT) | 8 | 36,672 | 0.0200 | 0 |
| weights of the two compass parts | log 3 and log 20 | 1 | 2 | 2.2563 | 0 |
| attention projections | Xavier uniform (Glorot and Bengio, 2010) | 13 | 251,904 | 0.0781 | 0 |
| normalisation gains | 1 | 28 | 2,224 | 1.0000 | 0 |
| other linear weights | Kaiming uniform (He et al., 2015) | 41 | 456,192 | 0.0563 | 0 |
| biases | uniform (linear layers) or 0 (attention, normalisation) | 82 | 9,616 | 0.0362 | 54 |
