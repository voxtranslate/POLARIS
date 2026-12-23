| System | Task | Metric | Value | Setting | Source |
|---|---|---|---|---|---|
| SeamlessM4T large v2 | FLEURS X>eng | BLEU | 23.7 | mean of 101 languages, computed from the per-language tables | arXiv 2312.05187, Tab. 65-66 |
| SeamlessM4T large v1 | FLEURS X>eng | BLEU | 21.4 | 101 languages | arXiv 2511.09690, Tab. 14 |
| OmniASR-LLM 7B | FLEURS X>eng | BLEU | 20.8 | 101 languages, supervised | arXiv 2511.09690, Tab. 14 |
| OmniASR-LLM 3B | FLEURS X>eng | BLEU | 19.4 | 101 languages, supervised | arXiv 2511.09690, Tab. 14 |
| OmniSONAR speech 7B | FLEURS X>eng | BLEU | 21.4 | 101 languages, encoder trained on transcription only | arXiv 2603.16606, Tab. 9 |
| Whisper large-v2 | FLEURS X>eng | BLEU | 17.9 | 81 languages | arXiv 2511.09690, Tab. 14 |
| AudioPaLM-2-8B-AST | FLEURS X>eng | BLEU | 19.7 | 81 languages | arXiv 2511.09690, Tab. 14 |
| POTSA | FLEURS X>zho | BLEU | 31.8 | five high-resource source languages | arXiv 2511.09232, Tab. 1 |
| POTSA | FLEURS X>zho | BLEU | 20.8 | source languages without training data (zero-shot) | arXiv 2511.09232, Tab. 1 |
| SeamlessM4T v2, zero-shot | NaijaS2ST X>eng | chrF++ | 27.4 | Hausa, Igbo, Naija, Yoruba; other test set | arXiv 2604.16287, Tab. 4 |
| SeamlessM4T v2, fine-tuned on all four | NaijaS2ST X>eng | chrF++ | 39.0 | same, with labels for every language | arXiv 2604.16287, Tab. 4 |
