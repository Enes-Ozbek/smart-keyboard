| Model | Role | Precision | Perplexity per word (lower is better) | Top-3 next-word accuracy | Size (MB) | Latency per suggestion (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 4-gram add-one | Classical baseline (add-one smoothing) | counts | 87292.3 | 12.8% | 15.9 | 3.3 ± 0.3 |
| 4-gram Kneser-Ney | Classical baseline (Kneser-Ney smoothing) | counts | 660.5 | 30.4% | 15.9 | 5.7 ± 1.0 |
| Feedforward NN | Neural network trained from scratch | FP32 | 1245.0 | 25.2% | 21.8 | 9.5 ± 1.3 |
| GPT-2 fine-tuned | Transformer (fine-tuned GPT-2 small) | FP32 | 40.2 | 47.7% | 497.8 | 356.7 ± 75.5 |
| GPT-2 fine-tuned | Quantized Transformer (dynamic INT8) | INT8 | 41.9 | 46.8% | 342.0 | 215.7 ± 51.2 |

Test set: 2183 paragraphs, 240,464 words; top-3 accuracy and latency over 1000 test positions.
Latency: mean ± std of one suggestion call on the CPU (Intel(R) Xeon(R) CPU @ 2.00GHz, 2 cores, 1 PyTorch threads, Linux-6.6.159+-x86_64-with-glibc2.39).
Perplexity of FP32 models computed on Tesla T4.
