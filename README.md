# kNNProxy

> kNNProxy improves black-box detection of LLM-generated text by aligning the next-token predictions of a smaller, fixed local proxy LLM with those of a stronger LLM. It uses nearest-neighbor retrieval over a corpus built from responses collected through the stronger model’s API. Statistical detectors such as Likelihood, Fast-DetectGPT, and Binoculars score these adjusted predictions without training on labeled target examples.

![kNNProxy model overview showing offline datastore construction, nearest-neighbor retrieval, and zero-shot detection](assets/model-overview.png)

## Benchmark

This table reports new results on more test sets than the original paper. Use it as a reference when reproducing the expanded evaluation. The datasets and model artifacts are linked below. [Data preparation](#data-preparation)

Each cell reports **AUROC / TPR at 1% FPR**. All methods use Falcon-7B-Instruct as the scorer and Falcon-7B as the reference.

| Test set | Method | Likelihood | Fast-DetectGPT | Binoculars |
|---|---|---:|---:|---:|
| **Glimpse (Main)** | Baseline | 0.9319 / 47.64% | 0.9782 / 79.11% | 0.9888 / 89.29% |
|  | DALA | **0.9551** / **63.78%** | 0.9786 / 77.64% | 0.9884 / **91.47%** |
|  | kNNProxy | 0.9400 / 47.91% | **0.9885** / **82.67%** | **0.9906** / 91.16% |
| **DNA-DetectLLM (Collected data)** | Baseline | 0.7974 / 16.41% | 0.9847 / 87.72% | 0.9917 / 91.49% |
|  | DALA | 0.8783 / 28.27% | 0.9888 / 90.57% | 0.9943 / 94.83% |
|  | kNNProxy | **0.9108** / **33.22%** | **0.9948** / **94.30%** | **0.9950** / **95.28%** |
| **DNA-DetectLLM (DetectRL)** | Baseline | 0.5993 / 23.20% | 0.8682 / 60.50% | 0.8858 / 69.15% |
|  | DALA | 0.6701 / 32.60% | 0.8841 / 61.30% | 0.8965 / 69.20% |
|  | kNNProxy | **0.8128** / **40.30%** | **0.9418** / **71.60%** | **0.9348** / **74.10%** |
| **DNA-DetectLLM (M4)** | Baseline | 0.8343 / 24.40% | 0.8834 / 65.30% | **0.8947** / **64.20%** |
|  | DALA | **0.8624** / 31.30% | **0.8843** / 63.50% | 0.8939 / 63.90% |
|  | kNNProxy | 0.8304 / **36.00%** | 0.8818 / **66.50%** | 0.8756 / 57.90% |
| **DNA-DetectLLM (RealDet)** | Baseline | 0.8713 / 50.60% | 0.9292 / 77.80% | 0.9436 / 77.20% |
|  | DALA | 0.8977 / 60.10% | 0.9317 / 79.20% | 0.9447 / **81.00%** |
|  | kNNProxy | **0.9172** / **70.30%** | **0.9477** / **83.10%** | **0.9453** / 80.40% |
| **DNA-DetectLLM (Text_attack)** | Baseline | 0.6358 / 4.60% | 0.9625 / 69.60% | 0.9756 / 72.92% |
|  | DALA | 0.7163 / 8.99% | 0.9724 / 75.58% | 0.9832 / 82.27% |
|  | kNNProxy | **0.8484** / **19.72%** | **0.9894** / **87.26%** | **0.9890** / **88.63%** |

## Data preparation

| Resource | Download |
|---|---|
| Training corpus | [WildChat](https://huggingface.co/datasets/allenai/WildChat/tree/f66566ceaaeb619dd98ffb0f3bf3ce1f86775ac4) |
| DNA-DetectLLM testset | [DNA-DetectLLM data](https://github.com/Xiaoweizhu57/DNA-DetectLLM/tree/main/Data) |
| Glimpse testset | [Glimpse data](https://github.com/baoguangsheng/glimpse/tree/main/exp_main/data) |
| Scoring LLM | [Falcon-7B-Instruct](https://huggingface.co/tiiuae/falcon-7b-instruct) |
| Reference LLM | [Falcon-7B](https://huggingface.co/tiiuae/falcon-7b) |
| LoRA adapter | [Falcon-7B-Instruct adapter](https://huggingface.co/Jason37437/kNNProxy-Falcon-7B-Instruct/tree/main) |
| kNN datastore | [FAISS index](https://huggingface.co/Jason37437/kNNProxy-Falcon-7B-Instruct/tree/main/index) |

The datastore uses 5,000 English GPT-4 conversations from January through June with an initial prompt under 512 characters, sampled with seed 42. For a custom corpus, use the [example JSONL format](examples/corpus.jsonl). The benchmark table uses Glimpse's main split and the DetectRL subset distributed by DNA-DetectLLM.

```bash
hf download Jason37437/kNNProxy-Falcon-7B-Instruct --include 'index/*' --local-dir ./artifacts/falcon
```

For `knnproxy score`, use `--model tiiuae/falcon-7b-instruct`, `--adapter Jason37437/kNNProxy-Falcon-7B-Instruct`, and `--index ./artifacts/falcon/index`. For Fast-DetectGPT and Binoculars, add `--reference-model tiiuae/falcon-7b`.

## 🚀 Quick Start

Install from the repository root with Python 3.10+ and a PyTorch build for your CUDA setup. The original Falcon experiments ran on two NVIDIA GeForce RTX 4090 GPUs.

```bash
pip install -e .
```

Download the released index as shown in [Data preparation](#data-preparation), then score JSONL rows with a `text` field.

```bash
knnproxy score --input examples/texts.jsonl --output outputs/scores.jsonl \
  --index ./artifacts/falcon/index --adapter Jason37437/kNNProxy-Falcon-7B-Instruct \
  --model tiiuae/falcon-7b-instruct --reference-model tiiuae/falcon-7b \
  --device cuda:0 --reference-device cuda:1 --k 2048 \
  --temperature 3 --knn-weight 0.2 --prompt-file examples/paper_prompt.txt
```

The example uses two GPUs. For Likelihood alone, omit `--reference-model`. Higher scores indicate more likely LLM-generated text.

To index your own [JSONL corpus](examples/corpus.jsonl), run the following command. Use the same model and adapter for scoring and point `--index` at the output directory.

```bash
knnproxy build --corpus /path/to/corpus.jsonl --output indices/falcon \
  --model tiiuae/falcon-7b-instruct --adapter Jason37437/kNNProxy-Falcon-7B-Instruct
```

### Parameter settings

| Parameter | Benchmark |
|---|---|
| Neighbors $k$ (`--k`) | 2048 |
| Retrieval temperature $\tau$ (`--temperature`) | Per token, selected from 1, 2, 3, 5, 10, 20 |
| kNN weight $1-\lambda$ (`--knn-weight`) | Adaptive ceiling of 1.0 for Likelihood and 0.3 for Fast-DetectGPT and Binoculars |
| Adaptive gate (`--adaptive`) | Training-set median with $c=1.0$ for Likelihood and $c=0.9$ for Fast-DetectGPT and Binoculars |
| Lower-Tail Clipping $\gamma$ (`--clip`) | -8 |
| Detection prompt (`--prompt-file`) | `examples/paper_prompt.txt` |

**Local Retrieval Error.** For each token's query representation $\mathbf{q}$, the paper defines the surrogate $\mathcal{U}(k,\tau;\mathbf{q})=c\,r_{\mathrm{eff}}+1/\sqrt{k_{\mathrm{eff}}}$. The effective radius $r_{\mathrm{eff}}$ is the weighted average distance to the retrieved neighbors. The effective neighborhood size $k_{\mathrm{eff}}$ decreases when a few neighbors carry most of the weight. The global calibration coefficient $c$ (called $L_k$ in the benchmark scripts) controls how strongly the effective radius contributes to the surrogate.

**Adaptive $k$ and $\tau$.** The benchmark fixes $k=2048$. For each token, it evaluates $\mathcal{U}$ at the candidate temperatures $\tau\in\{1,2,3,5,10,20\}$ and selects the temperature with the lowest value.

**Adaptive $\lambda$.** The paper denotes the proxy weight by $\lambda$ and the kNN weight by $1-\lambda$. The benchmark computes the kNN weight as

```math
1-\lambda(\mathbf{q})
=
w_{\max}\,\sigma\!\left(
\mathcal{U}^{*}(\mathbf{q})-
\operatorname{median}_{\mathbf{q}'\in\mathcal{Q}_{\mathrm{train}}}
\mathcal{U}^{*}(\mathbf{q}')
\right)
```

where $w_{\max}$ is the selected kNN weight ceiling, $\sigma$ is the sigmoid, and $\mathcal{U}^{*}(\mathbf{q})=\min_{\tau}\mathcal{U}(2048,\tau;\mathbf{q})$ over the candidate temperatures. The median uses the training calibration queries. This gives half the ceiling at the median and a larger kNN weight at higher surrogate values. The paper's sigmoid assigns higher surrogate values a larger proxy weight.

**Parameter Tuning.** For each candidate $c$, we computed the median minimized surrogate over assistant-response tokens from 512 WildChat training conversations. On a held-out set of 300 LLM-generated and 300 human texts, we swept $c$ from 0.1 to 1.0 and the ceiling from 0.0 to 1.0 in steps of 0.1. We selected the pair with the highest development AUROC for each detector, breaking ties by TPR at 1% FPR, then by the smaller ceiling and smaller $c$. The selected $(c,\text{ceiling})$ pairs were $(1.0,1.0)$ for Likelihood and $(0.9,0.3)$ for Fast-DetectGPT and Binoculars.

## 📚 Citation

If this code helps your research, please cite the manuscript:

```bibtex
@article{wong2026k,
  title={$ k $ NNProxy: Efficient Training-Free Proxy Alignment for Black-Box Zero-Shot LLM-Generated Text Detection},
  author={Wong, Kahim and Li, Kemou and Wu, Haiwei and Zhou, Jiantao},
  journal={arXiv preprint arXiv:2604.02008},
  year={2026}
}
```

## 📄 License

Released under the [MIT License](LICENSE). Model and dataset licenses remain with their respective owners.
