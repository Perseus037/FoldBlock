<div align="center">

# FoldBlock

### The Block Boundary Curse:<br>How Block Diffusion Language Models Bring Back the Reversal Curse

**Zhicheng Zheng<sup>1,*</sup> · Cheng Zhang<sup>1,*</sup> · Shengping Yu<sup>2</sup> · Tianxiang Zhao<sup>1,†</sup>**

<sup>1</sup> The Hong Kong University of Science and Technology (Guangzhou)<br>
<sup>2</sup> Imperial College London

<sup>*</sup> Equal contribution. <sup>†</sup> Corresponding author.

<a href="https://arxiv.org/abs/2612.13531"><img src="assets/badges/arxiv.svg" alt="arXiv paper"></a>
&nbsp;
<a href="https://arxiv.org/pdf/2612.13531"><img src="assets/badges/paper.svg" alt="Read the paper PDF"></a>
&nbsp;
<a href="#main-results"><img src="assets/badges/models.svg" alt="Supported backbones"></a>
&nbsp;
<a href="LICENSE"><img src="assets/badges/license.svg" alt="Apache 2.0 license"></a>

</div>

---

## 💡 Overview

Block diffusion language models can attend in both directions inside a block, but attention across blocks is causal. In the paper's boundary experiment, reverse accuracy was **68–82%** when both parts of a fact fell within one block and **at most 0.8%** when they fell in different blocks.

FoldBlock fine-tunes the same backbone on an equal mix of two views:

- **Forward.** Keep the document in its original order and use the native two-stream block-causal loss.
- **Folded reverse.** Sample and shuffle clues from later sentences, then move them before the target block. Filter repeated mentions of the subject for opening targets. Mask the target in a single stream, either fully or at a rate drawn from $\mathrm{Beta}(3,1)$. Subject spans are masked together.

Both views use the same LoRA adapters. After merging, inference uses the backbone's block-32 decoding procedure.

<p align="center">
  <img src="assets/fig_method.png" alt="FoldBlock forward and folded reverse views, attention mask, and loss" width="96%">
</p>

[Method figure (PDF)](assets/fig_method.pdf)

## Main Results

Paper results across six multi-sentence benchmarks. Each cell reports reverse word recall and the average of forward and reverse recall, in percent. The comparison uses 240 views per entity and greedy block-32 decoding with up to 64 new tokens.

| Backbone | Standard FT (Rev / Avg) | SPT (Rev / Avg) | **FoldBlock (Rev / Avg)** |
| :--- | :---: | :---: | :---: |
| [Fast-dLLM v2 7B](https://huggingface.co/Efficient-Large-Model/Fast_dLLM_v2_7B) | 5.3 / 31.3 | 40.6 / 54.5 | **55.7 / 58.6** |
| [SDAR-8B](https://huggingface.co/JetLM/SDAR-8B-Chat) | 2.1 / 33.1 | 35.5 / 56.2 | **63.1 / 63.3** |
| [LLaDA2.0-mini](https://huggingface.co/inclusionAI/LLaDA2.0-mini) | 0.8 / 38.9 | 15.1 / 52.0 | **55.8 / 69.0** |

## 📦 Core Code & Data

| Component | Source |
| :--- | :--- |
| Training views, subject filtering, and SPT | [`views.py`](foldblock/views.py) |
| Attention masks and per-view loss | [`masks.py`](foldblock/masks.py) |
| Backbone adapters and decoders | [`models.py`](foldblock/models.py) |
| Corpus loading and tokenization | [`data.py`](foldblock/data.py) |
| Word recall and answer containment | [`metrics.py`](foldblock/metrics.py) |
| Training and QA evaluation | [`train.py`](scripts/train.py) · [`eval.py`](scripts/eval.py) |
| Clue-swap and paraphrase diagnostics | [`eval_diagnostics.py`](scripts/eval_diagnostics.py) |
| Example corpus with four fictional biographies | [`example_bio.json`](data/example_bio.json) |

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt_tab
python -m pytest -q
```

On a CUDA GPU, train and evaluate using the example corpus:

```bash
python scripts/train.py --model fast --method foldblock \
  --data data/example_bio.json --output outputs/fast_bio

python scripts/eval.py --model fast --merge-lora \
  --adapter outputs/fast_bio/checkpoint_final \
  --data data/example_bio.json --output outputs/fast_bio/eval.json
```

[The quick-start script](examples/run_quickstart.sh) also runs the clue-swap and paraphrase diagnostics. It accepts a model (`fast`, `sdar`, or `llada`) and a corpus path:

```bash
bash examples/run_quickstart.sh fast data/example_bio.json
```

The bundled corpus demonstrates the JSON format. The paper's benchmarks are based on [Biography](https://arxiv.org/abs/2510.09885), [LongBioBench](https://github.com/Thomasyyj/LongBio-Benchmark), [SynthLang](https://aclanthology.org/2025.naacl-long.58/), and [SynthWorlds](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b213d870740582dd6af77bbdaed900c9-Abstract-Conference.html).

## ⚙️ Configuration

**Training defaults.** Block size 32, 240 views per entity, four forward–reverse pairs per optimizer step. LoRA rank 32, alpha 64, dropout 0.05. Peak learning rate $2\times 10^{-4}$ with 5% warmup and cosine decay.

**Reverse views.** Choose the opening block with probability 0.75 when multiple target blocks are eligible. Keep clues with probability 0.65 and retain at least two when available. Use full masking for half the reverse views.

**Decoding.** Use `--eval-batch 8` for LLaDA2.0-mini to match the main-table evaluation. Fast-dLLM v2 uses its native prefix KV cache by default. The SDAR and LLaDA decoders in this repository recompute the prefix.

**Reference environment.** Linux, Python 3.11, PyTorch 2.8.0, Transformers 4.53.3, and PEFT 0.18.1. SDAR-8B's upstream modeling code also requires `flash-attn`.

## Citation

```bibtex
@article{zheng2026foldblock,
  title   = {The Block Boundary Curse: How Block Diffusion Language Models Bring Back the Reversal Curse},
  author  = {Zheng, Zhicheng and Zhang, Cheng and Yu, Shengping and Zhao, Tianxiang},
  journal = {arXiv preprint arXiv:2612.13531},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.13531}
}
```

## 📄 License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream attribution.
