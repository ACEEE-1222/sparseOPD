# Third-party dependencies

SparseOPD uses Hugging Face Transformers for native model definitions, PyTorch
for training and FlexAttention, and MIT HAN Lab Block-Sparse-Attention
as an optional CUDA kernel. Install these packages under their respective
licenses. Their full source trees are maintained in their upstream repositories.

- [Transformers](https://github.com/huggingface/transformers): Apache-2.0.
- [PyTorch](https://github.com/pytorch/pytorch): BSD-style license.
- [Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention): see the upstream license.
- [mistral-common](https://github.com/mistralai/mistral-common): canonical Ministral tokenizer.
- [MathArena](https://github.com/eth-sri/matharena): mathematical-answer evaluation.
- [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench): code-generation evaluation.

The paper's method illustration is included in `docs/assets/method.png`.
Model weights and benchmark datasets retain their original licenses.
