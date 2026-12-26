# Spatia

Spatia is a language model written from scratch in C. It is a gated recurrent network in which every step of the state is a contraction in the sense of Banach's theorem.

## Stefan Banach

Spatia is built on the fixed point theorem of Stefan Banach (1892–1945), a Polish mathematician of the Lwów School of Mathematics and one of the founders of functional analysis. He published the theorem in 1922 in his doctoral thesis.

The theorem says that in a complete metric space a mapping which always brings two points closer together by a constant factor less than 1 has exactly one fixed point. It is reached from any starting point by repeating the same mapping.

In Spatia every step of the network state is such a mapping. The norm of the recurrent weights W_j of every group j is at most 0.9 and the gate is less than 1, so two different states come closer together after the same text. Thanks to this the state depends on the text and not on where it started, and the gradient back through time cannot grow without end.

- S. Banach, Fundamenta Mathematicae 3, 1922, pp. 133–181.
  - https://doi.org/10.4064/fm-3-1-133-181

- Banach fixed-point theorem, Wikipedia.
  - https://en.wikipedia.org/wiki/Banach_fixed-point_theorem

## Sources

- J. L. Ba, J. R. Kiros and G. E. Hinton, Layer Normalization, 2016. The norm before the output table comes from this work.
  - https://arxiv.org/abs/1607.06450

- K. Cho et al., Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation, 2014. The gate that mixes the old state with the new one comes from this work. In Spatia there is one gate for each group of neurons.
  - https://arxiv.org/abs/1406.1078

- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, On Calibration of Modern Neural Networks, 2017. Temperature scaling, which divides the scores by one number T before the softmax, comes from this work. In Spatia bin/lm-scale multiplies O and o by a factor b, which is the same as T = 1/b.
  - https://arxiv.org/abs/1706.04599

- D. P. Kingma and J. Ba, Adam: A Method for Stochastic Optimization, 2014. The Adam optimizer comes from this work. In Spatia it is used with bias correction.
  - https://arxiv.org/abs/1412.6980

- I. Loshchilov and F. Hutter, Decoupled Weight Decay Regularization, 2017. Weight decay separate from the Adam step (AdamW) comes from this work. In Spatia every parameter is multiplied by 1 − rate × decay before the step.
  - https://arxiv.org/abs/1711.05101

- R. Pascanu, T. Mikolov and Y. Bengio, On the difficulty of training recurrent neural networks, 2012. Clipping of the gradient norm comes from this work.
  - https://arxiv.org/abs/1211.5063

- S. E. Robertson et al., Okapi at TREC-3, Proceedings of the Third Text REtrieval Conference, 1994, pp. 109–126. The BM25 formula, which the search uses to score fragments of text, comes from this work. In Spatia k1 = 1.2 and b = 0.75.
  - https://www.microsoft.com/en-us/research/publication/okapi-at-trec-3/

- R. Sennrich, B. Haddow and A. Birch, Neural Machine Translation of Rare Words with Subword Units, 2015. The BPE tokenizer comes from this work. In Spatia it works on UTF-8 bytes.
  - https://arxiv.org/abs/1508.07909

- N. Srivastava et al., Dropout: A Simple Way to Prevent Neural Networks from Overfitting, Journal of Machine Learning Research 15, 2014, pp. 1929–1958. Random switching off of numbers during training comes from this work. In Spatia it works at the input of the network and in the middle layer of the readout.
  - https://jmlr.org/papers/v15/srivastava14a.html

## Related work

Similar ideas were described earlier.

- J. Koutník, K. Greff, F. Gomez and J. Schmidhuber, A Clockwork RNN, 2014. The neurons are split there into modules that work at different speeds, and the slower modules feed the faster ones but not the other way. In Spatia the groups also become slow or fast, and the cascade goes only from earlier groups to later ones. There the speeds are fixed clock periods, and in Spatia they come from the gates learned in training.
  - https://arxiv.org/abs/1402.3511

- L. Kozachkov, M. Ennis and J.-J. Slotine, RNNs of RNNs: Recursive Construction of Stable Assemblies of Recurrent Neural Networks, 2021. Networks that are each a contraction are joined there so that the whole is a contraction too. In Spatia the groups are joined by a one-way cascade, and there by feedback.
  - https://arxiv.org/abs/2106.08928

- J. Miller and M. Hardt, Stable Recurrent Models, 2018. A recurrent network is called stable there when its state step is a contraction, and this is enforced during training. In Spatia this is done by the limit 0.9 on the norm of every W_j.
  - https://arxiv.org/abs/1805.10369

- T. Miyato, T. Kataoka, M. Koyama and Y. Yoshida, Spectral Normalization for Generative Adversarial Networks, 2018. A weight matrix is divided there by its largest singular value, estimated with the power method. In Spatia the power method also estimates the L2 norm of every W_j during training, but W_j is shrunk only when its norm is above 0.9, and in the finished model the norm is computed exactly.
  - https://arxiv.org/abs/1802.05957

- C. Tallec and Y. Ollivier, Can recurrent neural networks warp time?, 2018. The biases of the gates of LSTM and GRU get a new start there, the chrono initialization, which helps to learn long dependencies. In Spatia the bias of every gate starts from ln 7, so every gate starts from g = 7/8.
  - https://arxiv.org/abs/1804.11188

Spatia does not come from these works.<br>
The idea came about independently, and the code was written from scratch in C.

## Building

First build [Spatia-desktop](https://github.com/Spatia-AI/Spatia-desktop.git) as its instructions say.

```sh
git clone https://github.com/Spatia-AI/Spatia.git
```

```sh
make THREADS=1
make -C desktop
```
make gives lib/libspatia.a, bin/lm-train, bin/lm-eval and bin/lm-scale, and make -C desktop gives the window. Tested in MSYS2 CLANG64 and with gcc on Linux.

- THREADS=1 runs the work on all cores through OpenMP.
- REAL=float uses float32 instead of double: half the memory and about twice as fast, with the same results so far.
- FAST=1 adds -O3 -march=native -ffast-math, about 1.2 times faster; the programs may not run on an older processor.
- make cuda builds everything with REAL=float and also bin/lm-train-cuda, which trains on an NVIDIA card (needs nvcc and cuBLAS). On a Tesla T4 it was about 6 times faster than float on a 16-thread processor.

## Training

```sh
bin/lm-train text.txt my.model r1:235:64:256:16 2300 1 - - - - - 0.1
bin/lm-eval test.txt - 64 my.model
```
lm-train learns from text.txt and saves my.model. The size r1:235:64:256:16 means 235 groups of 8 neurons, 64 numbers for a token, 256 neurons in the readout, and every group reads the 16 groups before it, about 1 million parameters. Then come 2300 steps, the seed 1 and the weight decay 0.1. A minus gives the default, and without a dictionary a token is one byte. Stopped training goes on from my.model.state. bin/lm-train without arguments lists all of them.

lm-eval scores the model on a text it has not seen, in bits per byte, and less is better. First it prints the score of a model that knows only how often the tokens occur, and every model has to get less.

## License

GPL-3.0 (LICENSE) with a linking exception (LICENSE-EXCEPTION).

## Commits

So far Spatia has one author, so the history is squashed into a single commit with each release. When others contribute, their commits will be kept in the history under their names.

---
> Copyright (c) 2024-2026 Spatia-AI
