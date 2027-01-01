# Spatia

Spatia is a language model written from scratch in C. It is a gated recurrent network in which every step of the state is a contraction in the sense of Banach's theorem.

The model is ready for training, the code is complete, and the weights and the texts are left empty, to be filled by training on any text and on any computer. It is called Spatia vacua.

## Stefan Banach

Spatia is built on the fixed point theorem of Stefan Banach (1892–1945), a Polish mathematician of the Lwów School of Mathematics and one of the founders of functional analysis. He published the theorem in 1922 in his doctoral thesis.

The theorem says that in a complete metric space a mapping which always brings two points closer together by a constant factor less than 1 has exactly one fixed point. It is reached from any starting point by repeating the same mapping.

In Spatia every step of the network state is such a mapping. The norm of the recurrent weights W_j of every group j is at most 0.9 and the gate is less than 1, so two different states come closer together after the same text. Thanks to this the state depends on the text and not on where it started, and the gradient back through time cannot grow without end.

- S. Banach, Fundamenta Mathematicae 3, 1922, pp. 133–181.
  - https://doi.org/10.4064/fm-3-1-133-181

- Banach fixed-point theorem, Wikipedia.
  - https://en.wikipedia.org/wiki/Banach_fixed-point_theorem

## Sources

- J. L. Ba, J. R. Kiros and G. E. Hinton, Layer Normalization, 2016. The norm before the output table comes from this work, and so does the norm before the input of every layer above the first.
  - https://arxiv.org/abs/1607.06450

- K. Cho et al., Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation, 2014. The gate that mixes the old state with the new one comes from this work. In Spatia there is one gate for each group of neurons.
  - https://arxiv.org/abs/1406.1078

- E. Grave, A. Joulin and N. Usunier, Improving Neural Language Models with a Continuous Cache, 2016. The cache, which keeps the last places of the text with the token that came next and adds its own probabilities to those of the model, comes from this work. In Spatia bn_lm_cache_new makes such a cache, the keys are the numbers read by the matrix of the scores, and nothing is trained.
  - https://arxiv.org/abs/1612.04426

- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, On Calibration of Modern Neural Networks, 2017. Temperature scaling, which divides the scores by one number T before the softmax, comes from this work. In Spatia bn_lm_scale_scores multiplies O and o by a factor b, which is the same as T = 1/b. In a model with a tied table, where O is the table of tokens, the weights and the biases of the norm before the scores are multiplied in place of O.
  - https://arxiv.org/abs/1706.04599

- K. He, X. Zhang, S. Ren and J. Sun, Deep Residual Learning for Image Recognition, 2015. The skip connection, in which a layer adds its result to what it has read, comes from this work. In Spatia every layer above the first reads the sum of the new states of all layers below it, and the readout reads the sum of all layers.
  - https://arxiv.org/abs/1512.03385

- A. Holtzman et al., The Curious Case of Neural Text Degeneration, 2019. This work shows that a model which always writes the most probable words falls into loops, because every repetition makes the next one more probable. In Spatia bn_lm_reply_style therefore draws the tokens with a temperature.
  - https://arxiv.org/abs/1904.09751

- H. Inan, K. Khosravi and R. Socher, Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling, 2016. Together with the work of Press and Wolf below, it is the source of the table of tokens that is also the matrix of the scores.
  - https://arxiv.org/abs/1611.01462

- N. S. Keskar et al., CTRL: A Conditional Transformer Language Model for Controllable Generation, 2019. The penalty for tokens that have already been written comes from this work. In Spatia the probability of a token is multiplied by exp( −r n ), where n tells how much the token has been used lately and r is the penalty, so a token written long ago counts for less.
  - https://arxiv.org/abs/1909.05858

- D. P. Kingma and J. Ba, Adam: A Method for Stochastic Optimization, 2014. The Adam optimizer comes from this work. In Spatia it is used with bias correction.
  - https://arxiv.org/abs/1412.6980

- R. Krishnamoorthi, Quantizing deep convolutional networks for efficient inference: A whitepaper, 2018. Rounding of the weights after training, with a scale of its own for every row of a matrix, comes from this work. In Spatia bn_lm_save_packed writes a model with 8 or 16 bits for a weight, and the scale of a block W_j is chosen so that its norm stays under the limit.
  - https://arxiv.org/abs/1806.08342

- I. Loshchilov and F. Hutter, Decoupled Weight Decay Regularization, 2017. Weight decay separate from the Adam step (AdamW) comes from this work. In Spatia every parameter is multiplied by 1 − rate × decay before the step.
  - https://arxiv.org/abs/1711.05101

- R. Pascanu, C. Gulcehre, K. Cho and Y. Bengio, How to Construct Deep Recurrent Neural Networks, 2013. This work describes the stacking of recurrent layers. In Spatia the state can have several layers, one above another.
  - https://arxiv.org/abs/1312.6026

- R. Pascanu, T. Mikolov and Y. Bengio, On the difficulty of training recurrent neural networks, 2012. Clipping of the gradient norm comes from this work.
  - https://arxiv.org/abs/1211.5063

- O. Press and L. Wolf, Using the Output Embedding to Improve Language Models, 2016. The tying of the table of tokens with the matrix of the scores comes from this work. In Spatia it needs a middle layer of the readout as wide as the numbers of a token.
  - https://arxiv.org/abs/1608.05859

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
make -C tools
make -C desktop
```
make gives the library lib/libspatia.a, which is used through include/spatia.h, make -C tools gives the programs in bin, and make -C desktop gives the window. Tested in MSYS2 CLANG64 and with gcc on Linux.

- THREADS=1 runs the work on all cores through OpenMP.
- REAL=float uses float32 instead of double: half the memory and about twice as fast, with the same results so far.
- FAST=1 adds -O3 -march=native -ffast-math, about 1.2 times faster; a program built so may not run on an older processor.

## Training

The programs of tools make a dictionary, train a model, score it and pack it. How to use them is described in [tools/README.md](tools/README.md).

## Releases

A release is only a demonstration. Its model was trained on the novel Lalka by Bolesław Prus and other Polish books, so real answers should not be expected, and the model often repeats the text it was trained on.

## License

GPL-3.0 (LICENSE) with a linking exception (LICENSE-EXCEPTION).

## Commits

The history is squashed into a single commit with each release, so the repository shows only one commit. Commits of contributors are kept in the history under their names.

---
> Copyright (c) 2024-2026 Spatia-AI
