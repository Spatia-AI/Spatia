# Spatia

Spatia is a language model written from scratch in C. It is a gated recurrent network in which every step of the state is a contraction in the sense of Banach's theorem.

In Latin spatia means spaces. This repository is Spatia vacua, empty spaces: the code of the model is ready for training, but it holds no trained weights and no texts. Everyone trains a Spatia of their own, on their own texts and on their own computer, and fills the empty spaces themselves. The author calls the model simply Spatia, and Spatia vacua is the name of this bare form of it. What we train ourselves is only a demonstration of how it works, see Demonstration below.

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

- E. Grave, A. Joulin and N. Usunier, Improving Neural Language Models with a Continuous Cache, 2016. The cache, which keeps the last places of the text with the token that came next and adds its own probabilities to those of the model, comes from this work. In Spatia bin/lm-eval can score a model with such a cache, the keys are the numbers read by the matrix of the scores, and nothing is trained.
  - https://arxiv.org/abs/1612.04426

- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, On Calibration of Modern Neural Networks, 2017. Temperature scaling, which divides the scores by one number T before the softmax, comes from this work. In Spatia bin/lm-scale multiplies O and o by a factor b, which is the same as T = 1/b.
  - https://arxiv.org/abs/1706.04599

- K. He, X. Zhang, S. Ren and J. Sun, Deep Residual Learning for Image Recognition, 2015. The skip connection, in which a layer adds its result to what it has read, comes from this work. In Spatia every layer above the first reads the sum of the new states of all layers below it, and the readout reads the sum of all layers.
  - https://arxiv.org/abs/1512.03385

- H. Inan, K. Khosravi and R. Socher, Tying Word Vectors and Word Classifiers: A Loss Framework for Language Modeling, 2016. Together with the work of Press and Wolf below, it is the source of the table of tokens that is also the matrix of the scores.
  - https://arxiv.org/abs/1611.01462

- D. P. Kingma and J. Ba, Adam: A Method for Stochastic Optimization, 2014. The Adam optimizer comes from this work. In Spatia it is used with bias correction.
  - https://arxiv.org/abs/1412.6980

- R. Krishnamoorthi, Quantizing deep convolutional networks for efficient inference: A whitepaper, 2018. Rounding of the weights after training, with a scale of its own for every row of a matrix, comes from this work. In Spatia bin/lm-pack writes a model with 8 or 16 bits for a weight, and the scale of a block W_j is chosen so that its norm stays under the limit.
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
make -C desktop
```
make gives lib/libspatia.a, bin/lm-tok, bin/lm-train, bin/lm-eval, bin/lm-scale and bin/lm-pack, and make -C desktop gives the window. Tested in MSYS2 CLANG64 and with gcc on Linux.

- THREADS=1 runs the work on all cores through OpenMP.
- REAL=float uses float32 instead of double half the memory and about twice as fast, with the same results so far.
- FAST=1 adds -O3 -march=native -ffast-math, about 1.2 times faster; the programs may not run on an older processor.
- make cuda builds everything with REAL=float and also bin/lm-train-cuda and bin/lm-eval-cuda, which train and score on an NVIDIA card (needs nvcc and cuBLAS). On a Tesla T4 it was about 6 times faster than float on a 16-thread processor.

## Training

A Spatia of your own takes three steps: a dictionary, the first training, and further training when there is more text.

```sh
bin/lm-tok text.txt my.bpe 8192
bin/lm-train text.txt my-001.model r1nt:208:256:256:16:6 2300 1 - my.bpe - - - 0.1
bin/lm-eval test.txt my.bpe 64 my-001.model
```
lm-tok makes a dictionary of 8192 tokens from text.txt. The first 256 tokens are bytes, so any text can be written with it, and every next token joins two tokens that stand together most often. A model works only with the dictionary it was trained with, so the dictionary is made once and kept with the models. lm-tok never writes over a dictionary that exists.

lm-train learns from text.txt and saves my-001.model. The size r1nt:208:256:256:16:6 means 6 layers of 208 groups of 8 neurons, 256 numbers for a token and 256 neurons in the readout, and every group reads the 16 groups before it. The n adds LayerNorm before the scores, and the t makes the table of tokens also the matrix of the scores. Then come 2300 steps, the seed 1, the dictionary and the weight decay 0.1. A minus gives the default, and without a dictionary a token is one byte. Stopped training goes on from my-001.model.state. bin/lm-train without arguments lists all of them.

```sh
cat text.txt more.txt > all.txt
bin/lm-train all.txt my-002.model r1nt:208:256:256:16:6 2300 2 - my.bpe - - - 0.1 - - - my-001.model
```
The last argument starts training from the weights of my-001.model and not from random ones, with a new Adam and a new fall of the rate. The size and the dictionary have to be the same as there, and my-001.model stays as it was. The new text is read together with the old one, so that the model does not forget it. This is how a Spatia grows with every new book.

The size is chosen once, for the first training, because a model cannot be made bigger later. It depends on the computer and on the amount of text: a model much bigger than its text learns the text by heart. Some sizes with a dictionary of 8192 tokens:

| size | parameters | memory for training | trained |
|---|---:|---:|---|
| r1nt:42:128:128:16:6 | 2 011 164 | 0.16 GB | no |
| r1nt:100:192:192:16:6 | 6 122 008 | 0.49 GB | no |
| r1nt:208:256:256:16:6 | 19 919 840 | 1.6 GB | the demonstration |
| r1nt:330:384:384:16:6 | 46 659 548 | 3.7 GB | no |

The memory is the estimate of lm-train for float and a batch of 16, (4 + batch) × parameters × 4 bytes, and with double it is twice as much. lm-train refuses a model that would take more than 4 GB. Models of about 1 million parameters with 512 tokens were trained many times on Lalka by Bolesław Prus: r1:235:64:256:16 took 83 s for 2300 steps on a Tesla T4 and 475 s with float on a 16-thread processor.

lm-eval scores the model on a text it has not seen, in bits per byte, and less is better. First it prints the score of a model that knows only how often the tokens occur, and every model has to get less.

Every window starts from a zero state, so the model learns from 64 tokens at a time. With a warm-up, the last argument of lm-train, the model first reads the tokens that stand before a window, without a gradient, and the window starts from the state they leave. In lm-eval the window 64+192 scores the same tokens after a warm-up of 192 tokens, and the word all in place of the window reads the whole text once without setting the state to zero.

```sh
bin/lm-pack my.model small.model 8
```
lm-pack writes a copy of the model with 8 bits for a weight, about 4 times smaller than float, or with 16 bits, about 2 times smaller. The copy is read like any model, so lm-eval scores it next to the original and shows what the rounding costs. The limit on the norm of every W_j is kept, so the step of the state stays a contraction. A program that reads the copy with bn_lm_load gets the weights back as numbers real and takes as much memory as before; with bn_lm_small_load the model stays packed in memory and writes text from there, with about 1 or 2 bytes for a weight.

## Demonstration

What we train ourselves shows how Spatia learns on what most people have: the free Tesla T4 of Google Colab for about an hour a day, and a home computer.

- Text: Lalka by Bolesław Prus and more than 160 other books of Polish literature from Wolne Lektury, https://wolnelektury.pl. The footer of every book is cut off before training.
- Dictionary: 8192 tokens, made once from these texts.
- Size: r1nt:208:256:256:16:6, 19 919 840 parameters, float, weight decay 0.1.
- Every day one stage of about 30 minutes. The number of steps is set once, from the time of 100 steps. Every next stage reads all the books together with the new ones and starts from the model of the day before.

The results will be given here after the first stages.

## License

GPL-3.0 (LICENSE) with a linking exception (LICENSE-EXCEPTION).

## Commits

So far Spatia has one author, so the history is squashed into a single commit with each release. That is why the repository shows only one commit. When others contribute, their commits will be kept in the history under their names.

---
> Copyright (c) 2024-2026 Spatia-AI
