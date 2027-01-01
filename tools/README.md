# Tools

The programs that make a model for Spatia and try it. After make has built the library, make -C tools builds them into bin, and every program lists its arguments when it is run without them.

| program | what it does |
|---|---|
| lm-tok | makes a dictionary of tokens from a text |
| lm-train | trains a model on a text |
| lm-eval | scores a model on a text it has not seen |
| lm-write | writes texts with a model and counts how often they repeat themselves |
| lm-pack | writes a smaller copy of a model |

## Training

```sh
bin/lm-tok text.txt my.bpe 8192
bin/lm-train text.txt my-001.model r1nt:208:256:256:16:6 2300 1 - my.bpe - - - 0.1
bin/lm-eval test.txt my.bpe 64 my-001.model
```
- lm-tok makes a dictionary of 8192 tokens from text.txt. A model works only with the dictionary it was trained with, so the dictionary is made once and kept with the models.
- lm-train learns from text.txt and saves my-001.model. After the size come 2300 steps, the seed 1, the dictionary and the weight decay 0.1. A minus gives the default. Stopped training goes on from my-001.model.state.
- lm-eval gives the bits per byte, and less is better. First it prints the score of a model that knows only how often the tokens occur, and every model has to get less.

make -C tools cuda also builds bin/lm-train-cuda and bin/lm-eval-cuda, which train and score on an NVIDIA card (needs nvcc and cuBLAS). On a Tesla T4 it was about 6 times faster than float on a 16-thread processor.

## Further training

```sh
cat text.txt more.txt > all.txt
bin/lm-train all.txt my-002.model r1nt:208:256:256:16:6 2300 2 - my.bpe - - - 0.1 - - - my-001.model
```
The last argument starts from the weights of my-001.model, which stays as it was. The size and the dictionary have to be the same as there. The new text is read together with the old one, so that the model does not forget it.

## Size

The size r1nt:208:256:256:16:6 means 6 layers of 208 groups of 8 neurons, 256 numbers for a token and 256 neurons in the readout, and every group reads the 16 groups before it. The n adds LayerNorm before the scores, and the t makes the table of tokens also the matrix of the scores.

The size is chosen once, because a model cannot be made bigger later. A model much bigger than its text learns the text by heart. Some sizes with a dictionary of 8192 tokens:

| size | parameters | memory for training |
|---|---:|---:|
| r1nt:42:128:128:16:6 | 2 011 164 | 0.16 GB |
| r1nt:100:192:192:16:6 | 6 122 008 | 0.49 GB |
| r1nt:208:256:256:16:6 | 19 919 840 | 1.6 GB |
| r1nt:330:384:384:16:6 | 46 659 548 | 3.7 GB |
| r1nt:480:512:512:16:6 | 94 471 488 | 7.6 GB |
| r1nt:760:768:768:16:6 | 229 171 408 | 18.3 GB |
| r1nt:1050:1024:1024:16:6 | 430 521 148 | 34.4 GB |
| r1nt:1600:1536:1536:16:6 | 986 581 888 | 78.9 GB |

The memory is for float and a batch of 16, and with double it is twice as much. lm-train refuses a model that would take more memory than the computer has.

## Writing

```sh
bin/lm-write my-001.model my.bpe beginnings.txt - - 0.5:1.5 0.7:1 1:1
```
lm-write goes on with every beginning of the file, one in a line, in every pair of the temperature and the penalty for repeating, here three of them. It prints the texts and counts how many words repeat themselves and how many texts fall into a loop. This is how the two numbers of the window are chosen for a new model. A third number, as in 0.7:1:20, is the least number of tokens of a text: an end of a line that comes earlier starts a new line and does not end the text. The table also counts the texts of fewer than 5 words. The counts do not show whether the texts make sense, so they have to be read too.

## Packing

```sh
bin/lm-pack my-001.model small.model 8
```
lm-pack writes a copy of the model with 8 bits for a weight, about 4 times smaller than float, or with 16 bits, about 2 times smaller. The copy is read like any model, so lm-eval scores it next to the original and shows what the rounding costs.
