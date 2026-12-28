/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: spatia.h
 *
 */

/* The type of all numbers is real. It is double by default and make REAL=float
 * changes it to float32. The program and the library have to be built with the
 * same REAL, which can be checked with bn_real_size.
 *
 * The kind of a norm is given in nt, where 1 means L1, 2 means L2 and 0 means
 * L-infinity.
 */

#ifndef SPATIA_H
#define SPATIA_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifndef REAL
#define REAL double
#endif
typedef REAL real;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define IIF(condition, trueValue, falseValue) ((condition) ? (trueValue) : (falseValue))

/* The number of the release. It is changed by hand when a new one is made. */
#define SPATIA_VERSION "0.0.0"

/* ---------------------------------------------------------------------------------------------
   Common tools
   --------------------------------------------------------------------------------------------- */

/* Gives count times size bytes filled with zeros, which are released with free.
 * When there is not enough memory, a message is printed and the program is
 * ended. This is how memory is allocated by the library. The few functions that
 * return NULL instead say so in their description.
 */
void *bn_alloc(size_t count, size_t size);

/* Files are saved through a temporary file, so the previous file is not
 * destroyed when the saving is interrupted. In bn_temp_open the file file.tmp
 * is opened for writing and its name goes to *temp. NULL is returned when it
 * cannot be opened.
 *
 * In bn_temp_close the file is closed and temp is released. Here ok tells
 * whether the writing has succeeded. A good temporary file replaces file in one
 * step and a bad one is removed. The result is 1 when file was replaced. When
 * only the replacing fails, both files are left. On Windows the replacing is
 * tried again for about a second, because another program may hold the file
 * open for a moment.
 */
FILE *bn_temp_open(const char *file, char **temp);
int bn_temp_close(FILE *out, const char *file, char *temp, int ok);

/* The code the library was built from. It is a short SHA-256 sum of the code
 * files, made by the Makefile, so it is different after every change.
 */
const char *bn_code(void);

/* The date and the time when the library was built, for example
 * 2026-12-26 20:14. The file with it is compiled again after every change of
 * the code, as in xDev.
 */
const char *bn_built(void);

/* Prints one line with SPATIA_VERSION, bn_code, bn_built, the size of real, the
 * date and the time. It is the first line of every printout with results.
 */
void bn_print_run(void);

/* ---------------------------------------------------------------------------------------------
   The foundation
   --------------------------------------------------------------------------------------------- */

/* The matrices are stored row by row. */

/* The size of real the library was built with. */
int bn_real_size(void);

/* The number of parameters of a model and the places in their buffer are
 * int64_t, so a model can have more parameters than an int holds, which is
 * about 2 billion. The sides of a matrix, like H, V and D, stay int.
 */

real bn_norm(const real *x, int64_t n, int nt);
void bn_matvec(const real *A, const real *x, real *y, int m, int n);  /* y = A x */
void bn_matvecT(const real *A, const real *x, real *y, int m, int n); /* y = A^T x */

/* The operator norm of the m x n matrix A for the vector norm nt. For L1 it is
 * the largest column sum and for L-infinity the largest row sum, and both are
 * exact. For L2 the power method is used with iters steps, which gives an
 * estimate from below. The buffers are v[ n ], u[ m ] and w[ n ].
 */
real bn_opnorm(const real *A, int m, int n, int nt, int iters, real *v, real *u, real *w);

/* The exact operator norm of the m x n matrix A in L2, which is its largest
 * singular value. It is found with the Jacobi method on a copy of A in double.
 * The result can be too large by a fraction of about 1e-10, but it is never too
 * small by more than rounding, so a guarantee can be checked with it. The cost
 * grows like m * m * n, so it is meant for checks and not for every step.
 */
double bn_opnorm_l2(const real *A, int m, int n);

/* Scales A so that its norm drops from current to target. Nothing is done when
 * the norm is already smaller.
 */
void bn_clamp_norm(real *A, int64_t count, real current, real target);

/* ---------------------------------------------------------------------------------------------
   Training
   --------------------------------------------------------------------------------------------- */

/* Random numbers. The same seed always gives the same sequence. */

typedef struct
{
   uint64_t state;
} bn_rng;

void bn_rng_seed(bn_rng *rng, uint64_t seed);
double bn_rng_uniform(bn_rng *rng); /* uniform in [ -1, 1 ) */
double bn_rng_normal(bn_rng *rng);  /* normal with mean 0 and standard deviation 1 */

/* The Adam optimizer with decoupled weight decay (AdamW, Loshchilov and Hutter,
 * arXiv:1711.05101): before the Adam step every parameter is multiplied by
 * 1 - lr decay. With decay 0 it is plain Adam.
 */

typedef struct
{
   int64_t n;
   long t;
   real *m;
   real *v;
} bn_adam;

bn_adam *bn_adam_new(int64_t n);
void bn_adam_free(bn_adam *adam);
void bn_adam_step(bn_adam *adam, real *p, const real *grad, double lr, double decay);

/* ---------------------------------------------------------------------------------------------
   Memory
   --------------------------------------------------------------------------------------------- */

/* The recurrent network reads a sequence, one input x[ X ] in every step, and
 * its state starts from zeros. The neurons are divided into equal groups of
 * m = H / groups neighbouring neurons, and every group has one gate and its own
 * matrix W_j[ m x m ]. A neuron of group j also reads the neurons of earlier
 * groups through the weights C_j, which have no limit. With reach = 0 these are
 * all the groups 0 .. j - 1, and with reach = R only the R groups right before
 * it, j - R .. j - 1. This is the step of group j, where h_<j are the neurons
 * it reads.
 *
 *    h_j <- g_j h_j + ( 1 - g_j ) tanh( W_j h_j + C_j h_<j + U_j x + b_j )
 *    g_j  = sigmoid( V_j x + c_j )
 *
 * The parameters lie in one buffer in the order W[ H x m ], C, U[ H x X ],
 * b[ H ], V[ groups x X ] and c[ groups ]. A row of W has the m weights of one
 * neuron, which come from the neurons of its group, and the matrices W_j lie
 * one after another. The weights C start at bn_rnn_cross_at and there are
 * bn_rnn_cross_size of them, and the row of a neuron has one weight for every
 * neuron it reads from the earlier groups.
 *
 * When limit is above 0, the L2 norm of every W_j is kept at most at the limit.
 * Group j then shrinks the difference of two of its states to
 * g_j + ( 1 - g_j ) limit, which is below 1 with a limit below 1. The matrix of
 * the whole step is block triangular, so the step is a contraction in a norm
 * weighted over the groups, in which the later groups weigh less.
 */

typedef struct
{
   int H;        /* neurons of the state */
   int X;        /* numbers in the input of one step */
   int groups;   /* number of groups, has to divide H */
   double limit; /* limit of the L2 norm of every W_j, 0 means no limit */
   int reach;    /* number of earlier groups read by a group, 0 means all */
} bn_rnn;

/* The number of parameters of the network. */
int64_t bn_rnn_size(const bn_rnn *net);

/* The same number, computed from the sizes alone and not from the places in
 * the buffer. It was the only one in int64_t when bn_rnn_size was an int.
 */
int64_t bn_rnn_count(const bn_rnn *net);

/* A gate starts from g = 1 - 1/L, which helps the memory to reach the length L.
 * The limit is applied at the end.
 */
void bn_rnn_init(const bn_rnn *net, bn_rng *rng, int L, real *p);

/* Multiplies by keep the matrices of the network, which are W, the weights
 * between the groups, U and V. The biases b and c are left. It is weight decay
 * only on the matrices, see bn_lm_setup.
 */
void bn_rnn_decay(const bn_rnn *net, real *p, double keep);

/* Applies the limit. Every W_j is scaled on its own by its norm from the power
 * method. This is an estimate from below, so the real norm can stay a little
 * above the limit.
 */
void bn_rnn_clamp(const bn_rnn *net, real *p);

/* The same, but the norm is exact and comes from bn_opnorm_l2. It costs more,
 * but afterwards the norm is certainly not above the limit.
 */
void bn_rnn_clamp_exact(const bn_rnn *net, real *p);

/* The exact L2 norm of W, which is the largest of the norms of W_j. */
double bn_rnn_norm(const bn_rnn *net, const real *p);

/* The exact norm of W in the norm nt, which is 0, 1 or 2. It is the largest of
 * the norms of W_j, which is the norm of the whole matrix made of the blocks.
 */
double bn_rnn_norm_of(const bn_rnn *net, const real *p, int nt);

/* The norm of W_j of one group, counted from 0. */
double bn_rnn_norm_group(const bn_rnn *net, const real *p, int group, int nt);

/* The place and the number of the weights between the groups in the buffer of
 * the parameters.
 */
int64_t bn_rnn_cross_at(const bn_rnn *net);

int64_t bn_rnn_cross_size(const bn_rnn *net);

/* Tells in which norms the step is a contraction of the state with these
 * weights. It is computed from W and not from the settings.
 *
 * The result is a sum. 1 is added when the norm of every W_j in L-infinity is
 * below 1, and 2 when it is below 1 in L2. The contraction is then in the norm
 * weighted over the groups, and the weights between the groups do not enter
 * the norm of W. When the result is 0, there is no guarantee.
 */
int bn_rnn_contracts(const bn_rnn *net, const real *p);

/* One step. The new state goes to out[ H ], which is a different buffer than h,
 * and the gates go to gate[ H ], the same number for all neurons of a group.
 */
void bn_rnn_step(const bn_rnn *net, const real *p, const real *x, const real *h, real *out, real *gate);

/* Buffers for one sequence, with the states needed later by bn_rnn_backward. */
typedef struct
{
   const bn_rnn *net;
   int L;      /* length of the last sequence */
   real *h;    /* states h_0 .. h_L */
   real *cand; /* tanh( ... ) in every step */
   real *gate; /* g in every step */
   real *tmp;
} bn_rnn_run;

bn_rnn_run *bn_rnn_run_new(const bn_rnn *net, int maxL);
void bn_rnn_run_free(bn_rnn_run *run);

/* Reads x[ L x X ] and leaves the states in run->h. */
void bn_rnn_forward(bn_rnn_run *run, const real *p, const real *x, int L);

/* The same, but the state starts from h0[ H ] and not from zeros. With h0 NULL
 * it is bn_rnn_forward. In bn_rnn_backward nothing goes back into h0, so the
 * gradient is cut there.
 */
void bn_rnn_forward_from(bn_rnn_run *run, const real *p, const real *x, const real *h0, int L);

/* Called after bn_rnn_forward. In gh[ L x H ] the row gh[ t ] is dL/dh_{t+1}
 * computed directly, without the part that goes through the later steps. The
 * gradient is added to grad. In gx[ L x X ] the value of dL/dx is set, and gx
 * can be NULL.
 */
void bn_rnn_backward(bn_rnn_run *run, const real *p, const real *x, const real *gh, real *grad, real *gx);

/* ---------------------------------------------------------------------------------------------
   Buffers for xDev
   --------------------------------------------------------------------------------------------- */

/* A buffer of numbers in the memory of the library, made for xDev programs. */
real *bn_buffer_new(int n); /* n zeros, or NULL when there is not enough memory */
void bn_buffer_free(real *buffer);
real bn_buffer_get(const real *buffer, int i);
void bn_buffer_set(real *buffer, int i, real value);

/* ---------------------------------------------------------------------------------------------
   The tokenizer
   --------------------------------------------------------------------------------------------- */

/* The byte tokenizer. A token is one byte of the file and nothing is learned.
 */

#define BN_TOKENS 256

/* A token of the language model. It is a byte from 0 to 255 or a token of a BPE
 * dictionary, which has at most BN_TOK_MAX_VOCAB = 65536 of them.
 */
typedef uint16_t bn_token;

/* Reads the whole file as tokens, which are released with free, and puts their
 * number in count. A line end CRLF is read as LF, so a text saved on Windows
 * gives the same tokens. NULL is returned when the file is missing or empty.
 */
unsigned char *bn_text_load(const char *file, long *count);

/* Gives a copy in UTF-8 of the argument of the program with the number index.
 * The copy is released with free, and argc and argv come from main. On Windows
 * the Polish letters in argv are in the code page of the system, so the text is
 * taken from the command line. NULL is returned when there is no such argument
 * or not enough memory.
 */
char *bn_text_argument(int argc, char **argv, int index);

/* On Windows the output of the console is switched to UTF-8, so that Polish
 * letters are shown right, and the earlier setting is restored when the program
 * ends. The input stays as it was, so Polish letters typed in the console do
 * not come in UTF-8. On other systems and without a console nothing is done.
 */
void bn_text_console(void);

/* BPE on UTF-8 bytes. The tokens 0 to 255 are bytes. A rule ( a, b ) joins two
 * neighbouring tokens into a new one, and rule number i, counted from 0, makes
 * the token 256 + i. The text is first divided into chunks, which are words,
 * and no pair crosses their borders. Unlike with bn_alloc, NULL or -1 is
 * returned when there is not enough memory.
 *
 *    bn_tok *tok = bn_tok_new();
 *    bn_tok_train( tok, text, size, 4096 );
 *    bn_tok_save( tok, "dictionary.bpe" );
 *    ids  = bn_tok_encode( tok, text, size, &count );
 *    back = bn_tok_decode( tok, ids, count, &back_size );
 *    bn_tok_free( tok );
 */

#define BN_TOK_BYTES 256       /* number of tokens in a dictionary without rules */
#define BN_TOK_MAX_VOCAB 65536 /* a token fits in 2 bytes */
#define BN_TOK_MAX_CHUNK 64    /* the longest chunk in bytes */

typedef struct bn_tok bn_tok;

bn_tok *bn_tok_new(void); /* a dictionary of bytes only, or NULL when there is not enough memory */
void bn_tok_free(bn_tok *tok);
void bn_tok_reset(bn_tok *tok); /* removes all rules */

int bn_tok_vocab(const bn_tok *tok); /* number of tokens, which is 256 + the number of rules */
int bn_tok_rules(const bn_tok *tok);

/* Puts rule number i, counted from 0, in *a and *b. When there is no such rule,
 * 0 is returned.
 */
int bn_tok_rule(const bn_tok *tok, int i, int *a, int *b);

/* Adds a rule and returns the number of the new token. When a or b is not a
 * token of the dictionary, the pair already has a rule, the dictionary is full
 * or there is not enough memory, -1 is returned.
 */
int bn_tok_add_rule(bn_tok *tok, int a, int b);

/* The length of the chunk that starts at text[ pos ]. A chunk is a run of bytes
 * of one class, which can have one space before it, and it has at most 64
 * bytes. The classes are letters, digits, spaces and the rest. In the text Ala
 * ma 12 the chunks are Ala, and then ma and 12 with the space before them.
 *
 * Bytes from 128 up are treated as letters, so words are not cut at Polish
 * letters. The same goes for Polish quotation marks, the dash and the ellipsis,
 * so the word Lalka in quotation marks is one chunk.
 */
size_t bn_tok_chunk(const void *text, size_t pos, size_t size);

/* Learns the rules from scratch, until the dictionary has vocab tokens or no
 * pair occurs twice. When two pairs are equally frequent, the one with the
 * smaller key a * 65536 + b wins, so the result can always be repeated. The
 * number of rules is returned, or -1 when there is not enough memory.
 */
int bn_tok_train(bn_tok *tok, const void *text, size_t size, int vocab);

/* Turns text into tokens and puts their number in *count. The rules are used in
 * the order in which they were made, so the oldest one that fits always comes
 * first. NULL is returned when there is not enough memory.
 */
int *bn_tok_encode(const bn_tok *tok, const void *text, size_t size, size_t *count);

/* Turns tokens back into the bytes of the text and puts their number in *size.
 * One more zero stands after the last byte. NULL is returned when a token is
 * not in the dictionary or there is not enough memory.
 */
void *bn_tok_decode(const bn_tok *tok, const int *ids, size_t count, size_t *size);

/* Writes a text file. The first line is SPATIA-BPE 1, the second has the number
 * of rules, and then every rule a b has its own line. The result is 1 when the
 * file was saved and 0 when it was not. The file is written as in bn_temp_open.
 */
int bn_tok_save(const bn_tok *tok, const char *file);

/* The result is 1 when the file was loaded. It is 0 when the file is missing,
 * empty or damaged, and the dictionary is then left unchanged. The lines can
 * end with LF or CRLF.
 */
int bn_tok_load(bn_tok *tok, const char *file);

/* The FNV-1a checksum of the rules. Different dictionaries have different sums,
 * except in extremely rare cases.
 */
uint64_t bn_tok_checksum(const bn_tok *tok);

/* Reads a text file as tokens of the model, which are released with free. When
 * dictionary is NULL or a minus, a token is a byte and *vocab is 256. Otherwise
 * dictionary is a file made by bn_tok_save and *vocab is the number of its
 * tokens.
 *
 * The number of tokens goes to *count. In *predicted there is the number of
 * bytes of the text in all tokens but the first, which are the ones predicted
 * in bn_lm_bits. The result of bn_lm_bits divided by it gives the bits per
 * byte. NULL is returned when the file is missing or empty, the dictionary is
 * wrong or there is not enough memory.
 */
bn_token *bn_text_tokens(const char *file, const char *dictionary, long *count, long *predicted, int *vocab);

/* ---------------------------------------------------------------------------------------------
   The language model
   --------------------------------------------------------------------------------------------- */

/* The language model gives the scores of the next token in every place of a
 * window of tokens. Every window starts from a zero state. All tokens have to
 * be smaller than V.
 *
 * A token is turned into D numbers from a table. They are read by the network
 * from recurrent.c with H neurons in groups, and the scores are O h + o. The
 * parameters lie in the order of the network, the table[ V x D ], O[ V x H ]
 * and o[ V ], and the network takes bn_rnn_size numbers.
 *
 * With head = n above 0 the readout has a middle layer z = tanh( A h + a ) and
 * the scores are O z + o. The parameters are then the network, the
 * table[ V x D ], A[ n x H ], a[ n ], O[ V x n ] and o[ V ].
 *
 * With lnorm = 1, which needs head above 0, the outputs of the middle layer are
 * normalised before O. This gives u = w ( z - mean ) / deviation + b, where
 * w[ head ] and b[ head ] are learned and lie at the end of the parameters,
 * after o[ V ].
 *
 * With layers = K above 1 the state has K layers, each one a network from
 * recurrent.c with H neurons. The first layer reads the token. Every layer
 * above it reads, in place of the token, the sum of the new states of all
 * layers below it, made in the same step, after a norm
 * u = w ( x - mean ) / deviation + b of its own, and the readout reads the sum
 * of the new states of all layers. The stacking of recurrent layers is known
 * from deep recurrent networks, see R. Pascanu, C. Gulcehre, K. Cho and
 * Y. Bengio, How to Construct Deep Recurrent Neural Networks, arXiv:1312.6026.
 * The sum is the skip connection of K. He, X. Zhang, S. Ren and J. Sun, Deep
 * Residual Learning for Image Recognition, arXiv:1512.03385, and the norm is
 * the one of J. Ba, J. Kiros and G. Hinton. The networks of the layers above
 * the first lie after the parameters of a model with one layer, one after
 * another, and each takes bn_rnn_size numbers of a network with X = H. The
 * w[ H ] and b[ H ] of the norm of every layer above the first lie at the
 * very end. A layer depends only on the layers below it, so the matrix of the
 * whole step stays block triangular and the step is a contraction when every
 * layer is. The gates of the first layer start from g = 1 - 1/memory and those
 * of the layers above it from g = 1/memory, so that a token goes through all
 * layers in the step in which it is read and not as 1/memory of itself per
 * layer.
 *
 * With tied = 1, which needs head = D, the table of tokens is also the matrix
 * O, so O is not kept and the scores are table u + o. The table then starts
 * from weights up to 1 / sqrt( D ), and the numbers of a token read by the
 * network are multiplied by sqrt( D ), as in Gemma 3. The tying comes from
 * O. Press and L. Wolf, Using the Output Embedding to Improve Language Models,
 * arXiv:1608.05859, and H. Inan, K. Khosravi and R. Socher, Tying Word Vectors
 * and Word Classifiers, arXiv:1611.01462.
 *
 * The middle layer and the norm work outside the loop of the state, so the
 * contraction is not changed by them.
 */

typedef struct
{
   int V;        /* number of tokens, at most BN_TOK_MAX_VOCAB */
   int D;        /* numbers for a token */
   int H;        /* neurons of the state */
   double limit; /* limit of the L2 norm of every W_j, 0 means no limit */
   int memory;   /* a gate starts from g = 1 - 1/memory, and in a layer above the first from 1/memory */
   int groups;   /* number of groups of neurons, has to divide H */
   int head;     /* number of tanh neurons in the middle layer of the readout, 0 means none */
   int lnorm;    /* with head above 0, 1 for LayerNorm before O */
   int reach;    /* number of earlier groups read by a group, 0 means all */
   int layers;   /* layers of the state, and 0 means 1 as in the models from before the layers */
   int tied;     /* 1 when the table of tokens is also the matrix O, which needs head = D */
} bn_lm;

typedef struct bn_lm_run bn_lm_run;

/* The number of layers of the state, which is at least 1. */
int bn_lm_layers(const bn_lm *lm);

/* The number of parameters of the model. */
int64_t bn_lm_size(const bn_lm *lm);

/* Multiplies the scores of the next token by factor: O and o are multiplied, so
 * a factor below 1 makes the probabilities flatter. The state, the norms of W_j
 * and the contraction are not changed. With tied = 1 the matrix O is the table
 * of tokens, which is also read by the network, so nothing is changed and the
 * result is 0. Otherwise it is 1.
 */
int bn_lm_scale_scores(const bn_lm *lm, real *p, double factor);

/* The sum of |weights| in every row and column of every W_j is at most 0.5 at
 * the start, whatever H and the limit are. The norm of W_j is then at most 0.5
 * in L-infinity and in L2, so with a limit of at least 0.5 a model starts from
 * the same weights as without a limit.
 */
void bn_lm_init(const bn_lm *lm, bn_rng *rng, real *p);

/* Applies the limit of the norm of every W_j with bn_rnn_clamp, which uses an
 * estimate from below.
 */
void bn_lm_clamp(const bn_lm *lm, real *p);

/* The same with the exact norm from bn_rnn_clamp_exact. */
void bn_lm_clamp_exact(const bn_lm *lm, real *p);

/* The exact L2 norm of W. */
double bn_lm_norm(const bn_lm *lm, const real *p);

/* The exact norm of W in the norm nt, which is 0, 1 or 2. */
double bn_lm_norm_of(const bn_lm *lm, const real *p, int nt);

/* The norm of W_j of one group from bn_rnn_norm_group. The groups of all layers
 * are counted one after another, from 0 to bn_lm_layers x groups - 1.
 */
double bn_lm_norm_group(const bn_lm *lm, const real *p, int group, int nt);

/* Tells in which norms the step is a contraction of the state, as in
 * bn_rnn_contracts. The result is 0, 1, 2 or 3.
 */
int bn_lm_contracts(const bn_lm *lm, const real *p);

/* Buffers for windows of up to maxL tokens. NULL is returned when maxL is below
 * 1 or when lnorm is used without a middle layer in the readout.
 */
bn_lm_run *bn_lm_run_new(const bn_lm *lm, int maxL);
void bn_lm_run_free(bn_lm_run *run);

/* After ids[ 0..t ] the model predicts ids[ t + 1 ], so ids has L + 1 tokens.
 * The mean of -ln P over the L places is returned. The gradient of this mean is
 * added to grad, which can be NULL.
 */
double bn_lm_loss(bn_lm_run *run, const real *p, const bn_token *ids, int L, real *grad);

/* The same with a warm-up. The first warm tokens of ids are only read, from a
 * zero state, and the window of L predictions starts from the state they leave,
 * so ids has warm + L + 1 tokens. The loss and the gradient come from the
 * window alone. Nothing goes back through the warm-up, so the gradient is cut
 * at the start of the window and is not the exact gradient of this loss.
 *
 * In the warm-up the whole model is used, without dropout. With warm = 0 it is
 * bn_lm_loss. The state kept for bn_lm_feed in this run is overwritten.
 */
double bn_lm_loss_warm(bn_lm_run *run, const real *p, const bn_token *ids, int warm, int L, real *grad);

/* Sets the dropout in bn_lm_loss for this run. The part of the numbers to
 * switch off is given in rate, from 0 to 0.9. A new run starts with 0, which
 * means no dropout.
 *
 * The numbers are switched off at the input of the network, which comes from
 * the table of tokens, and at the output of the middle layer of the readout
 * when head is above 0. Both lie outside the loop of the state, so the
 * contraction is not changed. The same seed switches off the same numbers. In
 * bn_lm_next, bn_lm_feed and bn_lm_bits the whole model is always used.
 */
void bn_lm_run_drop(bn_lm_run *run, double rate, uint64_t seed);

/* Draws the numbers by which bn_lm_loss multiplies with this dropout in a
 * window of L places: keepX[ L x D ] for the numbers of the tokens and
 * keepZ[ L x head ] for the outputs of the middle layer, which is not touched
 * when head is 0. Every number is 0 or 1 / ( 1 - rate ), so the mean does not
 * change. With it the same numbers can be switched off somewhere else, for
 * example on a graphics card.
 */
void bn_lm_keep(const bn_lm *lm, double rate, uint64_t seed, int L, real *keepX, real *keepZ);

/* Puts in prob[ V ] the probabilities of the token after ids[ 0..L-1 ], where L
 * is at least 1.
 */
void bn_lm_next(bn_lm_run *run, const real *p, const bn_token *ids, int L, real *prob);

/* Here the text is read one token at a time. In bn_lm_feed a token smaller than
 * V is added and prob[ V ] of the next one is given. A new text is started with
 * bn_lm_reset, and a new run is already cleared.
 *
 * The state is kept between the calls, so the whole text is remembered and a
 * token is one step of the network. As long as the text fits in the window used
 * in training, the result is the same as from bn_lm_next. After that the model
 * works on a sequence longer than in training.
 */
void bn_lm_reset(bn_lm_run *run);
void bn_lm_feed(bn_lm_run *run, const real *p, int token, real *prob);

/* The gates g[ bn_lm_layers x H ] from the last bn_lm_feed, layer after layer,
 * the same number for all neurons of a group. They can only be read.
 */
const real *bn_lm_gates(const bn_lm_run *run);

/* The numbers read by the matrix of the scores after the last bn_lm_feed: the
 * head outputs of the middle layer of the readout, after its norm when the
 * model has one, or the H numbers of the state when head = 0. They can only be
 * read. These are the keys of the cache in bn_lm_bits_cache.
 */
const real *bn_lm_read(const bn_lm_run *run);

/* Draws a token from prob^( 1 / temperature ). When temperature is 0 or below,
 * the most probable token is taken.
 */
int bn_lm_sample(const real *prob, int V, double temperature, bn_rng *rng);

/* The prompt is read by the model and then the most probable tokens are written
 * until the end of the line, but no more of them than given in most. Empty
 * lines and spaces at the beginning are skipped.
 *
 * The prompt is given in bytes. The BPE dictionary is given in tok, and NULL
 * means that a token is a byte. The run comes from bn_lm_run_new( lm, 1 ) and
 * prob has V numbers. The text is returned with a zero at the end and is
 * released with free, and its number of bytes goes to *size. This is how the
 * model writes in the window of desktop/spatia.
 */
char *bn_lm_reply(const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                  const char *prompt, long promptSize, int most, long *size);

/* The same, but the text also comes piece by piece. After every token piece is
 * called with the new bytes, which can end in the middle of a UTF-8 character.
 * When there are no new bytes, for example after every token of the prompt, it
 * is called with size 0. When piece returns 0, the model stops and the text
 * written so far is the result. It works in the thread in which the function
 * was called.
 */
typedef int (*bn_lm_piece)(void *cargo, const char *text, long size);
char *bn_lm_reply_pieces(const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                         const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo, long *size);

/* The same for a model kept packed in memory, see bn_lm_small_load. */
typedef struct bn_lm_small bn_lm_small;
char *bn_lm_small_reply_pieces(bn_lm_small *s, real *prob, const bn_tok *tok, const char *prompt, long promptSize,
                               int most, bn_lm_piece piece, void *cargo, long *size);

/* The sum of -log2 P of all tokens but the first, in windows of L predictions
 * one after another. Every window starts from a zero state. Divided by
 * count - 1 it gives the bits per token. When there is an error, the result is
 * -1.
 */
double bn_lm_bits(const bn_lm *lm, const real *p, const bn_token *ids, long count, int L);

/* The same windows, but before every window the model reads the warm tokens
 * that stand before it in the text, or fewer at the beginning of the text, as
 * in bn_lm_loss_warm. The same tokens are scored, so the result can be compared
 * with bn_lm_bits. With warm = 0 it is bn_lm_bits.
 */
double bn_lm_bits_warm(const bn_lm *lm, const real *p, const bn_token *ids, long count, int L, int warm);

/* The same sum when the whole text is read once with bn_lm_feed and the state
 * is never set to zero. This is how the model reads a text longer than the
 * window used in training. It works in one thread.
 */
double bn_lm_bits_carried(const bn_lm *lm, const real *p, const bn_token *ids, long count);

/* The same sums when the model also looks back at the tokens it has read, with
 * a cache. The model is not changed and nothing is trained. In every place t
 * of the text the numbers k_t read by the matrix of the scores, see
 * bn_lm_read, are kept together with the token that came next. The cache
 * holds the last size such pairs, also from before the window, and gives its
 * own probabilities of the next token:
 *
 *    P_cache( w ) = sum of exp( theta k_t . k_i ) over the pairs i whose token is w,
 *                   divided by the same sum over all pairs of the cache
 *    P( w )       = ( 1 - lambda ) P_model( w ) + lambda P_cache( w )
 *
 * So a token that followed a similar place a moment ago becomes more likely.
 * With theta = 0 every pair counts the same and the cache is how often the
 * token occurred among the last size ones. With lambda = 0 the result is that
 * of bn_lm_bits_warm or bn_lm_bits_carried. In a place where the cache is
 * still empty the model is used alone. The cache lies outside the loop of the
 * state, so the contraction is not changed.
 *
 * This is the neural cache model with linear interpolation of E. Grave,
 * A. Joulin and N. Usunier, Improving Neural Language Models with a Continuous
 * Cache, arXiv:1612.04426. As there, theta and lambda are not learned and have
 * to be chosen on a text that is not the one the result is given for.
 *
 * With L above 0 the windows are those of bn_lm_bits_warm, and with L = 0 the
 * state is never set to zero, as in bn_lm_bits_carried, and warm is not used.
 * The text is read once for all the thetas numbers of theta, 0 or more, and
 * all the lambdas numbers of lambda, from 0 to below 1, and the sums are left
 * in bits[ thetas x lambdas ], theta after theta. The result is 1, and 0 when
 * the model cannot be run or a number is wrong, and bits is then not set.
 */
int bn_lm_bits_cache(const bn_lm *lm, const real *p, const bn_token *ids, long count, int L, int warm, int size,
                     const double *theta, int thetas, const double *lambda, int lambdas, double *bits);

/* A check for bn_lm_bits. It is the same sum for a model that knows only how
 * often the tokens occur and does not look at the earlier ones. The frequencies
 * are computed from the same tokens of this text, all but the first, so no such
 * model can get a smaller sum. A language model that does not get less has
 * learned nothing more than the frequencies. When count is below 2, the result
 * is -1.
 */
double bn_lm_bits_frequency(const bn_token *ids, long count);

/* In every step of training a batch of random windows is taken, then Adam is
 * used and then the limit is applied with bn_lm_clamp. After the last of
 * setup.steps steps and after every later one the limit is applied exactly with
 * bn_lm_clamp_exact, so in a finished model the norm of every W_j is certainly
 * not above the limit.
 *
 * With dropout every window draws its own numbers to switch off. The file with
 * the training state is not changed by drop, decay, matrices or warm, so the
 * same values have to be given again when training is resumed.
 *
 * With warm above 0 the model first reads the warm tokens that stand before
 * the window in the text, or fewer at the beginning of the text, and the window
 * starts from the state they leave. The windows are drawn as without it.
 *
 * A function set with bn_lm_trainer_batch gets only the starts of the windows,
 * so it has to do the warm-up and the dropout itself, the dropout with
 * bn_lm_drop_seed and bn_lm_keep.
 */
typedef struct
{
   int L; /* predictions in a window */
   int batch;
   long steps; /* the learning rate falls linearly from lr to 0.1 lr in this many steps */
   double lr;
   double clip;  /* largest norm of the gradient, 0 means no clipping */
   double drop;  /* dropout as in bn_lm_run_drop, 0 means none */
   double decay; /* weight decay as in bn_adam_step, 0 means none */
   int matrices; /* 1 when only the matrices decay and not the biases and the norm, 0 when all parameters */
   int warm;     /* tokens read before every window as in bn_lm_loss_warm, 0 means none */
} bn_lm_setup;

typedef struct bn_lm_trainer bn_lm_trainer;

bn_lm_trainer *bn_lm_trainer_new(const bn_lm *lm, const bn_lm_setup *setup);
void bn_lm_trainer_free(bn_lm_trainer *trainer);

/* Does one step. The loss of these windows from before the step is returned in
 * bits per token, or -1 when count is not above L.
 */
double bn_lm_trainer_step(bn_lm_trainer *trainer, real *p, const bn_token *ids, long count,
                          bn_rng *rng);

/* A function that computes the windows of one step somewhere else, for example
 * on a graphics card. The windows start at at[ 0..batch-1 ] in ids. The sum of
 * the gradients of the windows is put in grad, which has bn_lm_size numbers,
 * and the sum of their losses in nats per token is returned. It is the same
 * that bn_lm_loss gives for every window. After bn_lm_trainer_batch the
 * trainer draws the windows as before and the rest of the step, which is the
 * clipping, Adam, the decay and the limit, does not change.
 */
typedef double (*bn_lm_batch_fn)(void *cargo, const real *p, const bn_token *ids, const long *at, int batch,
                                 int L, real *grad);
void bn_lm_trainer_batch(bn_lm_trainer *trainer, bn_lm_batch_fn fn, void *cargo);

/* The seed that the trainer gives to bn_lm_run_drop for window i of a step,
 * where step is the number of steps done before it and at is the start of the
 * window in the text. A function set with bn_lm_trainer_batch takes the seeds
 * from here and the numbers from bn_lm_keep, and then it switches off the same
 * numbers as the library.
 */
uint64_t bn_lm_drop_seed(long step, long at, int i);

/* A function that does the rest of a step in place of the library, which is
 * the mean of the gradient over the batch, the clipping, the decay, Adam and
 * the limit. It is used together with bn_lm_trainer_batch when the gradient,
 * the parameters and the moments of Adam stay somewhere else between the
 * steps, for example on a graphics card. The trainer then does not read grad
 * of the batch function and does not change p. rate is the learning rate of
 * this step, and last is 1 from the last of setup.steps steps on, when the
 * limit has to be applied exactly. The function adds 1 to adam->t, as
 * bn_adam_step does. Before the model or the state of training is saved, the
 * caller has to bring p and the moments in adam up to date.
 */
typedef void (*bn_lm_update_fn)(void *cargo, real *p, bn_adam *adam, double rate, int last);
void bn_lm_trainer_update(bn_lm_trainer *trainer, bn_lm_update_fn fn, void *cargo);

/* The number of steps done so far. */
long bn_lm_trainer_done(const bn_lm_trainer *trainer);

/* Saves the training state, which is the weights, Adam, the number of steps and
 * the rng from which the windows are drawn. Training loaded from such a file
 * goes on as if it had never been stopped. A number chosen by the program, for
 * example the seed, is given in id, and the length of the text in count. Both
 * are checked when the file is loaded. The result is 1 when the file was saved.
 */
int bn_lm_trainer_save(const bn_lm_trainer *trainer, const real *p, const bn_rng *rng, long id,
                       long count, const char *file);

/* The result is 1 when the file was loaded and p and rng were replaced. It is 0
 * when there is no file. It is -1 when the file is damaged or comes from other
 * training, with a different model, settings of the trainer, id, count or type
 * real. With 0 and -1 nothing is changed.
 */
int bn_lm_trainer_load(bn_lm_trainer *trainer, real *p, bn_rng *rng, long id, long count,
                       const char *file);

/* Saves the model with a header, its sizes and the parameters. The result is 1
 * when the file was saved. Here and in bn_lm_trainer_save a temporary file .tmp
 * is written first, so the previous file is not destroyed when the saving is
 * interrupted.
 *
 * A model whose number of parameters fits in int32 is written as
 * SPATIA-MODEL 2, the same file as before the number became int64_t. A bigger
 * model is written as SPATIA-MODEL 3, which keeps the number in int64. Both
 * are read by bn_lm_load, and the state of training follows the same rule.
 */
int bn_lm_save(const bn_lm *lm, const real *p, const char *file);

/* Saves the model packed, with bits = 8 or 16 bits for a weight in place of
 * the 32 or 64 of the type real, so the file is about 4 or 2 times smaller
 * than with float. The result is the number of bytes of the file, and 0 when
 * it was not saved. The file is SPATIA-MODEL 4, or 5 when the number of
 * parameters does not fit in int32.
 *
 * Every row of a matrix gets its own scale, the largest |weight| of the row
 * divided by 127 or 32767, and a weight is kept as the nearest whole number of
 * scales. Biases and the parameters of the norms are few and are kept as
 * float32. This is the rounding of weights after training with a scale for
 * every row, known as per-channel quantization, see R. Krishnamoorthi,
 * Quantizing deep convolutional networks for efficient inference: A
 * whitepaper, arXiv:1806.08342. Here only the weights in the file are rounded:
 * bn_lm_load turns them back into the type real, and all arithmetic stays as
 * it was.
 *
 * A block W_j has one scale for the whole block. Rounding can lift its L2
 * norm above the limit, and then the scale is lowered until the norm of the
 * block as bn_lm_load gives it is under the limit. So a packed model keeps
 * the contraction of the step. The number of blocks changed this way is left
 * in *shrunk, which can be NULL.
 *
 * The rounding changes the scores of the model, and how much has to be
 * measured, for example with bin/lm-eval on both files.
 */
int64_t bn_lm_save_packed(const bn_lm *lm, const real *p, int bits, const char *file, int *shrunk);

/* A packed model can also stay packed in memory and write text from there:
 * it then takes about 1 or 2 bytes for a weight in place of the 4 or 8 of the
 * type real, which is what matters on a small device. A weight is not turned
 * back into a number real. A row of a matrix is multiplied by the numbers it
 * reads as whole numbers and the sum is multiplied by the scale of the row
 * once, so the results are those of the same file read by bn_lm_load, up to
 * the order of the sums and, with REAL=float, the rounding of the weights to
 * float in bn_lm_load.
 *
 * bn_lm_small_load reads a file of bn_lm_save_packed and fills lm, which can
 * be NULL. NULL is returned when the file is wrong or is not packed. The model
 * reads one text at a time, as a run of bn_lm_feed does: bn_lm_small_reset
 * starts a new text, and a new model is already cleared, and
 * bn_lm_small_feed adds a token smaller than V and gives prob[ V ] of the
 * next one. bn_lm_small_bits is bn_lm_bits_carried, and it resets the text
 * first. bn_lm_small_bytes gives the memory the model takes and
 * bn_lm_small_model its sizes. bn_lm_small_reply_pieces is
 * bn_lm_reply_pieces for such a model, with prob of V numbers.
 */

bn_lm_small *bn_lm_small_load(const char *file, bn_lm *lm);
void bn_lm_small_free(bn_lm_small *s);
void bn_lm_small_reset(bn_lm_small *s);
void bn_lm_small_feed(bn_lm_small *s, int token, real *prob);
double bn_lm_small_bits(bn_lm_small *s, const bn_token *ids, long count);
int64_t bn_lm_small_bytes(const bn_lm_small *s);
void bn_lm_small_model(const bn_lm_small *s, bn_lm *lm);

/* Fills lm and returns the parameters, which are released with free. NULL is
 * returned when the file is wrong or has another type real, and lm is then left
 * unchanged. A packed file is read with any type real, and the parameters are
 * then the rounded ones.
 */
real *bn_lm_load(bn_lm *lm, const char *file);

#endif
