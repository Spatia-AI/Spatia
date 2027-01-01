/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: spatia.h
 *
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

#define SPATIA_VERSION "0.0.0"

// Allocate count times size bytes filled with zeros, end the program without memory
void *bn_alloc(size_t count, size_t size);

// Open the temporary file through which a file is saved
FILE *bn_temp_open(const char *file, char **temp);

// Close the temporary file and replace the file with it when the writing succeeded
int bn_temp_close(FILE *out, const char *file, char *temp, int ok);

// Return the short SHA-256 sum of the code the library was built from
const char *bn_code(void);

// Return the date and the time when the library was built
const char *bn_built(void);

// Print one line with the version, the code, the build, the size of real and the time
void bn_print_run(void);

// Return the size of real the library was built with
int bn_real_size(void);

// Return the norm nt of a vector
real bn_norm(const real *x, int64_t n, int nt);

// Compute y = A x
void bn_matvec(const real *A, const real *x, real *y, int m, int n);

// Compute y = A^T x
void bn_matvecT(const real *A, const real *x, real *y, int m, int n);

#define BN_DOT_PARTS 8

// Return the sum of a[ j ] * x[ j ] over n numbers, added in double
double bn_dot(const real *a, const real *x, int64_t n);

// Return the operator norm of the m x n matrix A for the vector norm nt
real bn_opnorm(const real *A, int m, int n, int nt, int iters, real *v, real *u, real *w);

// Return the exact L2 operator norm of the m x n matrix A
double bn_opnorm_l2(const real *A, int m, int n);

// Scale A so that its norm drops from current to target
void bn_clamp_norm(real *A, int64_t count, real current, real target);

typedef struct
{
   uint64_t state;
} bn_rng;

// Start the generator from a seed
void bn_rng_seed(bn_rng *rng, uint64_t seed);

// Draw a uniform number in [ -1, 1 )
double bn_rng_uniform(bn_rng *rng);

// Draw a normal number with mean 0 and standard deviation 1
double bn_rng_normal(bn_rng *rng);

typedef struct
{
   int64_t n;
   long t;
   real *m;
   real *v;
} bn_adam;

// Create the state of Adam for n parameters
bn_adam *bn_adam_new(int64_t n);

// Release the state of Adam
void bn_adam_free(bn_adam *adam);

// Do one step of Adam with the rate lr and the weight decay
void bn_adam_step(bn_adam *adam, real *p, const real *grad, double lr, double decay);

typedef struct
{
   int H;
   int X;
   int groups;
   double limit;
   int reach;
} bn_rnn;

// Return the number of parameters of the network
int64_t bn_rnn_size(const bn_rnn *net);

// Return the number of parameters computed from the sizes alone
int64_t bn_rnn_count(const bn_rnn *net);

// Set the starting parameters of the network
void bn_rnn_init(const bn_rnn *net, bn_rng *rng, int L, real *p);

// Multiply the matrices of the network by keep
void bn_rnn_decay(const bn_rnn *net, real *p, double keep);

// Apply the limit to the norm of every block W_j
void bn_rnn_clamp(const bn_rnn *net, real *p);

// Apply the limit with the exact norm from bn_opnorm_l2
void bn_rnn_clamp_exact(const bn_rnn *net, real *p);

// Return the exact L2 norm of W
double bn_rnn_norm(const bn_rnn *net, const real *p);

// Return the exact norm of W in the norm nt
double bn_rnn_norm_of(const bn_rnn *net, const real *p, int nt);

// Return the norm of W_j of one group
double bn_rnn_norm_group(const bn_rnn *net, const real *p, int group, int nt);

// Return the place of the weights between the groups
int64_t bn_rnn_cross_at(const bn_rnn *net);

// Return the number of the weights between the groups
int64_t bn_rnn_cross_size(const bn_rnn *net);

// Tell in which norms the step is a contraction of the state
int bn_rnn_contracts(const bn_rnn *net, const real *p);

// Do one step of the network from the state h to out
void bn_rnn_step(const bn_rnn *net, const real *p, const real *x, const real *h, real *out, real *gate);

typedef struct
{
   const bn_rnn *net;
   int L;
   real *h;
   real *cand;
   real *gate;
   real *tmp;
} bn_rnn_run;

// Create the buffers for windows of up to maxL tokens
bn_rnn_run *bn_rnn_run_new(const bn_rnn *net, int maxL);

// Release the buffers of a run
void bn_rnn_run_free(bn_rnn_run *run);

// Read x[ L x X ] from a zero state and leave the states in run->h
void bn_rnn_forward(bn_rnn_run *run, const real *p, const real *x, int L);

// Read x[ L x X ] from the state h0[ H ]
void bn_rnn_forward_from(bn_rnn_run *run, const real *p, const real *x, const real *h0, int L);

// Compute the gradient after bn_rnn_forward
void bn_rnn_backward(bn_rnn_run *run, const real *p, const real *x, const real *gh, real *grad, real *gx);

// Create a buffer of n zeros, NULL without memory
real *bn_buffer_new(int n);

// Release a buffer
void bn_buffer_free(real *buffer);

// Return the number i of a buffer
real bn_buffer_get(const real *buffer, int i);

// Set the number i of a buffer
void bn_buffer_set(real *buffer, int i, real value);

#define BN_TOKENS 256

typedef uint16_t bn_token;

// Read the whole file and put the number of its bytes in count
unsigned char *bn_text_load(const char *file, long *count);

// Return a copy in UTF-8 of the argument of the program with the number index
char *bn_text_argument(int argc, char **argv, int index);

// Switch the output of the console to UTF-8 on Windows
void bn_text_console(void);

#define BN_TOK_BYTES 256
#define BN_TOK_MAX_VOCAB 65536
#define BN_TOK_MAX_CHUNK 64

typedef struct bn_tok bn_tok;

// Create a dictionary of bytes only, NULL without memory
bn_tok *bn_tok_new(void);

// Release a dictionary
void bn_tok_free(bn_tok *tok);

// Remove all rules
void bn_tok_reset(bn_tok *tok);

// Return the number of tokens, which is 256 + the number of rules
int bn_tok_vocab(const bn_tok *tok);

// Return the number of rules
int bn_tok_rules(const bn_tok *tok);

// Put rule number i in *a and *b
int bn_tok_rule(const bn_tok *tok, int i, int *a, int *b);

// Add a rule and return the number of the new token
int bn_tok_add_rule(bn_tok *tok, int a, int b);

// Return the length of the chunk that starts at text[ pos ]
size_t bn_tok_chunk(const void *text, size_t pos, size_t size);

// Learn the rules from a text until the dictionary has vocab tokens
int bn_tok_train(bn_tok *tok, const void *text, size_t size, int vocab);

// Turn text into tokens and put their number in *count
int *bn_tok_encode(const bn_tok *tok, const void *text, size_t size, size_t *count);

// Turn tokens back into the bytes of the text and put their number in *size
void *bn_tok_decode(const bn_tok *tok, const int *ids, size_t count, size_t *size);

// Save a dictionary to a text file
int bn_tok_save(const bn_tok *tok, const char *file);

// Load a dictionary from a file, return 1 when it was loaded
int bn_tok_load(bn_tok *tok, const char *file);

// Return the FNV-1a checksum of the rules
uint64_t bn_tok_checksum(const bn_tok *tok);

// Read a text file as tokens of the model
bn_token *bn_text_tokens(const char *file, const char *dictionary, long *count, long *predicted, int *vocab);

typedef struct
{
   int V;
   int D;
   int H;
   double limit;
   int memory;
   int groups;
   int head;
   int lnorm;
   int reach;
   int layers;
   int tied;
} bn_lm;

typedef struct bn_lm_run bn_lm_run;

// Return the number of layers of the state
int bn_lm_layers(const bn_lm *lm);

// Return the number of parameters of the model
int64_t bn_lm_size(const bn_lm *lm);

// Multiply the scores of the next token by factor
int bn_lm_scale_scores(const bn_lm *lm, real *p, double factor);

// Set the starting parameters of the model
void bn_lm_init(const bn_lm *lm, bn_rng *rng, real *p);

// Apply the limit to the norm of every block W_j
void bn_lm_clamp(const bn_lm *lm, real *p);

// Apply the limit with the exact norm
void bn_lm_clamp_exact(const bn_lm *lm, real *p);

// Return the exact L2 norm of W
double bn_lm_norm(const bn_lm *lm, const real *p);

// Return the exact norm of W in the norm nt
double bn_lm_norm_of(const bn_lm *lm, const real *p, int nt);

// Return the norm of W_j of one group
double bn_lm_norm_group(const bn_lm *lm, const real *p, int group, int nt);

// Tell in which norms the step is a contraction of the state
int bn_lm_contracts(const bn_lm *lm, const real *p);

// Create the buffers for windows of up to maxL tokens
bn_lm_run *bn_lm_run_new(const bn_lm *lm, int maxL);

// Release the buffers of a run
void bn_lm_run_free(bn_lm_run *run);

// Return the mean loss of a window of L predictions and add its gradient to grad
double bn_lm_loss(bn_lm_run *run, const real *p, const bn_token *ids, int L, real *grad);

// Return the loss of a window read after a warm-up of warm tokens
double bn_lm_loss_warm(bn_lm_run *run, const real *p, const bn_token *ids, int warm, int L, real *grad);

// Set the dropout in bn_lm_loss for this run
void bn_lm_run_drop(bn_lm_run *run, double rate, uint64_t seed);

// Draw the numbers by which bn_lm_loss multiplies with this dropout
void bn_lm_keep(const bn_lm *lm, double rate, uint64_t seed, int L, real *keepX, real *keepZ);

// Put in prob[ V ] the probabilities of the token after ids[ 0..L-1 ]
void bn_lm_next(bn_lm_run *run, const real *p, const bn_token *ids, int L, real *prob);

// Set the state to zero before a text is read one token at a time
void bn_lm_reset(bn_lm_run *run);

// Read one token and put the probabilities of the next one in prob[ V ]
void bn_lm_feed(bn_lm_run *run, const real *p, int token, real *prob);

// Return the gates from the last bn_lm_feed
const real *bn_lm_gates(const bn_lm_run *run);

// Return the numbers read by the matrix of the scores after the last bn_lm_feed
const real *bn_lm_read(const bn_lm_run *run);

// Draw a token from prob^( 1 / temperature )
int bn_lm_sample(const real *prob, int V, double temperature, bn_rng *rng);

// Read the prompt and write the most probable tokens until the end of the line
char *bn_lm_reply(const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                  const char *prompt, long promptSize, int most, long *size);

typedef int (*bn_lm_piece)(void *cargo, const char *text, long size);

// Write as bn_lm_reply and call piece after every token
char *bn_lm_reply_pieces(const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                         const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo, long *size);

typedef struct bn_lm_small bn_lm_small;

// Write as bn_lm_reply_pieces with a model kept packed
char *bn_lm_small_reply_pieces(bn_lm_small *s, real *prob, const bn_tok *tok, const char *prompt, long promptSize,
                               int most, bn_lm_piece piece, void *cargo, long *size);

typedef struct bn_lm_cache bn_lm_cache;

// Create a cache of size places
bn_lm_cache *bn_lm_cache_new(const bn_lm *lm, int size, double theta, double lambda);

// Empty a cache
void bn_lm_cache_clear(bn_lm_cache *cache);

// Release a cache
void bn_lm_cache_free(bn_lm_cache *cache);

// Write as bn_lm_reply_pieces with a cache
char *bn_lm_reply_cache(const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                        const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo,
                        bn_lm_cache *cache, long *size);

// Write as bn_lm_reply_cache with a model kept packed
char *bn_lm_small_reply_cache(bn_lm_small *s, real *prob, const bn_tok *tok, const char *prompt, long promptSize,
                              int most, bn_lm_piece piece, void *cargo, bn_lm_cache *cache, long *size);

#define BN_REPEAT_FADE 0.9
typedef struct
{
   double temperature;
   double repeat;
   bn_rng rng;
   int    token;
   int    carry;
   int    least;
} bn_lm_style;

// Write as bn_lm_reply_cache with a style
char *bn_lm_reply_style(const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                        const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo,
                        bn_lm_cache *cache, bn_lm_style *style, long *size);

// Write as bn_lm_reply_style with a model kept packed
char *bn_lm_small_reply_style(bn_lm_small *s, real *prob, const bn_tok *tok, const char *prompt, long promptSize,
                              int most, bn_lm_piece piece, void *cargo, bn_lm_cache *cache, bn_lm_style *style,
                              long *size);

// Return the sum of -log2 P of all tokens but the first, in windows of L predictions
double bn_lm_bits(const bn_lm *lm, const real *p, const bn_token *ids, long count, int L);

// Return the same sum with a warm-up before every window
double bn_lm_bits_warm(const bn_lm *lm, const real *p, const bn_token *ids, long count, int L, int warm);

// Return the same sum when the state is never set to zero
double bn_lm_bits_carried(const bn_lm *lm, const real *p, const bn_token *ids, long count);

// Compute the same sums with a cache for every theta and lambda given
int bn_lm_bits_cache(const bn_lm *lm, const real *p, const bn_token *ids, long count, int L, int warm, int size,
                     const double *theta, int thetas, const double *lambda, int lambdas, double *bits);

// Return the same sum for a model that knows only how often the tokens occur
double bn_lm_bits_frequency(const bn_token *ids, long count);

typedef struct
{
   int L;
   int batch;
   long steps;
   double lr;
   double clip;
   double drop;
   double decay;
   int matrices;
   int warm;
   long rise;
} bn_lm_setup;

typedef struct bn_lm_trainer bn_lm_trainer;

// Create a trainer with the given setup
bn_lm_trainer *bn_lm_trainer_new(const bn_lm *lm, const bn_lm_setup *setup);

// Release a trainer
void bn_lm_trainer_free(bn_lm_trainer *trainer);

// Do one step of training and return its loss in bits per token
double bn_lm_trainer_step(bn_lm_trainer *trainer, real *p, const bn_token *ids, long count,
                          bn_rng *rng);

typedef double (*bn_lm_batch_fn)(void *cargo, const real *p, const bn_token *ids, const long *at, int batch,
                                 int L, real *grad);

// Set a function that computes the windows of a step somewhere else
void bn_lm_trainer_batch(bn_lm_trainer *trainer, bn_lm_batch_fn fn, void *cargo);

// Return the dropout seed of window i of a step
uint64_t bn_lm_drop_seed(long step, long at, int i);

typedef void (*bn_lm_update_fn)(void *cargo, real *p, bn_adam *adam, double rate, int last);

// Set a function that does the rest of a step in place of the library
void bn_lm_trainer_update(bn_lm_trainer *trainer, bn_lm_update_fn fn, void *cargo);

// Return the number of steps done so far
long bn_lm_trainer_done(const bn_lm_trainer *trainer);

// Save the training state to a file
int bn_lm_trainer_save(const bn_lm_trainer *trainer, const real *p, const bn_rng *rng, long id,
                       long count, const char *file);

// Load the training state from a file, return 1 when it was loaded
int bn_lm_trainer_load(bn_lm_trainer *trainer, real *p, bn_rng *rng, long id, long count,
                       const char *file);

// Save the model to a file
int bn_lm_save(const bn_lm *lm, const real *p, const char *file);

// Save the model packed, with 8 or 16 bits for a weight
int64_t bn_lm_save_packed(const bn_lm *lm, const real *p, int bits, const char *file, int *shrunk);

// Load a packed model that stays packed in memory
bn_lm_small *bn_lm_small_load(const char *file, bn_lm *lm);

// Release a packed model
void bn_lm_small_free(bn_lm_small *s);

// Start a new text of a packed model
void bn_lm_small_reset(bn_lm_small *s);

// Read one token with a packed model and put the probabilities of the next one in prob
void bn_lm_small_feed(bn_lm_small *s, int token, real *prob);

// Return the sum of bn_lm_bits_carried for a packed model
double bn_lm_small_bits(bn_lm_small *s, const bn_token *ids, long count);

// Return the memory that a packed model takes
int64_t bn_lm_small_bytes(const bn_lm_small *s);

// Put the sizes of a packed model in lm
void bn_lm_small_model(const bn_lm_small *s, bn_lm *lm);

// Load a model: fill lm and return the parameters
real *bn_lm_load(bn_lm *lm, const char *file);

#endif
