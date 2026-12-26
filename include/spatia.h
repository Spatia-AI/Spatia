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

#define IIF( condition, trueValue, falseValue ) ( ( condition ) ? ( trueValue ) : ( falseValue ) )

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
void *bn_alloc( size_t count, size_t size );

/* Files are saved through a temporary file, so the previous file is not
 * destroyed when the saving is interrupted. In bn_temp_open the file file.tmp
 * is opened for writing and its name goes to *temp. NULL is returned when it
 * cannot be opened.
 *
 * In bn_temp_close the file is closed and temp is released. Here ok tells
 * whether the writing has succeeded. A good temporary file replaces file in one
 * step and a bad one is removed. The result is 1 when file was replaced. When
 * only the replacing fails, both files are left.
 */
FILE *bn_temp_open( const char *file, char **temp );
int   bn_temp_close( FILE *out, const char *file, char *temp, int ok );

/* The code the library was built from. It is a short SHA-256 sum of the code
 * files, made by the Makefile, so it is different after every change.
 */
const char *bn_code( void );
/* The date and the time when the library was built, for example
 * 2026-12-26 20:14. The file with it is compiled again after every change of
 * the code, as in xDev.
 */
const char *bn_built( void );
/* Prints one line with SPATIA_VERSION, bn_code, bn_built, the size of real, the
 * date and the time. It is the first line of every printout with results.
 */
void        bn_print_run( void );

/* ---------------------------------------------------------------------------------------------
   The foundation
   --------------------------------------------------------------------------------------------- */

/* The matrices are stored row by row. */

/* The size of real the library was built with. */
int  bn_real_size( void );

real bn_norm( const real *x, int n, int nt );
void bn_matvec( const real *A, const real *x, real *y, int m, int n );    /* y = A x */
void bn_matvecT( const real *A, const real *x, real *y, int m, int n );   /* y = A^T x */

/* The operator norm of the m x n matrix A for the vector norm nt. For L1 it is
 * the largest column sum and for L-infinity the largest row sum, and both are
 * exact. For L2 the power method is used with iters steps, which gives an
 * estimate from below. The buffers are v[ n ], u[ m ] and w[ n ].
 */
real bn_opnorm( const real *A, int m, int n, int nt, int iters, real *v, real *u, real *w );

/* The exact operator norm of the m x n matrix A in L2, which is its largest
 * singular value. It is found with the Jacobi method on a copy of A in double.
 * The result can be too large by a fraction of about 1e-10, but it is never too
 * small by more than rounding, so a guarantee can be checked with it. The cost
 * grows like m * m * n, so it is meant for checks and not for every step.
 */
double bn_opnorm_l2( const real *A, int m, int n );

/* Scales A so that its norm drops from current to target. Nothing is done when
 * the norm is already smaller.
 */
void bn_clamp_norm( real *A, int count, real current, real target );


/* ---------------------------------------------------------------------------------------------
   Training
   --------------------------------------------------------------------------------------------- */

/* Random numbers. The same seed always gives the same sequence. */

typedef struct
{
   uint64_t state;
} bn_rng;

void   bn_rng_seed( bn_rng *rng, uint64_t seed );
double bn_rng_uniform( bn_rng *rng );   /* uniform in [ -1, 1 ) */
double bn_rng_normal( bn_rng *rng );    /* normal with mean 0 and standard deviation 1 */

/* The Adam optimizer with decoupled weight decay (AdamW, Loshchilov and Hutter,
 * arXiv:1711.05101): before the Adam step every parameter is multiplied by
 * 1 - lr decay. With decay 0 it is plain Adam.
 */

typedef struct
{
   int   n;
   long  t;
   real *m;
   real *v;
} bn_adam;

bn_adam *bn_adam_new( int n );
void     bn_adam_free( bn_adam *adam );
void     bn_adam_step( bn_adam *adam, real *p, const real *grad, double lr, double decay );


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
   int    H;       /* neurons of the state */
   int    X;       /* numbers in the input of one step */
   int    groups;  /* number of groups, has to divide H */
   double limit;   /* limit of the L2 norm of every W_j, 0 means no limit */
   int    reach;   /* number of earlier groups read by a group, 0 means all */
} bn_rnn;

int    bn_rnn_size( const bn_rnn *net );
/* The same number in int64_t, for sizes that may not fit in int. */
int64_t bn_rnn_count( const bn_rnn *net );
/* A gate starts from g = 1 - 1/L, which helps the memory to reach the length L.
 * The limit is applied at the end.
 */
void   bn_rnn_init( const bn_rnn *net, bn_rng *rng, int L, real *p );
/* Applies the limit. Every W_j is scaled on its own by its norm from the power
 * method. This is an estimate from below, so the real norm can stay a little
 * above the limit.
 */
void   bn_rnn_clamp( const bn_rnn *net, real *p );
/* The same, but the norm is exact and comes from bn_opnorm_l2. It costs more,
 * but afterwards the norm is certainly not above the limit.
 */
void   bn_rnn_clamp_exact( const bn_rnn *net, real *p );
/* The exact L2 norm of W, which is the largest of the norms of W_j. */
double bn_rnn_norm( const bn_rnn *net, const real *p );
/* The exact norm of W in the norm nt, which is 0, 1 or 2. It is the largest of
 * the norms of W_j, which is the norm of the whole matrix made of the blocks.
 */
double bn_rnn_norm_of( const bn_rnn *net, const real *p, int nt );
/* The norm of W_j of one group, counted from 0. */
double bn_rnn_norm_group( const bn_rnn *net, const real *p, int group, int nt );
/* The place and the number of the weights between the groups in the buffer of
 * the parameters.
 */
int    bn_rnn_cross_at( const bn_rnn *net );
int    bn_rnn_cross_size( const bn_rnn *net );
/* Tells in which norms the step is a contraction of the state with these
 * weights. It is computed from W and not from the settings.
 *
 * The result is a sum. 1 is added when the norm of every W_j in L-infinity is
 * below 1, and 2 when it is below 1 in L2. The contraction is then in the norm
 * weighted over the groups, and the weights between the groups do not enter
 * the norm of W. When the result is 0, there is no guarantee.
 */
int    bn_rnn_contracts( const bn_rnn *net, const real *p );
/* One step. The new state goes to out[ H ], which is a different buffer than h,
 * and the gates go to gate[ H ], the same number for all neurons of a group.
 */
void   bn_rnn_step( const bn_rnn *net, const real *p, const real *x, const real *h, real *out, real *gate );

/* Buffers for one sequence, with the states needed later by bn_rnn_backward. */
typedef struct
{
   const bn_rnn *net;
   int           L;      /* length of the last sequence */
   real         *h;      /* states h_0 .. h_L */
   real         *cand;   /* tanh( ... ) in every step */
   real         *gate;   /* g in every step */
   real         *tmp;
} bn_rnn_run;

bn_rnn_run *bn_rnn_run_new( const bn_rnn *net, int maxL );
void        bn_rnn_run_free( bn_rnn_run *run );
/* Reads x[ L x X ] and leaves the states in run->h. */
void        bn_rnn_forward( bn_rnn_run *run, const real *p, const real *x, int L );
/* Called after bn_rnn_forward. In gh[ L x H ] the row gh[ t ] is dL/dh_{t+1}
 * computed directly, without the part that goes through the later steps. The
 * gradient is added to grad. In gx[ L x X ] the value of dL/dx is set, and gx
 * can be NULL.
 */
void        bn_rnn_backward( bn_rnn_run *run, const real *p, const real *x, const real *gh, real *grad, real *gx );


/* ---------------------------------------------------------------------------------------------
   Buffers for xDev
   --------------------------------------------------------------------------------------------- */

/* A buffer of numbers in the memory of the library, made for xDev programs. */

real *bn_buffer_new( int n );   /* n zeros, or NULL when there is not enough memory */
void  bn_buffer_free( real *buffer );
real  bn_buffer_get( const real *buffer, int i );
void  bn_buffer_set( real *buffer, int i, real value );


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
unsigned char *bn_text_load( const char *file, long *count );

/* Gives a copy in UTF-8 of the argument of the program with the number index.
 * The copy is released with free, and argc and argv come from main. On Windows
 * the Polish letters in argv are in the code page of the system, so the text is
 * taken from the command line. NULL is returned when there is no such argument
 * or not enough memory.
 */
char          *bn_text_argument( int argc, char **argv, int index );

/* On Windows the output of the console is switched to UTF-8, so that Polish
 * letters are shown right, and the earlier setting is restored when the program
 * ends. The input stays as it was, so Polish letters typed in the console do
 * not come in UTF-8. On other systems and without a console nothing is done.
 */
void           bn_text_console( void );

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

#define BN_TOK_BYTES       256      /* number of tokens in a dictionary without rules */
#define BN_TOK_MAX_VOCAB   65536    /* a token fits in 2 bytes */
#define BN_TOK_MAX_CHUNK   64       /* the longest chunk in bytes */

typedef struct bn_tok bn_tok;

bn_tok *bn_tok_new( void );                /* a dictionary of bytes only, or NULL when there is not enough memory */
void    bn_tok_free( bn_tok *tok );
void    bn_tok_reset( bn_tok *tok );       /* removes all rules */

int     bn_tok_vocab( const bn_tok *tok ); /* number of tokens, which is 256 + the number of rules */
int     bn_tok_rules( const bn_tok *tok );

/* Puts rule number i, counted from 0, in *a and *b. When there is no such rule,
 * 0 is returned.
 */
int     bn_tok_rule( const bn_tok *tok, int i, int *a, int *b );

/* Adds a rule and returns the number of the new token. When a or b is not a
 * token of the dictionary, the pair already has a rule, the dictionary is full
 * or there is not enough memory, -1 is returned.
 */
int     bn_tok_add_rule( bn_tok *tok, int a, int b );

/* The length of the chunk that starts at text[ pos ]. A chunk is a run of bytes
 * of one class, which can have one space before it, and it has at most 64
 * bytes. The classes are letters, digits, spaces and the rest. In the text Ala
 * ma 12 the chunks are Ala, and then ma and 12 with the space before them.
 *
 * Bytes from 128 up are treated as letters, so words are not cut at Polish
 * letters. The same goes for Polish quotation marks, the dash and the ellipsis,
 * so the word Lalka in quotation marks is one chunk.
 */
size_t  bn_tok_chunk( const void *text, size_t pos, size_t size );

/* Learns the rules from scratch, until the dictionary has vocab tokens or no
 * pair occurs twice. When two pairs are equally frequent, the one with the
 * smaller key a * 65536 + b wins, so the result can always be repeated. The
 * number of rules is returned, or -1 when there is not enough memory.
 */
int     bn_tok_train( bn_tok *tok, const void *text, size_t size, int vocab );

/* Turns text into tokens and puts their number in *count. The rules are used in
 * the order in which they were made, so the oldest one that fits always comes
 * first. NULL is returned when there is not enough memory.
 */
int    *bn_tok_encode( const bn_tok *tok, const void *text, size_t size, size_t *count );

/* Turns tokens back into the bytes of the text and puts their number in *size.
 * One more zero stands after the last byte. NULL is returned when a token is
 * not in the dictionary or there is not enough memory.
 */
void   *bn_tok_decode( const bn_tok *tok, const int *ids, size_t count, size_t *size );

/* Writes a text file. The first line is SPATIA-BPE 1, the second has the number
 * of rules, and then every rule a b has its own line. The result is 1 when the
 * file was saved and 0 when it was not. The file is written as in bn_temp_open.
 */
int     bn_tok_save( const bn_tok *tok, const char *file );

/* The result is 1 when the file was loaded. It is 0 when the file is missing,
 * empty or damaged, and the dictionary is then left unchanged. The lines can
 * end with LF or CRLF.
 */
int     bn_tok_load( bn_tok *tok, const char *file );

/* The FNV-1a checksum of the rules. Different dictionaries have different sums,
 * except in extremely rare cases.
 */
uint64_t bn_tok_checksum( const bn_tok *tok );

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
bn_token *bn_text_tokens( const char *file, const char *dictionary, long *count, long *predicted, int *vocab );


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
 * The middle layer and the norm work outside the loop of the state, so the
 * contraction is not changed by them.
 */

typedef struct
{
   int    V;       /* number of tokens, at most BN_TOK_MAX_VOCAB */
   int    D;       /* numbers for a token */
   int    H;       /* neurons of the state */
   double limit;   /* limit of the L2 norm of every W_j, 0 means no limit */
   int    memory;  /* a gate starts from g = 1 - 1/memory */
   int    groups;  /* number of groups of neurons, has to divide H */
   int    head;    /* number of tanh neurons in the middle layer of the readout, 0 means none */
   int    lnorm;   /* with head above 0, 1 for LayerNorm before O */
   int    reach;   /* number of earlier groups read by a group, 0 means all */
} bn_lm;


typedef struct bn_lm_run bn_lm_run;

int        bn_lm_size( const bn_lm *lm );
/* Multiplies the scores of the next token by factor: O and o are multiplied, so
 * a factor below 1 makes the probabilities flatter. The state, the norms of W_j
 * and the contraction are not changed.
 */
void       bn_lm_scale_scores( const bn_lm *lm, real *p, double factor );
/* The sum of |weights| in every row and column of every W_j is at most 0.5 at
 * the start, whatever H and the limit are. The norm of W_j is then at most 0.5
 * in L-infinity and in L2, so with a limit of at least 0.5 a model starts from
 * the same weights as without a limit.
 */
void       bn_lm_init( const bn_lm *lm, bn_rng *rng, real *p );
/* Applies the limit of the norm of every W_j with bn_rnn_clamp, which uses an
 * estimate from below.
 */
void       bn_lm_clamp( const bn_lm *lm, real *p );
/* The same with the exact norm from bn_rnn_clamp_exact. */
void       bn_lm_clamp_exact( const bn_lm *lm, real *p );
/* The exact L2 norm of W. */
double     bn_lm_norm( const bn_lm *lm, const real *p );
/* The exact norm of W in the norm nt, which is 0, 1 or 2. */
double     bn_lm_norm_of( const bn_lm *lm, const real *p, int nt );
/* The norm of W_j of one group from bn_rnn_norm_group. */
double     bn_lm_norm_group( const bn_lm *lm, const real *p, int group, int nt );
/* Tells in which norms the step is a contraction of the state, as in
 * bn_rnn_contracts. The result is 0, 1, 2 or 3.
 */
int        bn_lm_contracts( const bn_lm *lm, const real *p );

/* Buffers for windows of up to maxL tokens. NULL is returned when maxL is below
 * 1 or when lnorm is used without a middle layer in the readout.
 */
bn_lm_run *bn_lm_run_new( const bn_lm *lm, int maxL );
void       bn_lm_run_free( bn_lm_run *run );
/* After ids[ 0..t ] the model predicts ids[ t + 1 ], so ids has L + 1 tokens.
 * The mean of -ln P over the L places is returned. The gradient of this mean is
 * added to grad, which can be NULL.
 */
double     bn_lm_loss( bn_lm_run *run, const real *p, const bn_token *ids, int L, real *grad );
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
void       bn_lm_run_drop( bn_lm_run *run, double rate, uint64_t seed );
/* Puts in prob[ V ] the probabilities of the token after ids[ 0..L-1 ], where L
 * is at least 1.
 */
void       bn_lm_next( bn_lm_run *run, const real *p, const bn_token *ids, int L, real *prob );
/* Here the text is read one token at a time. In bn_lm_feed a token smaller than
 * V is added and prob[ V ] of the next one is given. A new text is started with
 * bn_lm_reset, and a new run is already cleared.
 *
 * The state is kept between the calls, so the whole text is remembered and a
 * token is one step of the network. As long as the text fits in the window used
 * in training, the result is the same as from bn_lm_next. After that the model
 * works on a sequence longer than in training.
 */
void       bn_lm_reset( bn_lm_run *run );
void       bn_lm_feed( bn_lm_run *run, const real *p, int token, real *prob );
/* The gates g[ H ] from the last bn_lm_feed, the same number for all neurons of
 * a group. They can only be read.
 */
const real *bn_lm_gates( const bn_lm_run *run );
/* Draws a token from prob^( 1 / temperature ). When temperature is 0 or below,
 * the most probable token is taken.
 */
int        bn_lm_sample( const real *prob, int V, double temperature, bn_rng *rng );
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
char      *bn_lm_reply( const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                        const char *prompt, long promptSize, int most, long *size );
/* The same, but the text also comes piece by piece. After every token piece is
 * called with the new bytes, which can end in the middle of a UTF-8 character.
 * When there are no new bytes, for example after every token of the prompt, it
 * is called with size 0. When piece returns 0, the model stops and the text
 * written so far is the result. It works in the thread in which the function
 * was called.
 */
typedef int ( *bn_lm_piece )( void *cargo, const char *text, long size );
char      *bn_lm_reply_pieces( const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                               const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo, long *size );
/* The sum of -log2 P of all tokens but the first, in windows of L predictions
 * one after another. Every window starts from a zero state. Divided by
 * count - 1 it gives the bits per token. When there is an error, the result is
 * -1.
 */
double     bn_lm_bits( const bn_lm *lm, const real *p, const bn_token *ids, long count, int L );
/* A check for bn_lm_bits. It is the same sum for a model that knows only how
 * often the tokens occur and does not look at the earlier ones. The frequencies
 * are computed from the same tokens of this text, all but the first, so no such
 * model can get a smaller sum. A language model that does not get less has
 * learned nothing more than the frequencies. When count is below 2, the result
 * is -1.
 */
double     bn_lm_bits_frequency( const bn_token *ids, long count );

/* In every step of training a batch of random windows is taken, then Adam is
 * used and then the limit is applied with bn_lm_clamp. After the last of
 * setup.steps steps and after every later one the limit is applied exactly with
 * bn_lm_clamp_exact, so in a finished model the norm of every W_j is certainly
 * not above the limit.
 *
 * With dropout every window draws its own numbers to switch off. The file with
 * the training state is not changed by drop or decay, so the same values have
 * to be given again when training is resumed.
 */
typedef struct
{
   int    L;       /* predictions in a window */
   int    batch;
   long   steps;   /* the learning rate falls linearly from lr to 0.1 lr in this many steps */
   double lr;
   double clip;    /* largest norm of the gradient, 0 means no clipping */
   double drop;    /* dropout as in bn_lm_run_drop, 0 means none */
   double decay;   /* weight decay as in bn_adam_step, 0 means none */
} bn_lm_setup;

typedef struct bn_lm_trainer bn_lm_trainer;

bn_lm_trainer *bn_lm_trainer_new( const bn_lm *lm, const bn_lm_setup *setup );
void           bn_lm_trainer_free( bn_lm_trainer *trainer );
/* Does one step. The loss of these windows from before the step is returned in
 * bits per token, or -1 when count is not above L.
 */
double         bn_lm_trainer_step( bn_lm_trainer *trainer, real *p, const bn_token *ids, long count,
                                   bn_rng *rng );
/* A function that computes the windows of one step somewhere else, for example
 * on a graphics card. The windows start at at[ 0..batch-1 ] in ids. The sum of
 * the gradients of the windows is put in grad, which has bn_lm_size numbers,
 * and the sum of their losses in nats per token is returned. It is the same
 * that bn_lm_loss gives for every window. After bn_lm_trainer_batch the
 * trainer draws the windows as before and the rest of the step, which is the
 * clipping, Adam, the decay and the limit, does not change.
 */
typedef double ( *bn_lm_batch_fn )( void *cargo, const real *p, const bn_token *ids, const long *at, int batch,
                                    int L, real *grad );
void           bn_lm_trainer_batch( bn_lm_trainer *trainer, bn_lm_batch_fn fn, void *cargo );
/* The number of steps done so far. */
long           bn_lm_trainer_done( const bn_lm_trainer *trainer );

/* Saves the training state, which is the weights, Adam, the number of steps and
 * the rng from which the windows are drawn. Training loaded from such a file
 * goes on as if it had never been stopped. A number chosen by the program, for
 * example the seed, is given in id, and the length of the text in count. Both
 * are checked when the file is loaded. The result is 1 when the file was saved.
 */
int            bn_lm_trainer_save( const bn_lm_trainer *trainer, const real *p, const bn_rng *rng, long id,
                                   long count, const char *file );
/* The result is 1 when the file was loaded and p and rng were replaced. It is 0
 * when there is no file. It is -1 when the file is damaged or comes from other
 * training, with a different model, settings of the trainer, id, count or type
 * real. With 0 and -1 nothing is changed.
 */
int            bn_lm_trainer_load( bn_lm_trainer *trainer, real *p, bn_rng *rng, long id, long count,
                                   const char *file );

/* Saves the model with a header, its sizes and the parameters. The result is 1
 * when the file was saved. Here and in bn_lm_trainer_save a temporary file .tmp
 * is written first, so the previous file is not destroyed when the saving is
 * interrupted.
 */
int   bn_lm_save( const bn_lm *lm, const real *p, const char *file );
/* Fills lm and returns the parameters, which are released with free. NULL is
 * returned when the file is wrong or has another type real, and lm is then left
 * unchanged.
 */
real *bn_lm_load( bn_lm *lm, const char *file );


/* ---------------------------------------------------------------------------------------------
   The assistant
   --------------------------------------------------------------------------------------------- */

/* Finds fragments of the text that fit a question, without any training. The
 * text is in UTF-8, lines end with LF and paragraphs are separated by an empty
 * line. A fragment is made of whole neighbouring paragraphs of one chapter,
 * together at least 600 bytes. Only the single fragment of a chapter can be
 * shorter. The heading of a chapter is a paragraph of one line, like IV. Tytul.
 *
 * Words are compared without regard to case and to Polish endings, so
 * Wokulskiego is the same as Wokulski. This is done with a list of rules and
 * not with a dictionary, so some forms are missed, like poszedl and poszla, and
 * sometimes different words are joined, like Starski and Starska. A fragment is
 * scored with BM25, where k1 = 1.2 and b = 0.75.
 */

typedef struct bn_search bn_search;

typedef struct
{
   const char *word;        /* the word, as a place in the question */
   int         length;      /* in bytes */
   int         skipped;     /* 1 for a function word like gdzie or jest, or a repeated one, which is ignored */
   long        fragments;   /* how many fragments have it in any form */
} bn_term;

typedef struct
{
   int    text;             /* number of the text in the order of bn_search_add, from 0 */
   long   start;            /* first byte of the fragment in this text */
   long   length;
   long   line;             /* number of the first line, from 1 */
   long   chapter;          /* first byte of the heading of the chapter */
   long   chapterLength;    /* 0 for a fragment before the first chapter */
   int    words;            /* how many different words of the question are in the fragment */
   double score;
} bn_quote;

bn_search *bn_search_new( void );
void       bn_search_free( bn_search *search );
/* Divides the text into fragments. The text is not copied, so it has to exist
 * as long as search.
 */
void       bn_search_add( bn_search *search, const unsigned char *text, long count );
long       bn_search_count( const bn_search *search );
/* The words of the question go to terms[ maxTerms ], also the skipped ones, and
 * their number goes to *termCount. Words above maxTerms are lost. The best
 * fragments go to quotes[ maxQuotes ] with the best one first. The number of
 * fragments in quotes is returned.
 */
int        bn_search_find( const bn_search *search, const char *question, bn_term *terms, int maxTerms,
                           int *termCount, bn_quote *quotes, int maxQuotes );
/* Finds the sentence of the fragment quote that fits the question best. It is
 * the quote given by the assistant as the answer. The words in
 * terms[ termCount ] come from bn_search_find for the same question. The weight
 * of a sentence is the sum of the weights of the different words of the
 * question found in it, and a rarer word weighs more, as in BM25.
 *
 * A sentence ends with a full stop, an exclamation mark, a question mark or an
 * ellipsis before a space or the end of a line, or with an empty line. It does
 * not end after a single letter, as in J. Mincel.
 *
 * The weight of the best sentence is returned, and 0 means that no sentence has
 * a word of the question. The place of the sentence in the text of the fragment
 * goes to *start and *length, without spaces and line ends at its edges. When
 * two sentences weigh the same, the earlier one wins.
 */
double     bn_search_sentence( const bn_search *search, const char *question, const bn_term *terms, int termCount,
                               const bn_quote *quote, long *start, long *length );

/* The answer of the assistant is a quote from the texts or a refusal. It is
 * used by the window of desktop/spatia.
 *
 * The content words are the words of the question without function words and
 * repetitions. The answer is refused when nothing was found, when at least
 * BN_REFUSE_UNKNOWN content words are not in any text, or when the part of them
 * found in the first fragment is below BN_REFUSE_COVER.
 *
 * The quote is the best sentence from the first BN_CITE_FROM fragments, found
 * with bn_search_sentence. When two sentences weigh the same, the earlier
 * fragment wins. The text of the refusal is BN_REFUSAL.
 */
#define BN_REFUSE_UNKNOWN 1
#define BN_REFUSE_COVER   0.55
#define BN_CITE_FROM      1      /* number of first fragments from which the quote is taken */
#define BN_ANSWER_QUOTES  3
#define BN_ANSWER_TERMS   64
#define BN_REFUSAL        "W tek\xC5\x9B" "cie tego nie znajduj\xC4\x99."   /* W tekście tego nie znajduję. */

typedef enum
{
   BN_ANSWER_QUOTE = 0,
   BN_ANSWER_NOTHING,       /* a refusal, nothing was found or the question has no content words */
   BN_ANSWER_UNKNOWN,       /* a refusal, there are words that are not in the texts */
   BN_ANSWER_COVER          /* a refusal, the first fragment has too few words of the question */
} bn_answer_kind;

typedef struct
{
   bn_answer_kind kind;
   bn_term        terms[ BN_ANSWER_TERMS ];   /* words of the question, word points into the question */
   int            termCount;
   bn_quote       quotes[ BN_ANSWER_QUOTES ]; /* the best fragments, the best one first */
   int            got;                        /* number of fragments in quotes */
   int            content;                    /* number of content words */
   int            unknown;                    /* how many of them are not in the texts */
   double         cover;                      /* part of the content words in the first fragment */
   int            pick;                       /* the quote is from the fragment quotes[ pick ] */
   long           start;                      /* first byte of the quote in the text quotes[ pick ].text */
   long           length;                     /* length of the quote in bytes */
   long           line;                       /* line of the quote, from 1 */
} bn_answer;

/* Answers a question. The question has to exist as long as answer, because
 * terms[].word points into it.
 */
void       bn_assist( const bn_search *search, const char *question, bn_answer *answer );
/* Makes the text given to the model when it writes under an answer. It is the
 * first fragment, an empty line, the question after a dash, an empty line and a
 * dash, which is how a conversation looks in the novel. When nothing was found,
 * the fragment is left out. The text is returned with a zero at the end and is
 * released with free, and its number of bytes goes to *size.
 */
char      *bn_assist_prompt( const bn_search *search, const bn_answer *answer, const char *question, long *size );

#endif
