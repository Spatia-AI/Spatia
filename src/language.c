/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: language.c
 *
 */

/* In every place of a window of tokens the model gives the scores of the next
 * token, which come from the state of the gated network with a limit on the
 * norm of W. Here the model is trained, measured in bits, used to write text
 * token by token, and saved to files.
 */
#include "spatia.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* A file with the number 2 keeps the number of parameters in int32 and a file
 * with the number 3 in int64. The 3 is written only for a model whose number
 * does not fit in int32, so the files of smaller models are the same as before.
 * Both heads of a kind have the same length. The numbers 4 and 5 are the same
 * two for a packed file, see bn_lm_save_packed.
 */
#define FILE_HEAD    "SPATIA-MODEL 2\n"
#define FILE_WIDE    "SPATIA-MODEL 3\n"
#define PACK_HEAD    "SPATIA-MODEL 4\n"
#define PACK_WIDE    "SPATIA-MODEL 5\n"
#define STATE_HEAD   "SPATIA-TRAINING 2\n"
#define STATE_WIDE   "SPATIA-TRAINING 3\n"
#define HEAD_COUNT   10    /* numbers int32 in the description of a model */
#define STATE_WHOLE  5
#define MAX_SIDE     ( 1 << 20 )   /* the largest D, H, head and reach accepted from a file */
#define MAX_LAYERS   64    /* the largest number of layers accepted from a file */
#define SEVERAL      32768  /* in the eighth number of a file: more layers than one */
#define REMOVED      81666  /* in the eighth number of a file: 2, 256 to 8192 and 65536, of removed options */
#define NORM_EPS     1e-5   /* added to the variance in the norm before the output table */
#define START_ROW    0.5   /* the largest sum of |weights| in a row and in a column of W at the start */
#define CACHE_PART   4096  /* places of the text whose cache is computed at once in bn_lm_bits_cache */

struct bn_lm_run
{
   const bn_lm   *lm;
   int            maxL;
   bn_rnn         net;
   bn_rnn_run    *state;
   real          *x;           /* inputs of the network, maxL x D */
   real          *gx;
   real          *gh;          /* maxL x H */
   real          *logits;      /* maxL x V */
   real          *gl;          /* dL/dscores, maxL x V */
   real          *z;           /* with head above 0, outputs of the middle layer of the readout, maxL x head */
   real          *gz;          /* head */
   real          *now;         /* the state after the last token in bn_lm_feed, layers x H */
   real          *next;        /* layers x H */
   real          *gate;        /* layers x H */
   /* The layers above the first, used when the model has more than one. */
   int            layers;
   bn_rnn         upper;       /* the network of a layer above the first, which reads H numbers */
   bn_rnn_run   **above;       /* the runs of these layers, layers - 1 */
   /* The sums of the layers and the norms between them, used with more than one layer. */
   real          *sum;         /* the sum of the states of the layers 0 .. k, layers x ( maxL + 1 ) x H */
   real          *fed;         /* the input of a layer above the first after its norm, ( layers - 1 ) x maxL x H */
   real          *fedMean;     /* the mean before this norm, ( layers - 1 ) x maxL */
   real          *fedRstd;     /* 1 / deviation, ( layers - 1 ) x maxL */
   real          *gsum;        /* dL/d of the sum of the layers 0 .. k, from the last k down, maxL x H */
   real          *gfed;        /* dL/d of the input of one layer, maxL x H */
   real          *sumNow;      /* the sum of the layers of run->now, read by the readout in bn_lm_feed, H */
   real          *fedNow;      /* the input of one layer in one step, H */
   /* Dropout works only at the input of the network and at the middle layer of
    * the readout, which lie outside the loop of the state.
    */
   double         drop;        /* part of the numbers to switch off, 0 means no dropout */
   uint64_t       dropSeed;
   int            dropping;    /* 1 only inside bn_lm_loss when drop > 0 */
   real          *keepX;       /* maxL x D, every number is 0 or 1 / ( 1 - drop ) */
   real          *keepZ;       /* maxL x head */
   real          *zd;          /* outputs of the middle layer after dropout in one place of the window, head */
   /* The norm before the output table, used when lnorm = 1. */
   real          *u;           /* outputs of the norm, read by the matrix O, maxL x head */
   real          *uMean;       /* mean of the vector before the norm, maxL */
   real          *uRstd;       /* 1 / deviation, maxL */
   real          *gu;          /* dL/du, head */
};

struct bn_lm_trainer
{
   const bn_lm *lm;
   bn_lm_setup  setup;
   bn_lm_run   *run;
   bn_adam     *adam;
   real        *grad;
   int64_t      np;
   long         step;
   /* With make THREADS=1 every window has its own buffer for the gradient. The
    * buffers are always added in the same order, so the result does not depend
    * on the number of threads. Without OpenMP these fields are empty.
    */
   int          threads;
   bn_lm_run  **runs;       /* one run for every thread, runs[ 0 ] is run */
   real        *grads;      /* batch x np */
   long        *at;         /* starts of the windows of the step, batch */
   double      *losses;     /* losses of the windows of the step, batch */
   /* With bn_lm_trainer_batch the windows are computed by batchFn. */
   bn_lm_batch_fn batchFn;
   void          *batchCargo;
   long          *batchAt;  /* starts of the windows for batchFn, batch */
   /* With bn_lm_trainer_update the rest of the step is done by updateFn. */
   bn_lm_update_fn updateFn;
   void           *updateCargo;
};

static bn_rnn stateNet( const bn_lm *lm )
{
   bn_rnn net = { lm->H, lm->D, lm->groups, lm->limit, lm->reach };

   return net;
}

/* The place of the table of tokens. */
static size_t tableAt( const bn_lm *lm )
{
   bn_rnn net = stateNet( lm );

   return ( size_t ) bn_rnn_size( &net );
}

/* With head above 0 the readout is z = tanh( A h + a ) and the scores are
 * O z + o. A[ head x H ] and a[ head ] lie right after the table of tokens, and
 * O has head columns instead of H. With head = 0 the scores are O h + o.
 */
static size_t hiddenAt( const bn_lm *lm )
{
   return tableAt( lm ) + ( size_t ) lm->V * lm->D;
}

/* The number of columns of O, which is the width of the middle layer or of the
 * whole state.
 */
static size_t outWidth( const bn_lm *lm )
{
   return IIF( lm->head > 0, ( size_t ) lm->head, ( size_t ) lm->H );
}

static size_t outAt( const bn_lm *lm )
{
   return hiddenAt( lm ) + IIF( lm->head > 0, ( size_t ) lm->head * lm->H + lm->head, 0 );
}

static size_t biasAt( const bn_lm *lm )
{
   return outAt( lm ) + IIF( lm->tied, 0, ( size_t ) lm->V * outWidth( lm ) );
}

/* The place of the matrix read as O. With tied = 1 it is the table of tokens,
 * which has head = D columns, and O is not kept.
 */
static size_t scoresAt( const bn_lm *lm )
{
   return IIF( lm->tied, tableAt( lm ), outAt( lm ) );
}

/* With a tied table the numbers of a token read by the network are multiplied
 * by sqrt( D ), and otherwise by 1.
 */
static double tokenScale( const bn_lm *lm )
{
   return IIF( lm->tied, sqrt( ( double ) lm->D ), 1 );
}

/* With lnorm = 1, which needs head above 0, the numbers x from the middle layer
 * after dropout are changed into u = w ( x - m ) / s + b, where m and s are
 * their mean and standard deviation, and w[ head ] and b[ head ] are learned. O
 * then reads u instead of x. The norm lies outside the loop of the state, so
 * the contraction is not changed. Its parameters w and b lie at the end, after
 * o.
 *
 * The formula comes from J. Ba, J. Kiros and G. Hinton, Layer Normalization,
 * 2016.
 */
static size_t normAt( const bn_lm *lm )
{
   return biasAt( lm ) + ( size_t ) lm->V;
}

/* A model from before the layers were added holds 0 in layers and has one. */
static int layersOf( const bn_lm *lm )
{
   return IIF( lm->layers > 1, lm->layers, 1 );
}

int bn_lm_layers( const bn_lm *lm )
{
   return layersOf( lm );
}

/* The network of a layer above the first. It reads H numbers, the sum of the
 * new states of the layers below it after a norm, in place of the D numbers of
 * a token.
 */
static bn_rnn upperNet( const bn_lm *lm )
{
   bn_rnn net = { lm->H, lm->H, lm->groups, lm->limit, lm->reach };

   return net;
}

/* The end of the parameters of a model with one layer. */
static size_t firstSize( const bn_lm *lm )
{
   return normAt( lm ) + IIF( lm->lnorm, 2 * ( size_t ) lm->head, 0 );
}

/* The place of the network of layer k, counted from 0, for k above 0. These
 * networks lie at the end, so a model with one layer has the same parameters
 * in the same places as before the layers were added.
 */
static size_t upperAt( const bn_lm *lm, int k )
{
   bn_rnn net = upperNet( lm );

   return firstSize( lm ) + ( size_t )( k - 1 ) * ( size_t ) bn_rnn_size( &net );
}

/* Every layer above the first has a norm before its input. Its w[ H ] and
 * b[ H ] lie at the very end of the parameters, layer after layer. This is the
 * place of the norm of layer k, counted from 0, for k above 0, and with
 * k = layers it is the end of all parameters.
 */
static size_t skipNormAt( const bn_lm *lm, int k )
{
   return upperAt( lm, layersOf( lm ) ) + ( size_t )( k - 1 ) * 2 * ( size_t ) lm->H;
}

/* Sets u = w ( x - m ) / s + b for n numbers and leaves m in mean and 1 / s in
 * rstd.
 */
static void normForward( const real *x, const real *w, const real *b, int n, real *u, real *mean, real *rstd )
{
   double m = 0;
   double v = 0;
   double r;

   for( int i = 0; i < n; ++i )
      m += x[ i ];
   m /= n;
   for( int i = 0; i < n; ++i )
      v += ( x[ i ] - m ) * ( x[ i ] - m );
   v /= n;
   r = 1 / sqrt( v + NORM_EPS );

   for( int i = 0; i < n; ++i )
      u[ i ] = ( real )( ( x[ i ] - m ) * r * w[ i ] + b[ i ] );
   *mean = ( real ) m;
   *rstd = ( real ) r;
}

/* Here du = dL/du. The gradients are added to dw and db, and dx = dL/dx is set.
 * It is computed from this formula, where y = ( x - m ) r and g = w du.
 *
 *    dx = r ( g - mean( g ) - y mean( g y ) )
 */
static void normBackward( const real *x, const real *w, double mean, double rstd, const real *du, int n,
                          real *dw, real *db, real *dx )
{
   double gMean = 0;
   double gyMean = 0;

   for( int i = 0; i < n; ++i )
   {
      double y = ( x[ i ] - mean ) * rstd;
      double g = ( double ) w[ i ] * du[ i ];

      gMean += g;
      gyMean += g * y;
      dw[ i ] += ( real )( y * du[ i ] );
      db[ i ] += du[ i ];
   }
   gMean /= n;
   gyMean /= n;

   for( int i = 0; i < n; ++i )
   {
      double y = ( x[ i ] - mean ) * rstd;

      dx[ i ] = ( real )( rstd * ( ( double ) w[ i ] * du[ i ] - gMean - y * gyMean ) );
   }
}

/* The middle layer of the readout, z = tanh( A h + a ). */
static void hidden( const bn_lm *lm, const real *p, const real *h, real *z )
{
   const real *A = p + hiddenAt( lm );
   const real *a = A + ( size_t ) lm->head * lm->H;

   bn_matvec( A, h, z, lm->head, lm->H );
   for( int i = 0; i < lm->head; ++i )
      z[ i ] = ( real ) tanh( z[ i ] + a[ i ] );
}

int64_t bn_lm_size( const bn_lm *lm )
{
   return ( int64_t ) skipNormAt( lm, layersOf( lm ) );
}

/* O and o lie one after the other, so one loop multiplies both. A tied table
 * is left as it is.
 */
int bn_lm_scale_scores( const bn_lm *lm, real *p, double factor )
{
   size_t end = biasAt( lm ) + ( size_t ) lm->V;

   if( lm->tied )
      return 0;
   for( size_t i = outAt( lm ); i < end; ++i )
      p[ i ] = ( real )( p[ i ] * factor );

   return 1;
}

void bn_lm_init( const bn_lm *lm, bn_rng *rng, real *p )
{
   bn_rnn net = stateNet( lm );
   size_t H = lm->H;
   size_t m = H / ( size_t ) lm->groups;   /* weights in a row of W */
   size_t out = outAt( lm );
   size_t bias = biasAt( lm );
   double byH = 1 / sqrt( ( double ) lm->H );

   /* The start does not depend on the limit. The weights of W from
    * bn_rnn_init go up to 0.1, so in a group of 100 neurons the sum of
    * |weights| in a row would be about 5, and a limit of 0.9 would shrink W
    * already at the start. Here this sum is at most START_ROW, so a limit of
    * at least START_ROW changes nothing at the start and a model without a
    * limit starts from the same weights. A row has m weights, so every group
    * starts like a small model of its own.
    */
   net.limit = 0;
   bn_rnn_init( &net, rng, lm->memory, p );
   for( size_t i = 0; i < H * m; ++i )
      p[ i ] = ( real )( START_ROW / ( double ) m * bn_rng_uniform( rng ) );
   /* The weights between the groups start from zero, so at the start the
    * groups are not connected.
    */
   {
      int64_t at = bn_rnn_cross_at( &net );
      int64_t size = bn_rnn_cross_size( &net );

      for( int64_t i = 0; i < size; ++i )
         p[ at + i ] = 0;
   }

   /* A tied table is also O, so it starts as O does, from weights up to
    * 1 / sqrt( D ). Multiplied by sqrt( D ), the numbers of a token are then in
    * the same range as without the tying.
    */
   for( size_t i = tableAt( lm ); i < hiddenAt( lm ); ++i )
      p[ i ] = ( real )( IIF( lm->tied, 1 / sqrt( ( double ) lm->D ), 1 ) * bn_rng_uniform( rng ) );
   /* The matrix A starts from random weights up to 1 / sqrt( H ) and the
    * biases a start from zero. Without the middle layer this loop is empty.
    */
   for( size_t i = hiddenAt( lm ); i < out; ++i )
      p[ i ] = IIF( i < out - ( size_t ) lm->head, ( real )( byH * bn_rng_uniform( rng ) ), 0 );
   /* The matrix O starts from random weights up to
    * 1 / sqrt( number of its columns ).
    */
   for( size_t i = out; i < bias; ++i )
      p[ i ] = ( real )( IIF( lm->head > 0, 1 / sqrt( ( double ) lm->head ), byH ) * bn_rng_uniform( rng ) );
   for( int j = 0; j < lm->V; ++j )
      p[ bias + j ] = 0;
   /* The weights of the norm start from 1 and its biases from 0, so at the
    * start it only normalises.
    */
   if( lm->lnorm )
   {
      for( int i = 0; i < lm->head; ++i )
      {
         p[ normAt( lm ) + i ] = 1;
         p[ normAt( lm ) + lm->head + i ] = 0;
      }
   }

   /* The layers above the first start like the first one. They are drawn at the
    * end, so a model with one layer starts from the same weights as before the
    * layers were added. U and V of such a layer read H numbers and not D. After
    * the norm these numbers have a deviation of 1, and the numbers of a token,
    * which are uniform up to 1, have 1 / sqrt( 3 ), so with 3 H above D the
    * weights are made smaller by sqrt( D / ( 3 H ) ). The argument of tanh and of
    * the gate then starts in the same range as in the first layer.
    *
    * The gates of these layers start open, from g = 1 / memory and not from
    * 1 - 1 / memory. A layer whose gates start from 1 - 1 / memory takes in a
    * step only 1 / memory of what it reads, so through K such layers a token
    * would reach the readout as 1 / memory^K of itself, and only many steps
    * later. With memory 8 and 6 layers that is 4e-6. The memory of the length
    * of memory is kept by the first layer, and a layer above it can still learn
    * to close its gates.
    */
   for( int k = 1; k < layersOf( lm ); ++k )
   {
      bn_rnn  upper = upperNet( lm );
      real   *q = p + upperAt( lm, k );
      int64_t cross = bn_rnn_cross_at( &upper );
      int64_t crossSize = bn_rnn_cross_size( &upper );
      size_t  u = ( size_t )( cross + crossSize );   /* U[ H x H ] */
      size_t  v = u + H * H + H;                     /* V[ groups x H ], after b[ H ] */
      size_t  c = v + ( size_t ) lm->groups * H;     /* c[ groups ], after V */
      double  wider = 3.0 * ( double ) lm->H;
      double  less = IIF( wider > lm->D, sqrt( ( double ) lm->D / wider ), 1 );

      upper.limit = 0;
      bn_rnn_init( &upper, rng, lm->memory, q );
      for( size_t i = 0; i < H * H; ++i )
         q[ u + i ] = ( real )( less * q[ u + i ] );
      for( size_t i = 0; i < ( size_t ) lm->groups * H; ++i )
         q[ v + i ] = ( real )( less * q[ v + i ] );
      for( int j = 0; j < lm->groups; ++j )
         q[ c + j ] = ( real ) IIF( lm->memory > 2, -log( lm->memory - 1.0 ), 0 );
      for( size_t i = 0; i < H * m; ++i )
         q[ i ] = ( real )( START_ROW / ( double ) m * bn_rng_uniform( rng ) );
      for( int64_t i = 0; i < crossSize; ++i )
         q[ cross + i ] = 0;
   }

   /* The norms between the layers start from w = 1 and b = 0. */
   for( int k = 1; k < layersOf( lm ); ++k )
   {
      real *w = p + skipNormAt( lm, k );

      for( size_t i = 0; i < H; ++i )
      {
         w[ i ] = 1;
         w[ H + i ] = 0;
      }
   }

   bn_lm_clamp( lm, p );
}

void bn_lm_clamp( const bn_lm *lm, real *p )
{
   bn_rnn net = stateNet( lm );
   bn_rnn upper = upperNet( lm );

   bn_rnn_clamp( &net, p );
   for( int k = 1; k < layersOf( lm ); ++k )
      bn_rnn_clamp( &upper, p + upperAt( lm, k ) );
}

void bn_lm_clamp_exact( const bn_lm *lm, real *p )
{
   bn_rnn net = stateNet( lm );
   bn_rnn upper = upperNet( lm );

   bn_rnn_clamp_exact( &net, p );
   for( int k = 1; k < layersOf( lm ); ++k )
      bn_rnn_clamp_exact( &upper, p + upperAt( lm, k ) );
}

double bn_lm_norm( const bn_lm *lm, const real *p )
{
   return bn_lm_norm_of( lm, p, 2 );
}

/* The largest norm over the layers. */
double bn_lm_norm_of( const bn_lm *lm, const real *p, int nt )
{
   bn_rnn net = stateNet( lm );
   bn_rnn upper = upperNet( lm );
   double most = bn_rnn_norm_of( &net, p, nt );

   for( int k = 1; k < layersOf( lm ); ++k )
   {
      double size = bn_rnn_norm_of( &upper, p + upperAt( lm, k ), nt );

      if( size > most )
         most = size;
   }

   return most;
}

double bn_lm_norm_group( const bn_lm *lm, const real *p, int group, int nt )
{
   bn_rnn net = stateNet( lm );
   bn_rnn upper = upperNet( lm );
   int    k = group / lm->groups;   /* the layer of the group */

   if( k < 1 )
      return bn_rnn_norm_group( &net, p, group, nt );

   return bn_rnn_norm_group( &upper, p + upperAt( lm, k ), group % lm->groups, nt );
}

/* The step is a contraction in a norm when every layer is. */
int bn_lm_contracts( const bn_lm *lm, const real *p )
{
   bn_rnn net = stateNet( lm );
   bn_rnn upper = upperNet( lm );
   int    norms = bn_rnn_contracts( &net, p );

   for( int k = 1; k < layersOf( lm ); ++k )
      norms &= bn_rnn_contracts( &upper, p + upperAt( lm, k ) );

   return norms;
}

bn_lm_run *bn_lm_run_new( const bn_lm *lm, int maxL )
{
   bn_lm_run *run;
   size_t     n = maxL;

   /* The norm needs a middle layer, and a tied table needs a middle layer as
    * wide as the numbers of a token.
    */
   if( maxL < 1 || ( lm->lnorm && lm->head < 1 ) || ( lm->tied && lm->head != lm->D ) )
      return NULL;

   run = bn_alloc( 1, sizeof( bn_lm_run ) );
   run->lm   = lm;
   run->maxL = maxL;
   run->gl   = bn_alloc( n * lm->V, sizeof( real ) );

   run->net    = stateNet( lm );
   run->state  = bn_rnn_run_new( &run->net, maxL );
   run->x      = bn_alloc( n * lm->D, sizeof( real ) );
   run->gx     = bn_alloc( n * lm->D, sizeof( real ) );
   run->gh     = bn_alloc( n * lm->H, sizeof( real ) );
   run->logits = bn_alloc( n * lm->V, sizeof( real ) );
   if( lm->head > 0 )
   {
      run->z  = bn_alloc( n * lm->head, sizeof( real ) );
      run->gz = bn_alloc( ( size_t ) lm->head, sizeof( real ) );
      run->keepZ = bn_alloc( n * lm->head, sizeof( real ) );
      run->zd = bn_alloc( ( size_t ) lm->head, sizeof( real ) );
      if( lm->lnorm )
      {
         run->u     = bn_alloc( n * lm->head, sizeof( real ) );
         run->uMean = bn_alloc( n, sizeof( real ) );
         run->uRstd = bn_alloc( n, sizeof( real ) );
         run->gu    = bn_alloc( ( size_t ) lm->head, sizeof( real ) );
      }
   }
   run->keepX  = bn_alloc( n * lm->D, sizeof( real ) );
   run->layers = layersOf( lm );
   run->now    = bn_alloc( ( size_t ) run->layers * lm->H, sizeof( real ) );
   run->next   = bn_alloc( ( size_t ) run->layers * lm->H, sizeof( real ) );
   run->gate   = bn_alloc( ( size_t ) run->layers * lm->H, sizeof( real ) );
   run->upper  = upperNet( lm );
   if( run->layers > 1 )
   {
      size_t above = ( size_t ) run->layers - 1;

      run->sum     = bn_alloc( ( size_t ) run->layers * ( n + 1 ) * lm->H, sizeof( real ) );
      run->fed     = bn_alloc( above * n * lm->H + 1, sizeof( real ) );
      run->fedMean = bn_alloc( above * n + 1, sizeof( real ) );
      run->fedRstd = bn_alloc( above * n + 1, sizeof( real ) );
      run->gsum    = bn_alloc( n * lm->H, sizeof( real ) );
      run->gfed    = bn_alloc( n * lm->H, sizeof( real ) );
      run->sumNow  = bn_alloc( ( size_t ) lm->H, sizeof( real ) );
      run->fedNow  = bn_alloc( ( size_t ) lm->H, sizeof( real ) );
      run->above   = bn_alloc( above, sizeof( bn_rnn_run * ) );
      for( int k = 1; k < run->layers; ++k )
         run->above[ k - 1 ] = bn_rnn_run_new( &run->upper, maxL );
   }

   return run;
}

void bn_lm_run_free( bn_lm_run *run )
{
   if( run )
   {
      for( int k = 1; k < run->layers; ++k )
         bn_rnn_run_free( run->above[ k - 1 ] );
      free( run->above );
      free( run->sum );
      free( run->fed );
      free( run->fedMean );
      free( run->fedRstd );
      free( run->gsum );
      free( run->gfed );
      free( run->sumNow );
      free( run->fedNow );
      bn_rnn_run_free( run->state );
      free( run->x );
      free( run->gx );
      free( run->gh );
      free( run->logits );
      free( run->gl );
      free( run->z );
      free( run->gz );
      free( run->now );
      free( run->next );
      free( run->gate );
      free( run->keepX );
      free( run->keepZ );
      free( run->zd );
      free( run->u );
      free( run->uMean );
      free( run->uRstd );
      free( run->gu );
      free( run );
   }
}

/* The part of the numbers to switch off, from 0 to 0.9. */
static double dropRate( double rate )
{
   return IIF( rate > 0, IIF( rate < 0.9, rate, 0.9 ), 0 );
}

void bn_lm_run_drop( bn_lm_run *run, double rate, uint64_t seed )
{
   run->drop = dropRate( rate );
   run->dropSeed = seed;
}

/* Draws which numbers of the window stay. The ones that stay are multiplied by
 * 1 / ( 1 - drop ), so the mean does not change. First come the numbers of the
 * tokens and then the outputs of the middle layer, from one rng.
 */
void bn_lm_keep( const bn_lm *lm, double rate, uint64_t seed, int L, real *keepX, real *keepZ )
{
   double drop = dropRate( rate );
   real   keep = ( real )( 1 / ( 1 - drop ) );
   size_t nx = ( size_t ) L * lm->D;
   size_t nz = ( size_t ) L * lm->head;
   bn_rng rng;

   bn_rng_seed( &rng, seed );
   for( size_t i = 0; i < nx; ++i )
      keepX[ i ] = IIF( ( bn_rng_uniform( &rng ) + 1 ) / 2 < drop, 0, keep );
   for( size_t i = 0; i < nz; ++i )
      keepZ[ i ] = IIF( ( bn_rng_uniform( &rng ) + 1 ) / 2 < drop, 0, keep );
}

/* The run of layer k, counted from 0. */
static bn_rnn_run *layerRun( const bn_lm_run *run, int k )
{
   return IIF( k < 1, run->state, run->above[ k - 1 ] );
}

/* One step of all layers for the numbers x[ D ] of a token, from run->now to
 * run->next, which are then swapped. A layer above the first reads the sum of
 * the new states of the layers below it after its norm, and the sum of all
 * layers is left in run->sumNow for the readout.
 */
static void stepLayers( bn_lm_run *run, const real *p, const real *x )
{
   size_t H = run->lm->H;
   real  *swap = run->now;

   /* With a tied table the numbers of the token are multiplied first. The
    * buffer of the inputs of a window is free here.
    */
   if( run->lm->tied )
   {
      real scale = ( real ) tokenScale( run->lm );

      for( int i = 0; i < run->lm->D; ++i )
         run->x[ i ] = scale * x[ i ];
      x = run->x;
   }
   bn_rnn_step( &run->net, p, x, run->now, run->next, run->gate );
   if( run->layers > 1 )
   {
      memcpy( run->sumNow, run->next, sizeof( real ) * H );
      for( int k = 1; k < run->layers; ++k )
      {
         const real *w = p + skipNormAt( run->lm, k );
         real        mean, rstd;

         normForward( run->sumNow, w, w + H, run->lm->H, run->fedNow, &mean, &rstd );
         bn_rnn_step( &run->upper, p + upperAt( run->lm, k ), run->fedNow, run->now + k * H, run->next + k * H,
                      run->gate + k * H );
         for( size_t i = 0; i < H; ++i )
            run->sumNow[ i ] += run->next[ k * H + i ];
      }
   }
   run->now = run->next;
   run->next = swap;
}

/* The states read by the readout in a window, L + 1 of them, and the first is
 * the one the window started from. With one layer they are its states, and with
 * more the sums of the states of all layers.
 */
static const real *readStates( const bn_lm_run *run )
{
   if( run->layers > 1 )
      return run->sum + ( size_t )( run->layers - 1 ) * ( ( size_t ) run->maxL + 1 ) * run->lm->H;

   return run->state->h;
}

/* The layers above the first, after the first layer has read the window. Layer k reads the sum of the layers below it after its norm.
 */
static void forwardSkip( bn_lm_run *run, const real *p, const real *h0, int L )
{
   const bn_lm *lm = run->lm;
   size_t       H = lm->H;
   size_t       kept = ( size_t ) run->maxL + 1;   /* states of a layer kept for a window */

   memcpy( run->sum, run->state->h, sizeof( real ) * ( size_t )( L + 1 ) * H );
   for( int k = 1; k < run->layers; ++k )
   {
      const real *below = run->sum + ( size_t )( k - 1 ) * kept * H;
      real       *here = run->sum + ( size_t ) k * kept * H;
      real       *fed = run->fed + ( size_t )( k - 1 ) * run->maxL * H;
      real       *mean = run->fedMean + ( size_t )( k - 1 ) * run->maxL;
      real       *rstd = run->fedRstd + ( size_t )( k - 1 ) * run->maxL;
      const real *w = p + skipNormAt( lm, k );
      const real *made;

      for( int t = 0; t < L; ++t )
         normForward( below + ( size_t )( t + 1 ) * H, w, w + H, lm->H, fed + ( size_t ) t * H, mean + t, rstd + t );
      bn_rnn_forward_from( layerRun( run, k ), p + upperAt( lm, k ), fed, IIF( h0, h0 + k * H, NULL ), L );
      made = layerRun( run, k )->h;
      for( size_t i = 0; i < ( size_t )( L + 1 ) * H; ++i )
         here[ i ] = below[ i ] + made[ i ];
   }
}

/* The way back through forwardSkip. In run->gsum there is dL/d of the sum of
 * all layers in every place of the window. The sum of the layers 0 .. k is the
 * sum of the layers below plus the state of layer k, so the state of layer k
 * gets the same dL/d as the sum, and the sum of the layers below gets it too,
 * together with what comes back through the norm of layer k.
 */
static void backwardSkip( bn_lm_run *run, const real *p, int L, real *grad )
{
   const bn_lm *lm = run->lm;
   size_t       H = lm->H;
   size_t       kept = ( size_t ) run->maxL + 1;

   for( int k = run->layers - 1; k > 0; --k )
   {
      const real *below = run->sum + ( size_t )( k - 1 ) * kept * H;
      const real *fed = run->fed + ( size_t )( k - 1 ) * run->maxL * H;
      const real *mean = run->fedMean + ( size_t )( k - 1 ) * run->maxL;
      const real *rstd = run->fedRstd + ( size_t )( k - 1 ) * run->maxL;
      const real *w = p + skipNormAt( lm, k );
      real       *dw = grad + skipNormAt( lm, k );

      bn_rnn_backward( layerRun( run, k ), p + upperAt( lm, k ), fed, run->gsum, grad + upperAt( lm, k ), run->gfed );
      for( int t = 0; t < L; ++t )
      {
         real *g = run->gsum + ( size_t ) t * H;

         normBackward( below + ( size_t )( t + 1 ) * H, w, mean[ t ], rstd[ t ], run->gfed + ( size_t ) t * H, lm->H,
                       dw, dw + H, run->fedNow );
         for( size_t i = 0; i < H; ++i )
            g[ i ] += run->fedNow[ i ];
      }
   }
}

/* The scores[ L x V ] for the window ids[ 0..L-1 ]. The state starts from
 * h0[ layers x H ], or from zeros when h0 is NULL.
 */
static const real *forward( bn_lm_run *run, const real *p, const bn_token *ids, const real *h0, int L )
{
   const bn_lm *lm = run->lm;
   size_t       D = lm->D;
   size_t       H = lm->H;
   int          V = lm->V;
   const real  *table = p + tableAt( lm );
   const real  *out = p + scoresAt( lm );
   const real  *bias = p + biasAt( lm );

   for( int t = 0; t < L; ++t )
      memcpy( run->x + t * D, table + ids[ t ] * D, sizeof( real ) * D );
   if( lm->tied )
   {
      real scale = ( real ) tokenScale( lm );

      for( size_t i = 0; i < ( size_t ) L * D; ++i )
         run->x[ i ] *= scale;
   }

   if( run->dropping )
   {
      for( size_t i = 0; i < ( size_t ) L * D; ++i )
         run->x[ i ] *= run->keepX[ i ];
   }

   bn_rnn_forward_from( run->state, p, run->x, h0, L );
   if( run->layers > 1 )
      forwardSkip( run, p, h0, L );

   /* The state after token t scores token t + 1. */
   for( int t = 0; t < L; ++t )
   {
      real       *row = run->logits + ( size_t ) t * V;
      const real *h = readStates( run ) + ( t + 1 ) * H;

      if( lm->head > 0 )
      {
         real       *z = run->z + ( size_t ) t * lm->head;
         const real *read = z;   /* what O reads */

         hidden( lm, p, h, z );
         if( run->dropping )
         {
            const real *keep = run->keepZ + ( size_t ) t * lm->head;

            for( int i = 0; i < lm->head; ++i )
               run->zd[ i ] = z[ i ] * keep[ i ];
            read = run->zd;
         }
         if( lm->lnorm )
         {
            real *u = run->u + ( size_t ) t * lm->head;

            normForward( read, p + normAt( lm ), p + normAt( lm ) + lm->head, lm->head, u, run->uMean + t,
                         run->uRstd + t );
            read = u;
         }
         bn_matvec( out, read, row, V, lm->head );
      }
      else
         bn_matvec( out, h, row, V, lm->H );
      for( int j = 0; j < V; ++j )
         row[ j ] += bias[ j ];
   }

   return run->logits;
}

/* Called after forward with dL/dscores in run->gl. The gradient is added to
 * grad.
 */
static void backward( bn_lm_run *run, const real *p, const bn_token *ids, int L, real *grad )
{
   const bn_lm *lm = run->lm;
   size_t       D = lm->D;
   size_t       H = lm->H;
   int          V = lm->V;
   const real  *out = p + scoresAt( lm );
   real        *dTable = grad + tableAt( lm );
   real        *dOut = grad + scoresAt( lm );
   real        *dBias = grad + biasAt( lm );
   real        *gh = IIF( run->layers > 1, run->gsum, run->gh );   /* dL/d of what the readout reads */

   for( int t = 0; t < L; ++t )
   {
      const real *g = run->gl + ( size_t ) t * V;
      const real *h = readStates( run ) + ( t + 1 ) * H;

      if( lm->head > 0 )
      {
         size_t      n = lm->head;
         const real *A = p + hiddenAt( lm );
         real       *dA = grad + hiddenAt( lm );
         real       *da = dA + n * H;
         const real *z = run->z + ( size_t ) t * n;
         const real *keep = IIF( run->dropping, run->keepZ + ( size_t ) t * n, NULL );
         const real *read = z;      /* the input of O before the norm */
         real       *dz = run->gz;

         if( keep )
         {
            for( size_t i = 0; i < n; ++i )
               run->zd[ i ] = z[ i ] * keep[ i ];
            read = run->zd;
         }

         {
            const real *seen = IIF( lm->lnorm, run->u + ( size_t ) t * n, read );   /* what O reads */

            for( int j = 0; j < V; ++j )
            {
               real *row = dOut + j * n;

               dBias[ j ] += g[ j ];
               for( size_t i = 0; i < n; ++i )
                  row[ i ] += g[ j ] * seen[ i ];
            }
         }
         /* Through tanh this is dL/d( A h + a ) = ( O^T g )( 1 - z^2 ). With
          * dropout O^T g first goes through keep, and with the norm it goes
          * through the norm even before that.
          */
         if( lm->lnorm )
         {
            bn_matvecT( out, g, run->gu, V, lm->head );
            normBackward( read, p + normAt( lm ), run->uMean[ t ], run->uRstd[ t ], run->gu, lm->head,
                          grad + normAt( lm ), grad + normAt( lm ) + lm->head, dz );
         }
         else
            bn_matvecT( out, g, dz, V, lm->head );
         if( keep )
         {
            for( size_t i = 0; i < n; ++i )
               dz[ i ] *= keep[ i ];
         }
         for( size_t i = 0; i < n; ++i )
            dz[ i ] *= 1 - z[ i ] * z[ i ];
         for( size_t i = 0; i < n; ++i )
         {
            real *row = dA + i * H;

            da[ i ] += dz[ i ];
            for( size_t k = 0; k < H; ++k )
               row[ k ] += dz[ i ] * h[ k ];
         }
         bn_matvecT( A, dz, gh + t * H, lm->head, lm->H );
         continue;
      }

      for( int j = 0; j < V; ++j )
      {
         real *row = dOut + j * H;

         dBias[ j ] += g[ j ];
         for( size_t i = 0; i < H; ++i )
            row[ i ] += g[ j ] * h[ i ];
      }
      bn_matvecT( out, g, gh + t * H, V, lm->H );
   }

   /* From the last layer down to the first. */
   if( run->layers > 1 )
      backwardSkip( run, p, L, grad );
   bn_rnn_backward( run->state, p, run->x, gh, grad, run->gx );
   /* The table was read multiplied by tokenScale. */
   if( lm->tied )
   {
      real scale = ( real ) tokenScale( lm );

      for( size_t i = 0; i < ( size_t ) L * D; ++i )
         run->gx[ i ] *= scale;
   }

   for( int t = 0; t < L; ++t )
   {
      real       *row = dTable + ids[ t ] * D;
      const real *g = run->gx + t * D;

      if( run->dropping )
      {
         const real *keep = run->keepX + t * D;

         for( size_t i = 0; i < D; ++i )
            row[ i ] += g[ i ] * keep[ i ];
      }
      else
      {
         for( size_t i = 0; i < D; ++i )
            row[ i ] += g[ i ];
      }
   }
}

/* Sets prob[ V ] = softmax( row ) and returns -ln prob[ target ]. The buffer
 * prob can be NULL.
 */
static double softmax( const real *row, int V, int target, real *prob )
{
   double top = row[ 0 ];
   double sum = 0;

   for( int j = 1; j < V; ++j )
   {
      if( row[ j ] > top )
         top = row[ j ];
   }
   for( int j = 0; j < V; ++j )
      sum += exp( row[ j ] - top );

   if( prob )
   {
      for( int j = 0; j < V; ++j )
         prob[ j ] = ( real )( exp( row[ j ] - top ) / sum );
   }

   return log( sum ) + top - row[ target ];
}

/* The loss of bn_lm_loss for a window whose state starts from h0[ H ], or from
 * zeros when h0 is NULL.
 */
static double lossFrom( bn_lm_run *run, const real *p, const bn_token *ids, const real *h0, int L, real *grad )
{
   int         V = run->lm->V;
   const real *logits;
   double      loss = 0;

   /* Dropout works only here, so bn_lm_next and bn_lm_feed always use the whole
    * model.
    */
   run->dropping = run->drop > 0;
   if( run->dropping )
      bn_lm_keep( run->lm, run->drop, run->dropSeed, L, run->keepX, run->keepZ );
   logits = forward( run, p, ids, h0, L );

   for( int t = 0; t < L; ++t )
   {
      real *g = run->gl + ( size_t ) t * V;
      int   target = ids[ t + 1 ];

      loss += softmax( logits + ( size_t ) t * V, V, target, IIF( grad, g, NULL ) );

      if( grad )
      {
         /* The derivative of the mean over L places is ( prob - hit ) / L,
          * where hit is 1 for the right token and 0 for the others.
          */
         g[ target ] -= 1;
         for( int j = 0; j < V; ++j )
            g[ j ] /= L;
      }
   }

   if( grad )
      backward( run, p, ids, L, grad );
   run->dropping = 0;

   return loss / L;
}

/* Reads ids[ 0..n-1 ] from a zero state and leaves the state in run->now. Only
 * the state is computed and not the scores. It is the same step as in
 * bn_lm_feed, with the whole model.
 */
static void warmUp( bn_lm_run *run, const real *p, const bn_token *ids, int n )
{
   const bn_lm *lm = run->lm;
   const real  *table = p + tableAt( lm );

   bn_lm_reset( run );
   for( int t = 0; t < n; ++t )
      stepLayers( run, p, table + ( size_t ) ids[ t ] * lm->D );
}

double bn_lm_loss( bn_lm_run *run, const real *p, const bn_token *ids, int L, real *grad )
{
   return lossFrom( run, p, ids, NULL, L, grad );
}

double bn_lm_loss_warm( bn_lm_run *run, const real *p, const bn_token *ids, int warm, int L, real *grad )
{
   if( warm < 1 )
      return lossFrom( run, p, ids, NULL, L, grad );

   warmUp( run, p, ids, warm );

   return lossFrom( run, p, ids + warm, run->now, L, grad );
}

void bn_lm_next( bn_lm_run *run, const real *p, const bn_token *ids, int L, real *prob )
{
   int         V = run->lm->V;
   const real *logits = forward( run, p, ids, NULL, L );

   softmax( logits + ( size_t )( L - 1 ) * V, V, 0, prob );
}

void bn_lm_reset( bn_lm_run *run )
{
   memset( run->now, 0, sizeof( real ) * ( size_t ) run->layers * ( size_t ) run->lm->H );
   if( run->layers > 1 )
      memset( run->sumNow, 0, sizeof( real ) * ( size_t ) run->lm->H );
}

const real *bn_lm_gates( const bn_lm_run *run )
{
   return run->gate;
}

/* What the matrix of the scores reads in place t of the window read last by
 * forward without dropout, and with t = 0 after feedScores.
 */
static const real *readOf( const bn_lm_run *run, int t )
{
   const bn_lm *lm = run->lm;

   if( lm->head > 0 )
      return IIF( lm->lnorm, run->u, run->z ) + ( size_t ) t * lm->head;

   return readStates( run ) + ( size_t )( t + 1 ) * lm->H;
}

const real *bn_lm_read( const bn_lm_run *run )
{
   if( run->lm->head > 0 )
      return readOf( run, 0 );

   return IIF( run->layers > 1, run->sumNow, run->now );
}

/* Adds a token to the text read so far and leaves the scores of the next one in
 * run->logits.
 */
static void feedScores( bn_lm_run *run, const real *p, int token )
{
   const bn_lm *lm = run->lm;
   int          V = lm->V;
   const real  *bias = p + biasAt( lm );
   const real  *h;   /* what the readout reads */

   /* The same step as in bn_rnn_forward, but the state does not go back to
    * zero at the start of a window.
    */
   stepLayers( run, p, p + tableAt( lm ) + ( size_t ) token * lm->D );
   h = IIF( run->layers > 1, run->sumNow, run->now );

   if( lm->head > 0 )
   {
      hidden( lm, p, h, run->z );
      if( lm->lnorm )
      {
         normForward( run->z, p + normAt( lm ), p + normAt( lm ) + lm->head, lm->head, run->u, run->uMean,
                      run->uRstd );
         bn_matvec( p + scoresAt( lm ), run->u, run->logits, V, lm->head );
      }
      else
         bn_matvec( p + scoresAt( lm ), run->z, run->logits, V, lm->head );
   }
   else
      bn_matvec( p + scoresAt( lm ), h, run->logits, V, lm->H );
   for( int j = 0; j < V; ++j )
      run->logits[ j ] += bias[ j ];
}

void bn_lm_feed( bn_lm_run *run, const real *p, int token, real *prob )
{
   feedScores( run, p, token );
   softmax( run->logits, run->lm->V, 0, prob );
}

int bn_lm_sample( const real *prob, int V, double temperature, bn_rng *rng )
{
   double sum = 0;
   double draw;
   int    best = 0;

   for( int j = 1; j < V; ++j )
   {
      if( prob[ j ] > prob[ best ] )
         best = j;
   }
   if( temperature <= 0 )
      return best;

   for( int j = 0; j < V; ++j )
      sum += pow( prob[ j ], 1 / temperature );

   draw = ( bn_rng_uniform( rng ) + 1 ) / 2 * sum;
   for( int j = 0; j < V; ++j )
   {
      draw -= pow( prob[ j ], 1 / temperature );
      if( draw < 0 )
         return j;
   }

   return best;
}

char *bn_lm_reply( const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                   const char *prompt, long promptSize, int most, long *size )
{
   return bn_lm_reply_pieces( lm, p, run, prob, tok, prompt, promptSize, most, NULL, NULL, size );
}

/* The text is read and written either by a run with the parameters p or, when
 * small is given, by a model kept packed in memory.
 */
static void replyFeed( bn_lm_run *run, const real *p, bn_lm_small *small, int token, real *prob )
{
   if( small )
      bn_lm_small_feed( small, token, prob );
   else
      bn_lm_feed( run, p, token, prob );
}

static char *reply( const bn_lm *lm, const real *p, bn_lm_run *run, bn_lm_small *small, real *prob, const bn_tok *tok,
                    const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo, long *size )
{
   int     going = 1;
   int    *ids;
   size_t  count = 0;
   char   *out = bn_alloc( ( size_t ) IIF( most > 0, most, 0 ) * 64 + 1, 1 );
   long    used = 0;

   if( tok )
      ids = bn_tok_encode( tok, prompt, ( size_t ) promptSize, &count );
   else
   {
      count = ( size_t ) promptSize;
      ids = bn_alloc( count + 1, sizeof( int ) );
      for( size_t i = 0; i < count; ++i )
         ids[ i ] = ( unsigned char ) prompt[ i ];
   }
   if( ids == NULL || count < 1 )
   {
      free( ids );
      *size = 0;
      return out;
   }

   if( small )
      bn_lm_small_reset( small );
   else
      bn_lm_reset( run );
   for( size_t i = 0; i < count && going; ++i )
   {
      replyFeed( run, p, small, ids[ i ], prob );
      going = piece == NULL || piece( cargo, "", 0 );
   }
   free( ids );

   for( int k = 0; k < most && going; ++k )
   {
      int    id = bn_lm_sample( prob, lm->V, 0, NULL );   /* temperature 0 takes the most probable token */
      char   one[ 64 ];
      size_t n = 1;
      long   was = used;
      int    ended = 0;

      if( tok )
      {
         void *bytes = bn_tok_decode( tok, &id, 1, &n );

         if( bytes == NULL || n > sizeof( one ) )
         {
            free( bytes );
            break;
         }
         memcpy( one, bytes, n );
         free( bytes );
      }
      else
         one[ 0 ] = ( char ) id;

      for( size_t i = 0; i < n && !ended; ++i )
      {
         if( one[ i ] == '\n' || one[ i ] == '\r' )
            ended = used > 0;                 /* empty lines at the beginning are skipped */
         else if( used > 0 || one[ i ] != ' ' )
            out[ used++ ] = one[ i ];
      }
      going = piece == NULL || piece( cargo, out + was, used - was );
      if( ended || !going )
         break;

      replyFeed( run, p, small, id, prob );
   }

   out[ used ] = 0;
   *size = used;

   return out;
}

char *bn_lm_reply_pieces( const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                          const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo, long *size )
{
   return reply( lm, p, run, NULL, prob, tok, prompt, promptSize, most, piece, cargo, size );
}

char *bn_lm_small_reply_pieces( bn_lm_small *s, real *prob, const bn_tok *tok, const char *prompt, long promptSize,
                                int most, bn_lm_piece piece, void *cargo, long *size )
{
   bn_lm lm;

   bn_lm_small_model( s, &lm );

   return reply( &lm, NULL, NULL, s, prob, tok, prompt, promptSize, most, piece, cargo, size );
}

double bn_lm_bits( const bn_lm *lm, const real *p, const bn_token *ids, long count, int L )
{
   return bn_lm_bits_warm( lm, p, ids, count, L, 0 );
}

double bn_lm_bits_warm( const bn_lm *lm, const real *p, const bn_token *ids, long count, int L, int warm )
{
   bn_lm_run *run = bn_lm_run_new( lm, L );
   double     nats = 0;
   long       at = 0;

   if( run == NULL || count < 2 )
   {
      bn_lm_run_free( run );
      return -1;
   }

   /* The windows overlap by one token, so the last token of a window is the
    * first one of the next. The warm-up of a window is made of the tokens right
    * before it, and a window near the beginning of the text has fewer of them.
    */
#ifdef _OPENMP
   {
      /* The windows are computed on all threads and added in the same order as
       * without OpenMP, so the result is the same.
       */
      long        windows = ( count - 1 + L - 1 ) / L;
      int         threads = omp_get_max_threads();
      bn_lm_run **runs = bn_alloc( ( size_t ) threads, sizeof( bn_lm_run * ) );
      double     *part = bn_alloc( ( size_t ) windows, sizeof( double ) );

      ( void ) at;
      runs[ 0 ] = run;
      for( int i = 1; i < threads; ++i )
         runs[ i ] = bn_lm_run_new( lm, L );

      #pragma omp parallel for schedule( dynamic, 16 ) num_threads( threads )
      for( long k = 0; k < windows; ++k )
      {
         long from = k * L;
         int  n = IIF( count - 1 - from < L, ( int )( count - 1 - from ), L );
         int  w = IIF( warm < 1, 0, IIF( from < warm, ( int ) from, warm ) );

         part[ k ] = n * bn_lm_loss_warm( runs[ omp_get_thread_num() ], p, ids + from - w, w, n, NULL );
      }

      for( long k = 0; k < windows; ++k )
         nats += part[ k ];

      for( int i = 0; i < threads; ++i )
         bn_lm_run_free( runs[ i ] );
      free( runs );
      free( part );
   }
#else
   while( at + 1 < count )
   {
      int n = IIF( count - 1 - at < L, ( int )( count - 1 - at ), L );
      int w = IIF( warm < 1, 0, IIF( at < warm, ( int ) at, warm ) );

      nats += n * bn_lm_loss_warm( run, p, ids + at - w, w, n, NULL );
      at += n;
   }

   bn_lm_run_free( run );
#endif

   return nats / log( 2.0 );
}

double bn_lm_bits_carried( const bn_lm *lm, const real *p, const bn_token *ids, long count )
{
   bn_lm_run *run = bn_lm_run_new( lm, 1 );
   double     nats = 0;

   if( run == NULL || count < 2 )
   {
      bn_lm_run_free( run );
      return -1;
   }

   /* After ids[ 0..t ] the scores are those of ids[ t + 1 ], as in bn_lm_loss. */
   for( long t = 0; t + 1 < count; ++t )
   {
      feedScores( run, p, ids[ t ] );
      nats += softmax( run->logits, lm->V, ids[ t + 1 ], NULL );
   }

   bn_lm_run_free( run );

   return nats / log( 2.0 );
}

/* The cache of one place of the text, see bn_lm_bits_cache. The pairs of the
 * cache are those from first to e - 1 in keys and next, and the pair e is the
 * place itself with the token that came. With nat = -ln P_model of that token,
 * out[ thetas x lambdas ] gets -ln P of it. The buffer dots has room for the
 * pairs of the cache.
 */
static void cachePlace( const real *keys, const bn_token *next, size_t W, size_t first, size_t e, double nat,
                        const double *theta, int thetas, const double *lambda, int lambdas, double *dots, double *out )
{
   const real *key = keys + e * W;
   size_t      pairs = e - first;
   int         target = next[ e ];
   double      most = 0;

   for( size_t i = 0; i < pairs; ++i )
   {
      const real *other = keys + ( first + i ) * W;
      double      dot = 0;

      for( size_t j = 0; j < W; ++j )
         dot += ( double ) key[ j ] * other[ j ];
      dots[ i ] = dot;
      if( i == 0 || dot > most )
         most = dot;
   }

   for( int a = 0; a < thetas; ++a )
   {
      double all = 0;
      double hit = 0;

      /* theta is not negative, so the largest weight is 1 and the sum is never 0. */
      for( size_t i = 0; i < pairs; ++i )
      {
         double weight = exp( theta[ a ] * ( dots[ i ] - most ) );

         all += weight;
         if( next[ first + i ] == target )
            hit += weight;
      }

      for( int b = 0; b < lambdas; ++b )
      {
         double *one = out + ( size_t ) a * lambdas + b;

         /* Without a cache the model is alone and the number is the same as
          * in bn_lm_bits_warm.
          */
         if( pairs < 1 || lambda[ b ] <= 0 )
            *one = nat;
         else
         {
            double prob = ( 1 - lambda[ b ] ) * exp( -nat ) + lambda[ b ] * hit / all;

            /* A probability too small for a double: the cache gave nothing. */
            *one = IIF( prob > 0, -log( prob ), nat - log( 1 - lambda[ b ] ) );
         }
      }
   }
}

/* The number of the thread inside a loop of OpenMP, and 0 without it. */
static int threadNow( void )
{
#ifdef _OPENMP
   return omp_get_thread_num();
#else
   return 0;
#endif
}

int bn_lm_bits_cache( const bn_lm *lm, const real *p, const bn_token *ids, long count, int L, int warm, int size,
                      const double *theta, int thetas, const double *lambda, int lambdas, double *bits )
{
   size_t      W = outWidth( lm );
   int         V = lm->V;
   long        places = count - 1;   /* place g is the state after ids[ g ], which scores ids[ g + 1 ] */
   int         carried = L < 1;
   int         window;               /* predictions in a window, not more than there are places */
   size_t      part;                 /* places whose cache is computed at once, whole windows */
   size_t      kept;                 /* pairs of the cache */
   size_t      have = 0;             /* pairs from before the part, at the beginning of keys and next */
   size_t      results;
   int         threads = 1;
   int         readers;              /* runs that read the windows */
   bn_lm_run **runs;
   real       *keys;                 /* ( kept + part ) x W: the pairs from before the part, then its places */
   bn_token   *next;                 /* the token that came after every key */
   double     *nats;                 /* -ln P_model of the token that came, for every place of the part */
   double     *sums;                 /* part x results */
   double     *dots;                 /* threads x kept */

   if( count < 2 || L < 0 || size < 1 || thetas < 1 || lambdas < 1 )
      return 0;
   for( int a = 0; a < thetas; ++a )
   {
      if( !( theta[ a ] >= 0 && theta[ a ] <= DBL_MAX ) )
         return 0;
   }
   for( int b = 0; b < lambdas; ++b )
   {
      if( !( lambda[ b ] >= 0 && lambda[ b ] < 1 ) )
         return 0;
   }

#ifdef _OPENMP
   threads = omp_get_max_threads();
#endif
   window  = IIF( carried, 1, IIF( L < places, L, ( int ) places ) );
   part    = IIF( window >= CACHE_PART, ( size_t ) window, ( size_t )( CACHE_PART / window ) * window );
   kept    = IIF( size < places, ( size_t ) size, ( size_t ) places );
   results = ( size_t ) thetas * lambdas;
   readers = IIF( carried, 1, threads );

   runs = bn_alloc( ( size_t ) readers, sizeof( bn_lm_run * ) );
   for( int i = 0; i < readers; ++i )
      runs[ i ] = bn_lm_run_new( lm, window );
   if( runs[ 0 ] == NULL )
   {
      free( runs );
      return 0;
   }

   keys = bn_alloc( ( kept + part ) * W, sizeof( real ) );
   next = bn_alloc( kept + part, sizeof( bn_token ) );
   nats = bn_alloc( part, sizeof( double ) );
   sums = bn_alloc( part * results, sizeof( double ) );
   dots = bn_alloc( ( size_t ) threads * kept, sizeof( double ) );

   for( size_t i = 0; i < results; ++i )
      bits[ i ] = 0;

   for( long from = 0; from < places; )
   {
      long n = IIF( places - from < ( long ) part, places - from, ( long ) part );

      /* First the model reads the part, and the keys of its places are kept. */
      if( carried )
      {
         for( long j = 0; j < n; ++j )
         {
            feedScores( runs[ 0 ], p, ids[ from + j ] );
            nats[ j ] = softmax( runs[ 0 ]->logits, V, ids[ from + j + 1 ], NULL );
            memcpy( keys + ( have + ( size_t ) j ) * W, bn_lm_read( runs[ 0 ] ), sizeof( real ) * W );
            next[ have + ( size_t ) j ] = ids[ from + j + 1 ];
         }
      }
      else
      {
         long windows = ( n + window - 1 ) / window;

         /* The same windows and warm-ups as in bn_lm_bits_warm. A window fills
          * only its own places, so the result does not depend on the threads.
          */
#ifdef _OPENMP
         #pragma omp parallel for schedule( dynamic, 1 ) num_threads( readers )
#endif
         for( long k = 0; k < windows; ++k )
         {
            bn_lm_run  *run = runs[ threadNow() ];
            long        at = from + k * window;
            int         len = IIF( places - at < window, ( int )( places - at ), window );
            int         w = IIF( warm < 1, 0, IIF( at < warm, ( int ) at, warm ) );
            const real *logits;

            if( w > 0 )
               warmUp( run, p, ids + at - w, w );
            logits = forward( run, p, ids + at, IIF( w > 0, run->now, NULL ), len );

            for( int t = 0; t < len; ++t )
            {
               size_t j = ( size_t )( at - from ) + ( size_t ) t;

               nats[ j ] = softmax( logits + ( size_t ) t * V, V, ids[ at + t + 1 ], NULL );
               memcpy( keys + ( have + j ) * W, readOf( run, t ), sizeof( real ) * W );
               next[ have + j ] = ids[ at + t + 1 ];
            }
         }
      }

      /* Then the cache of every place, which reads only the pairs before it. */
#ifdef _OPENMP
      #pragma omp parallel for schedule( dynamic, 64 ) num_threads( threads )
#endif
      for( long j = 0; j < n; ++j )
      {
         size_t e = have + ( size_t ) j;

         cachePlace( keys, next, W, IIF( e > kept, e - kept, 0 ), e, nats[ j ], theta, thetas, lambda, lambdas,
                     dots + ( size_t ) threadNow() * kept, sums + ( size_t ) j * results );
      }

      /* The places are always added from the first to the last. */
      for( long j = 0; j < n; ++j )
      {
         for( size_t i = 0; i < results; ++i )
            bits[ i ] += sums[ ( size_t ) j * results + i ];
      }

      /* The last pairs go to the beginning, for the next part. */
      if( have + ( size_t ) n > kept )
      {
         size_t gone = have + ( size_t ) n - kept;

         memmove( keys, keys + gone * W, sizeof( real ) * kept * W );
         memmove( next, next + gone, sizeof( bn_token ) * kept );
         have = kept;
      }
      else
         have += ( size_t ) n;

      from += n;
   }

   for( size_t i = 0; i < results; ++i )
      bits[ i ] /= log( 2.0 );

   for( int i = 0; i < readers; ++i )
      bn_lm_run_free( runs[ i ] );
   free( runs );
   free( keys );
   free( next );
   free( nats );
   free( sums );
   free( dots );

   return 1;
}

double bn_lm_bits_frequency( const bn_token *ids, long count )
{
   long  *seen;
   double nats = 0;

   if( count < 2 )
      return -1;

   /* There is a place for every possible token, so the dictionary can have any
    * size.
    */
   seen = bn_alloc( BN_TOK_MAX_VOCAB, sizeof( long ) );

   /* The same tokens as in bn_lm_bits, which are all but the first. */
   for( long i = 1; i < count; ++i )
      ++seen[ ids[ i ] ];

   for( int j = 0; j < BN_TOK_MAX_VOCAB; ++j )
   {
      if( seen[ j ] > 0 )
         nats -= ( double ) seen[ j ] * log( ( double ) seen[ j ] / ( double )( count - 1 ) );
   }

   free( seen );

   return nats / log( 2.0 );
}

bn_lm_trainer *bn_lm_trainer_new( const bn_lm *lm, const bn_lm_setup *setup )
{
   bn_lm_run     *run = bn_lm_run_new( lm, setup->L );
   bn_lm_trainer *trainer;

   if( run == NULL )
      return NULL;

   trainer = bn_alloc( 1, sizeof( bn_lm_trainer ) );
   trainer->lm    = lm;
   trainer->setup = *setup;
   trainer->run   = run;
   trainer->np    = bn_lm_size( lm );
   trainer->adam  = bn_adam_new( trainer->np );
   trainer->grad  = bn_alloc( ( size_t ) trainer->np, sizeof( real ) );
   trainer->step  = 0;

#ifdef _OPENMP
   trainer->threads = omp_get_max_threads();
   trainer->runs    = bn_alloc( ( size_t ) trainer->threads, sizeof( bn_lm_run * ) );
   trainer->runs[ 0 ] = run;
   for( int i = 1; i < trainer->threads; ++i )
      trainer->runs[ i ] = bn_lm_run_new( lm, setup->L );
   trainer->grads   = bn_alloc( ( size_t ) setup->batch * ( size_t ) trainer->np, sizeof( real ) );
   trainer->at      = bn_alloc( ( size_t ) setup->batch, sizeof( long ) );
   trainer->losses  = bn_alloc( ( size_t ) setup->batch, sizeof( double ) );
#endif

   return trainer;
}

void bn_lm_trainer_free( bn_lm_trainer *trainer )
{
   if( trainer )
   {
      if( trainer->runs )
      {
         for( int i = 1; i < trainer->threads; ++i )
            bn_lm_run_free( trainer->runs[ i ] );
         free( trainer->runs );
      }
      free( trainer->grads );
      free( trainer->at );
      free( trainer->losses );
      free( trainer->batchAt );
      bn_lm_run_free( trainer->run );
      bn_adam_free( trainer->adam );
      free( trainer->grad );
      free( trainer );
   }
}

/* The dropout seed of one window is made from the number of the step, the start
 * of the window and its number in the step. No numbers are taken from rng and
 * nothing depends on the thread, so training with dropout can be repeated, and
 * it can be resumed without new fields in the training state.
 */
uint64_t bn_lm_drop_seed( long step, long at, int i )
{
   return ( ( uint64_t ) step + 1 ) * 0x9E3779B97F4A7C15ULL ^ ( ( uint64_t ) at + 1 ) * 0xBF58476D1CE4E5B9ULL ^
          ( ( uint64_t ) i + 1 ) * 0x94D049BB133111EBULL;
}

/* Weight decay only on the matrices: W, the weights between the groups, U, V,
 * the table of tokens, A and O are multiplied by keep. The biases b, c, a and o
 * and the parameters of the norm are left, as is usual in language models, for
 * example in GPT-2 and GPT-3.
 */
static void decayMatrices( const bn_lm *lm, real *p, double keep )
{
   bn_rnn net = stateNet( lm );
   bn_rnn upper = upperNet( lm );
   size_t A = hiddenAt( lm );

   bn_rnn_decay( &net, p, keep );
   for( int k = 1; k < layersOf( lm ); ++k )
      bn_rnn_decay( &upper, p + upperAt( lm, k ), keep );
   for( size_t i = tableAt( lm ); i < A + ( size_t ) lm->head * ( size_t ) lm->H; ++i )
      p[ i ] = ( real )( keep * p[ i ] );
   for( size_t i = outAt( lm ); i < biasAt( lm ); ++i )
      p[ i ] = ( real )( keep * p[ i ] );
}

/* The loss of the window that starts at at, read after its warm-up. The
 * warm-up is made of the tokens right before the window, and a window near the
 * beginning of the text has fewer of them.
 */
static double windowLoss( const bn_lm_setup *setup, bn_lm_run *run, const real *p, const bn_token *ids, long at,
                          real *grad )
{
   int warm = IIF( setup->warm < 1, 0, IIF( at < setup->warm, ( int ) at, setup->warm ) );

   return bn_lm_loss_warm( run, p, ids + at - warm, warm, setup->L, grad );
}

void bn_lm_trainer_batch( bn_lm_trainer *trainer, bn_lm_batch_fn fn, void *cargo )
{
   trainer->batchFn = fn;
   trainer->batchCargo = cargo;
   if( trainer->batchAt == NULL )
      trainer->batchAt = bn_alloc( ( size_t ) trainer->setup.batch, sizeof( long ) );
}

void bn_lm_trainer_update( bn_lm_trainer *trainer, bn_lm_update_fn fn, void *cargo )
{
   trainer->updateFn = fn;
   trainer->updateCargo = cargo;
}

double bn_lm_trainer_step( bn_lm_trainer *trainer, real *p, const bn_token *ids, long count,
                           bn_rng *rng )
{
   const bn_lm_setup *setup = &trainer->setup;
   int64_t            np = trainer->np;
   long               starts = count - setup->L;   /* a window has L + 1 tokens */
   double             done = IIF( trainer->step < setup->steps, ( double ) trainer->step / setup->steps, 1 );
   double             loss = 0;

   if( starts < 1 )
      return -1;

   /* The windows are drawn in the same order as below, so the text read by
    * batchFn is the same as on the processor.
    */
   if( trainer->batchFn )
   {
      for( int i = 0; i < setup->batch; ++i )
         trainer->batchAt[ i ] = ( long )( ( bn_rng_uniform( rng ) + 1 ) / 2 * starts );
      loss = trainer->batchFn( trainer->batchCargo, p, ids, trainer->batchAt, setup->batch, setup->L,
                               trainer->grad );
   }
   else
   {
#ifdef _OPENMP
      /* The windows are drawn in the same order as without OpenMP and each one
       * has its own buffer for the gradient.
       */
      for( int i = 0; i < setup->batch; ++i )
         trainer->at[ i ] = ( long )( ( bn_rng_uniform( rng ) + 1 ) / 2 * starts );

      #pragma omp parallel for schedule( dynamic, 1 ) num_threads( trainer->threads )
      for( int i = 0; i < setup->batch; ++i )
      {
         real      *g = trainer->grads + ( size_t ) i * ( size_t ) np;
         bn_lm_run *run = trainer->runs[ omp_get_thread_num() ];

         memset( g, 0, sizeof( real ) * ( size_t ) np );
         if( setup->drop > 0 )
            bn_lm_run_drop( run, setup->drop, bn_lm_drop_seed( trainer->step, trainer->at[ i ], i ) );
         trainer->losses[ i ] = windowLoss( setup, run, p, ids, trainer->at[ i ], g );
      }

      for( int i = 0; i < setup->batch; ++i )
         loss += trainer->losses[ i ];

      /* The gradients are always added from the first window to the last. */
      #pragma omp parallel for schedule( static ) num_threads( trainer->threads )
      for( int64_t j = 0; j < np; ++j )
      {
         real sum = 0;

         for( int i = 0; i < setup->batch; ++i )
            sum += trainer->grads[ ( size_t ) i * ( size_t ) np + ( size_t ) j ];
         trainer->grad[ j ] = sum;
      }
#else
      memset( trainer->grad, 0, sizeof( real ) * ( size_t ) np );

      for( int i = 0; i < setup->batch; ++i )
      {
         long at = ( long )( ( bn_rng_uniform( rng ) + 1 ) / 2 * starts );

         if( setup->drop > 0 )
            bn_lm_run_drop( trainer->run, setup->drop, bn_lm_drop_seed( trainer->step, at, i ) );
         loss += windowLoss( setup, trainer->run, p, ids, at, trainer->grad );
      }
#endif
   }

   /* With bn_lm_trainer_update the gradient has stayed with batchFn and the
    * rest of the step is done there, with the same rate and the same last
    * step as below.
    */
   if( trainer->batchFn && trainer->updateFn )
   {
      ++trainer->step;
      trainer->updateFn( trainer->updateCargo, p, trainer->adam, setup->lr * ( 1 - 0.9 * done ),
                         trainer->step >= setup->steps );

      return loss / setup->batch / log( 2.0 );
   }

   for( int64_t i = 0; i < np; ++i )
      trainer->grad[ i ] /= setup->batch;

   if( setup->clip > 0 )
      bn_clamp_norm( trainer->grad, np, bn_norm( trainer->grad, np, 2 ), ( real ) setup->clip );

   /* With the decay only on the matrices they are multiplied here, in the same
    * way as bn_adam_step multiplies all parameters, and Adam gets no decay.
    */
   if( setup->decay > 0 && setup->matrices )
   {
      double rate = setup->lr * ( 1 - 0.9 * done );

      decayMatrices( trainer->lm, p, 1 - rate * setup->decay );
      bn_adam_step( trainer->adam, p, trainer->grad, rate, 0 );
   }
   else
      bn_adam_step( trainer->adam, p, trainer->grad, setup->lr * ( 1 - 0.9 * done ), setup->decay );
   ++trainer->step;

   /* During training the limit in L2 is kept with the power method, which gives
    * an estimate of the norm from below. A finished model has to keep the limit
    * for certain, so from the last step on the norm is computed exactly.
    */
   if( trainer->step >= setup->steps )
      bn_lm_clamp_exact( trainer->lm, p );
   else
      bn_lm_clamp( trainer->lm, p );

   return loss / setup->batch / log( 2.0 );
}

long bn_lm_trainer_done( const bn_lm_trainer *trainer )
{
   return trainer->step;
}

/* 1 when the number of parameters does not fit in int32, so the files of the
 * model are written with the number 3.
 */
static int isWide( const bn_lm *lm )
{
   return bn_lm_size( lm ) > INT32_MAX;
}

/* The description of a model in a file is HEAD_COUNT numbers int32 and the
 * limit. One of the numbers is the number of parameters. In a file with the
 * number 3 a zero stands in its place and the number follows the limit in
 * int64.
 *
 * The eighth number is lnorm + 4 ( layers - 1 ) + 16384 tied, and 32768 more
 * with several layers. A model with one layer and its own output table has the
 * same file as before they were added, and a program from before them refuses
 * a model that has any of them instead of reading it wrongly. The numbers 2,
 * 256 to 8192 and 65536 marked options that were removed, and so did several
 * layers without 32768, and a file with any of them is refused.
 *
 * The first number is the size of a parameter in the file in bytes: that of
 * the type real, and in a packed file 1 or 2.
 */
static int writeHead( FILE *out, const bn_lm *lm, int bytes )
{
   int64_t count = bn_lm_size( lm );
   int     wide = isWide( lm );
   int32_t head[ HEAD_COUNT ] = { bytes, lm->V, lm->D, lm->H, lm->memory, lm->groups, lm->head,
                                  lm->lnorm + 4 * ( layersOf( lm ) - 1 ) + 16384 * IIF( lm->tied, 1, 0 ) +
                                  IIF( layersOf( lm ) > 1, SEVERAL, 0 ),
                                  ( int32_t ) IIF( wide, 0, count ),
                                  lm->reach };

   return fwrite( head, sizeof( int32_t ), HEAD_COUNT, out ) == HEAD_COUNT &&
          fwrite( &lm->limit, sizeof( double ), 1, out ) == 1 &&
          ( !wide || fwrite( &count, sizeof( int64_t ), 1, out ) == 1 );
}

/* The number of parameters, as in bn_lm_size, but computed from the sizes
 * alone and not from the places in the buffer. With sizes up to MAX_SIDE it
 * cannot overflow.
 */
static int64_t countOf( const bn_lm *lm )
{
   bn_rnn  net = stateNet( lm );
   bn_rnn  upper = upperNet( lm );
   int64_t V = lm->V;
   int64_t head = lm->head;
   int64_t count = bn_rnn_count( &net ) + V * lm->D + V;

   if( head > 0 )
      count += head * lm->H + head + IIF( lm->tied, 0, V * head );
   else
      count += V * lm->H;

   return count + IIF( lm->lnorm, 2 * head, 0 ) + ( layersOf( lm ) - 1 ) * bn_rnn_count( &upper ) +
          ( int64_t )( layersOf( lm ) - 1 ) * 2 * lm->H;
}

/* The result is 1 when the description was read, the type real is the same and
 * the sizes give the saved number of parameters. A file can come from anywhere,
 * so the number is computed in two ways, from the sizes alone and from the
 * places in the buffer, and both have to give the saved one.
 *
 * With wide = 1 the file has the number 3 and the number of parameters is read
 * in int64. It has to be above the limit of int32 there, so a model has only
 * one kind of file.
 *
 * With packed given the file is a packed one, and the size of a rounded
 * number, 1 or 2 bytes, is left there.
 */
static int readHead( FILE *in, bn_lm *lm, int wide, int *packed )
{
   int32_t head[ HEAD_COUNT ];
   double  limit;
   int64_t count;

   /* H has to be divisible by the number of groups, which is checked before
    * countOf divides it. The norm before O needs a middle layer.
    */
   if( fread( head, sizeof( int32_t ), HEAD_COUNT, in ) != HEAD_COUNT ||
       fread( &limit, sizeof( double ), 1, in ) != 1 ||
       ( packed == NULL && head[ 0 ] != bn_real_size() ) ||
       ( packed != NULL && head[ 0 ] != 1 && head[ 0 ] != 2 ) ||
       head[ 1 ] < 1 || head[ 1 ] > BN_TOK_MAX_VOCAB || head[ 2 ] < 1 || head[ 3 ] < 1 ||
       head[ 5 ] < 1 || head[ 3 ] % head[ 5 ] != 0 || head[ 6 ] < 0 ||
       head[ 7 ] < 0 || head[ 7 ] >= 2 * SEVERAL || ( head[ 7 ] & REMOVED ) ||
       ( ( head[ 7 ] & 252 ) != 0 ) != ( ( head[ 7 ] & SEVERAL ) != 0 ) ||
       ( ( head[ 7 ] & ( 1 + 16384 ) ) && head[ 6 ] < 1 ) ||
       ( ( head[ 7 ] & 16384 ) && head[ 6 ] != head[ 2 ] ) || head[ 9 ] < 0 ||
       head[ 2 ] > MAX_SIDE || head[ 3 ] > MAX_SIDE || head[ 6 ] > MAX_SIDE || head[ 9 ] > MAX_SIDE )
      return 0;

   lm->V      = head[ 1 ];
   lm->D      = head[ 2 ];
   lm->H      = head[ 3 ];
   lm->limit  = limit;
   lm->memory = head[ 4 ];
   lm->groups = head[ 5 ];
   lm->head   = head[ 6 ];
   lm->lnorm  = head[ 7 ] & 1;
   lm->layers = ( ( head[ 7 ] & 255 ) >> 2 ) + 1;
   lm->tied   = ( head[ 7 ] >> 14 ) & 1;
   lm->reach  = head[ 9 ];
   if( packed )
      *packed = head[ 0 ];

   count = head[ 8 ];
   if( wide && ( head[ 8 ] != 0 || fread( &count, sizeof( int64_t ), 1, in ) != 1 || count <= INT32_MAX ) )
      return 0;

   return count == countOf( lm ) && count == bn_lm_size( lm );
}

static int sameModel( const bn_lm *a, const bn_lm *b )
{
   return a->V == b->V && a->D == b->D && a->H == b->H && a->limit == b->limit && a->memory == b->memory &&
          a->groups == b->groups && a->head == b->head && a->lnorm == b->lnorm &&
          a->reach == b->reach && layersOf( a ) == layersOf( b ) && IIF( a->tied, 1, 0 ) == IIF( b->tied, 1, 0 );
}


int bn_lm_trainer_save( const bn_lm_trainer *trainer, const real *p, const bn_rng *rng, long id, long count,
                        const char *file )
{
   const bn_lm_setup *setup = &trainer->setup;
   size_t             np = ( size_t ) trainer->np;
   int64_t            whole[ STATE_WHOLE ] = { id, count, trainer->step, trainer->adam->t, setup->steps };
   int32_t            window[ 2 ] = { setup->L, setup->batch };
   double             rate[ 2 ] = { setup->lr, setup->clip };
   uint64_t           random = rng->state;
   const char        *head = IIF( isWide( trainer->lm ), STATE_WIDE, STATE_HEAD );
   char              *temp;
   FILE              *out = bn_temp_open( file, &temp );
   int                ok;

   if( out == NULL )
      return 0;

   ok = fwrite( head, 1, sizeof( STATE_HEAD ) - 1, out ) == sizeof( STATE_HEAD ) - 1 &&
        writeHead( out, trainer->lm, bn_real_size() ) &&
        fwrite( whole, sizeof( int64_t ), STATE_WHOLE, out ) == STATE_WHOLE &&
        fwrite( window, sizeof( int32_t ), 2, out ) == 2 &&
        fwrite( rate, sizeof( double ), 2, out ) == 2 &&
        fwrite( &random, sizeof( uint64_t ), 1, out ) == 1 &&
        fwrite( p, sizeof( real ), np, out ) == np &&
        fwrite( trainer->adam->m, sizeof( real ), np, out ) == np &&
        fwrite( trainer->adam->v, sizeof( real ), np, out ) == np;

   return bn_temp_close( out, file, temp, ok );
}

int bn_lm_trainer_load( bn_lm_trainer *trainer, real *p, bn_rng *rng, long id, long count, const char *file )
{
   const bn_lm_setup *setup = &trainer->setup;
   size_t             np = ( size_t ) trainer->np;
   FILE              *in = fopen( file, "rb" );
   char               name[ sizeof( STATE_HEAD ) ] = { 0 };
   bn_lm              saved;
   int64_t            whole[ STATE_WHOLE ];
   int32_t            window[ 2 ];
   double             rate[ 2 ];
   uint64_t           random;
   real              *data = NULL;
   int                result = -1;

   if( in == NULL )
      return 0;

   /* Everything is first read to a buffer, because a file cut in the middle
    * must not leave weights without the state of Adam.
    */
   if( fread( name, 1, sizeof( STATE_HEAD ) - 1, in ) == sizeof( STATE_HEAD ) - 1 &&
       ( strcmp( name, STATE_HEAD ) == 0 || strcmp( name, STATE_WIDE ) == 0 ) &&
       readHead( in, &saved, strcmp( name, STATE_WIDE ) == 0, NULL ) && sameModel( &saved, trainer->lm ) &&
       fread( whole, sizeof( int64_t ), STATE_WHOLE, in ) == STATE_WHOLE &&
       fread( window, sizeof( int32_t ), 2, in ) == 2 &&
       fread( rate, sizeof( double ), 2, in ) == 2 &&
       fread( &random, sizeof( uint64_t ), 1, in ) == 1 &&
       whole[ 0 ] == id && whole[ 1 ] == count &&
       whole[ 2 ] >= 0 && whole[ 2 ] <= whole[ 4 ] && whole[ 3 ] == whole[ 2 ] &&
       whole[ 4 ] == setup->steps && window[ 0 ] == setup->L && window[ 1 ] == setup->batch &&
       rate[ 0 ] == setup->lr && rate[ 1 ] == setup->clip &&
       ( data = malloc( sizeof( real ) * 3 * np ) ) != NULL &&
       fread( data, sizeof( real ), 3 * np, in ) == 3 * np )
   {
      memcpy( p, data, sizeof( real ) * np );
      memcpy( trainer->adam->m, data + np, sizeof( real ) * np );
      memcpy( trainer->adam->v, data + 2 * np, sizeof( real ) * np );
      trainer->adam->t = ( long ) whole[ 3 ];
      trainer->step = ( long ) whole[ 2 ];
      rng->state = random;
      result = 1;
   }

   free( data );
   fclose( in );

   return result;
}

int bn_lm_save( const bn_lm *lm, const real *p, const char *file )
{
   size_t      np = ( size_t ) bn_lm_size( lm );
   const char *head = IIF( isWide( lm ), FILE_WIDE, FILE_HEAD );
   char       *temp;
   FILE       *out = bn_temp_open( file, &temp );
   int         ok;

   if( out == NULL )
      return 0;

   ok = fwrite( head, 1, sizeof( FILE_HEAD ) - 1, out ) == sizeof( FILE_HEAD ) - 1 &&
        writeHead( out, lm, bn_real_size() ) &&
        fwrite( p, sizeof( real ), np, out ) == np;

   return bn_temp_close( out, file, temp, ok );
}

/* A packed file keeps the parameters in parts, in the order of the buffer.
 * A part is a row of a matrix, a block W_j or a vector of biases or of a norm.
 */
#define PART_PLAIN   0   /* biases and norms: kept as float32 */
#define PART_ROW     1   /* a row of a matrix: a scale in float32 and whole numbers */
#define PART_BLOCK   2   /* a block W_j: the same, and the scale keeps its norm under the limit */

typedef struct
{
   const bn_lm *lm;
   FILE        *file;
   int          bytes;     /* of a whole number in the file, 1 or 2 */
   int          ok;
   const real  *from;      /* in saving, the parameters */
   real        *to;        /* in loading, the parameters */
   void        *raw;       /* the numbers of one part as they lie in the file */
   size_t       room;      /* numbers of float32 that fit in raw */
   real        *block;     /* in saving, a block W_j as bn_lm_load will give it, m x m */
   int64_t      written;   /* bytes written */
   int          shrunk;    /* blocks W_j whose scale was lowered to keep the limit */
   bn_lm_small *small;     /* in bn_lm_small_load, the model being read */
} packRun;

typedef void ( *partFn )( packRun *run, size_t at, size_t count, int kind );

/* The parts of one network of the state, whose parameters start at the place
 * at: the blocks W_j, the rows of the weights between the groups, the rows of
 * U, b, the rows of V and c. The row of a neuron of group blk has m weights for
 * every earlier group it reads, as reads in src/recurrent.c. The result is the
 * place after the network.
 */
static size_t netParts( const bn_rnn *net, size_t at, partFn part, packRun *run )
{
   size_t m = ( size_t )( net->H / net->groups );

   for( int j = 0; j < net->groups; ++j, at += m * m )
      part( run, at, m * m, PART_BLOCK );
   for( int i = 0; i < net->H; ++i )
   {
      int    blk = i / ( int ) m;
      size_t far = ( size_t ) IIF( net->reach > 0 && net->reach < blk, net->reach, blk ) * m;

      part( run, at, far, PART_ROW );
      at += far;
   }
   for( int i = 0; i < net->H; ++i, at += ( size_t ) net->X )
      part( run, at, ( size_t ) net->X, PART_ROW );
   part( run, at, ( size_t ) net->H, PART_PLAIN );
   at += ( size_t ) net->H;
   for( int j = 0; j < net->groups; ++j, at += ( size_t ) net->X )
      part( run, at, ( size_t ) net->X, PART_ROW );
   part( run, at, ( size_t ) net->groups, PART_PLAIN );

   return at + ( size_t ) net->groups;
}

/* All parts of a model, in the order of the buffer of the parameters. The
 * result is the place after the last one, which has to be bn_lm_size.
 */
static size_t parts( const bn_lm *lm, partFn part, packRun *run )
{
   bn_rnn net = stateNet( lm );
   bn_rnn upper = upperNet( lm );
   size_t H = lm->H;
   size_t head = lm->head;
   int    layers = layersOf( lm );
   size_t at = netParts( &net, 0, part, run );

   for( int v = 0; v < lm->V; ++v, at += ( size_t ) lm->D )
      part( run, at, ( size_t ) lm->D, PART_ROW );
   if( head > 0 )
   {
      for( size_t i = 0; i < head; ++i, at += H )
         part( run, at, H, PART_ROW );
      part( run, at, head, PART_PLAIN );
      at += head;
   }
   if( !lm->tied )
   {
      for( int v = 0; v < lm->V; ++v, at += outWidth( lm ) )
         part( run, at, outWidth( lm ), PART_ROW );
   }
   part( run, at, ( size_t ) lm->V, PART_PLAIN );
   at += ( size_t ) lm->V;
   if( lm->lnorm )
   {
      part( run, at, 2 * head, PART_PLAIN );
      at += 2 * head;
   }
   for( int k = 1; k < layers; ++k )
      at = netParts( &upper, at, part, run );
   if( layers > 1 )
   {
      part( run, at, ( size_t )( layers - 1 ) * 2 * H, PART_PLAIN );
      at += ( size_t )( layers - 1 ) * 2 * H;
   }

   return at;
}

/* Room in run->raw for count numbers of one part. */
static int rawRoom( packRun *run, size_t count )
{
   if( count > run->room )
   {
      void *more = realloc( run->raw, count * sizeof( float ) );

      if( more == NULL )
         return 0;
      run->raw = more;
      run->room = count;
   }

   return 1;
}

/* The whole number i of the part in run->raw. */
static int rounded( const packRun *run, size_t i )
{
   if( run->bytes == 1 )
      return ( ( const int8_t * ) run->raw )[ i ];

   return ( ( const int16_t * ) run->raw )[ i ];
}

/* A weight as it is read from a packed file. Saving computes the norm of a
 * block from the same numbers.
 */
static real unpacked( float scale, int whole )
{
   return ( real )( ( double ) scale * whole );
}

/* Writes one part. The scale of a row is the largest |weight| divided by 127
 * or 32767, and a weight becomes the nearest whole number of scales. The
 * rounding can lift the norm of a block W_j above the limit, and then its
 * scale is lowered until the norm of the block that will be read is under it,
 * so a packed model keeps the contraction.
 */
static void packPart( packRun *run, size_t at, size_t count, int kind )
{
   const real *w = run->from + at;
   int         most = IIF( run->bytes == 1, 127, 32767 );
   double      top = 0;
   float       scale;

   if( count == 0 || !run->ok )
      return;
   if( !rawRoom( run, count ) )
   {
      run->ok = 0;
      return;
   }
   for( size_t i = 0; i < count; ++i )
   {
      double size = fabs( ( double ) w[ i ] );

      if( !( size <= FLT_MAX ) )   /* not a number, or too large for a file */
      {
         run->ok = 0;
         return;
      }
      if( size > top )
         top = size;
   }

   if( kind == PART_PLAIN )
   {
      float *numbers = run->raw;

      for( size_t i = 0; i < count; ++i )
         numbers[ i ] = ( float ) w[ i ];
      run->ok = fwrite( numbers, sizeof( float ), count, run->file ) == count;
      run->written += ( int64_t )( count * sizeof( float ) );
      return;
   }

   scale = ( float )( top / most );
   for( size_t i = 0; i < count; ++i )
   {
      long whole = IIF( scale > 0, lround( ( double ) w[ i ] / scale ), 0 );

      whole = IIF( whole > most, most, IIF( whole < -most, -most, whole ) );
      if( run->bytes == 1 )
         ( ( int8_t * ) run->raw )[ i ] = ( int8_t ) whole;
      else
         ( ( int16_t * ) run->raw )[ i ] = ( int16_t ) whole;
   }

   if( kind == PART_BLOCK && run->lm->limit > 0 )
   {
      int m = run->lm->H / run->lm->groups;

      for( int tries = 0; run->ok; ++tries )
      {
         double size;

         for( size_t i = 0; i < count; ++i )
            run->block[ i ] = unpacked( scale, rounded( run, i ) );
         size = bn_opnorm_l2( run->block, m, m );
         if( size <= run->lm->limit )
            break;

         /* A little below the limit, so that the rounding of the scale and
          * a library built with another type real do not lift it back.
          */
         run->shrunk += tries == 0;
         run->ok = tries < 64;
         scale = ( float )( ( double ) scale * run->lm->limit / size * ( 1 - 1e-6 ) );
      }
   }

   run->ok = run->ok && fwrite( &scale, sizeof( float ), 1, run->file ) == 1 &&
             fwrite( run->raw, ( size_t ) run->bytes, count, run->file ) == count;
   run->written += ( int64_t )( sizeof( float ) + count * ( size_t ) run->bytes );
}

/* Reads one part. */
static void unpackPart( packRun *run, size_t at, size_t count, int kind )
{
   real *w = run->to + at;
   float scale;

   if( count == 0 || !run->ok )
      return;
   if( !rawRoom( run, count ) )
   {
      run->ok = 0;
      return;
   }

   if( kind == PART_PLAIN )
   {
      const float *numbers = run->raw;

      run->ok = fread( run->raw, sizeof( float ), count, run->file ) == count;
      for( size_t i = 0; run->ok && i < count; ++i )
         w[ i ] = ( real ) numbers[ i ];
      return;
   }

   /* A file can come from anywhere, so a scale that is not a number is refused. */
   run->ok = fread( &scale, sizeof( float ), 1, run->file ) == 1 && fabs( ( double ) scale ) <= FLT_MAX &&
             fread( run->raw, ( size_t ) run->bytes, count, run->file ) == count;
   for( size_t i = 0; run->ok && i < count; ++i )
      w[ i ] = unpacked( scale, rounded( run, i ) );
}

int64_t bn_lm_save_packed( const bn_lm *lm, const real *p, int bits, const char *file, int *shrunk )
{
   int         wide = isWide( lm );
   const char *head = IIF( wide, PACK_WIDE, PACK_HEAD );
   int         m = lm->H / lm->groups;
   packRun     run = { 0 };
   char       *temp;
   FILE       *out;

   if( shrunk )
      *shrunk = 0;
   if( bits != 8 && bits != 16 )
      return 0;
   out = bn_temp_open( file, &temp );
   if( out == NULL )
      return 0;

   run.lm = lm;
   run.file = out;
   run.bytes = bits / 8;
   run.from = p;
   run.block = bn_alloc( ( size_t ) m * m, sizeof( real ) );
   run.ok = fwrite( head, 1, sizeof( PACK_HEAD ) - 1, out ) == sizeof( PACK_HEAD ) - 1 &&
            writeHead( out, lm, run.bytes );
   run.written = ( int64_t )( sizeof( PACK_HEAD ) - 1 + HEAD_COUNT * sizeof( int32_t ) + sizeof( double ) +
                              IIF( wide, sizeof( int64_t ), 0 ) );
   if( parts( lm, packPart, &run ) != ( size_t ) bn_lm_size( lm ) )
      run.ok = 0;
   free( run.raw );
   free( run.block );
   if( shrunk )
      *shrunk = run.shrunk;

   return IIF( bn_temp_close( out, file, temp, run.ok ), run.written, 0 );
}

/* ---------------------------------------------------------------------------------------------
   A packed model kept packed in memory
   --------------------------------------------------------------------------------------------- */

/* A part of the parameters as it lies in a packed file, see parts. */
typedef struct
{
   size_t at;       /* the place of its first parameter in the buffer of a model */
   size_t count;
   size_t plain;    /* with PART_PLAIN, the place of its numbers in plain */
   float  scale;    /* otherwise the scale of its whole numbers */
   int    kind;
} smallPart;

struct bn_lm_small
{
   bn_lm      lm;
   int        bytes;      /* of a whole number, 1 or 2 */
   size_t     np;
   void      *q;          /* the whole numbers, in the places of the buffer of a model, np x bytes */
   smallPart *part;       /* the parts, by their places */
   size_t     parts;
   float     *plain;      /* the biases and the norms */
   size_t     plains;
   /* The state of the text read so far and the buffers of one step. */
   real      *now;        /* layers x H */
   real      *next;       /* layers x H */
   real      *sumNow;     /* the sum of the layers of now, H */
   real      *fedNow;     /* the input of a layer above the first, H */
   real      *x;          /* the numbers of the token, D */
   real      *z;          /* the middle layer of the readout, head */
   real      *u;          /* after its norm, head */
   real      *w;          /* the weights of a norm, the larger of H and head */
   real      *b;          /* and its biases */
   real      *logits;     /* V */
};

/* The part that holds the parameter at the place i. */
static const smallPart *partOf( const bn_lm_small *s, size_t i )
{
   size_t low = 0, high = s->parts;   /* the part is in low .. high - 1 */

   while( high - low > 1 )
   {
      size_t mid = low + ( high - low ) / 2;

      if( s->part[ mid ].at <= i )
         low = mid;
      else
         high = mid;
   }

   return s->part + low;
}

/* The whole number at the place i. */
static int wholeAt( const bn_lm_small *s, size_t i )
{
   if( s->bytes == 1 )
      return ( ( const int8_t * ) s->q )[ i ];

   return ( ( const int16_t * ) s->q )[ i ];
}

/* The parameter at the place i, as bn_lm_load gives it. */
static double smallValue( const bn_lm_small *s, size_t i )
{
   const smallPart *pt = partOf( s, i );

   if( pt->kind == PART_PLAIN )
      return s->plain[ pt->plain + ( i - pt->at ) ];

   return ( double ) pt->scale * wholeAt( s, i );
}

/* The sum of the parameters at the places at .. at + count - 1 times
 * x[ 0..count-1 ]. They lie in one part, a row or a block, so the scale is
 * taken once.
 */
static double smallDot( const bn_lm_small *s, size_t at, size_t count, const real *x )
{
   const smallPart *pt;
   double           sum = 0;

   if( count == 0 )
      return 0;

   pt = partOf( s, at );
   if( pt->kind == PART_PLAIN )
   {
      const float *w = s->plain + pt->plain + ( at - pt->at );

      for( size_t j = 0; j < count; ++j )
         sum += ( double ) w[ j ] * x[ j ];
      return sum;
   }
   if( s->bytes == 1 )
   {
      const int8_t *w = ( const int8_t * ) s->q + at;

      for( size_t j = 0; j < count; ++j )
         sum += ( double ) w[ j ] * x[ j ];
   }
   else
   {
      const int16_t *w = ( const int16_t * ) s->q + at;

      for( size_t j = 0; j < count; ++j )
         sum += ( double ) w[ j ] * x[ j ];
   }

   return ( double ) pt->scale * sum;
}

/* The parts are first only counted. */
static void countPart( packRun *run, size_t at, size_t count, int kind )
{
   ( void ) at;
   if( count == 0 )
      return;
   run->small->parts++;
   if( kind == PART_PLAIN )
      run->small->plains += count;
}

/* Then read. The whole numbers go straight to their places. */
static void loadPart( packRun *run, size_t at, size_t count, int kind )
{
   bn_lm_small *s = run->small;
   smallPart   *pt;

   if( count == 0 || !run->ok )
      return;

   pt = s->part + s->parts++;
   pt->at = at;
   pt->count = count;
   pt->kind = kind;
   if( kind == PART_PLAIN )
   {
      pt->plain = s->plains;
      run->ok = fread( s->plain + s->plains, sizeof( float ), count, run->file ) == count;
      s->plains += count;
      return;
   }
   run->ok = fread( &pt->scale, sizeof( float ), 1, run->file ) == 1 && fabs( ( double ) pt->scale ) <= FLT_MAX &&
             fread( ( char * ) s->q + at * ( size_t ) s->bytes, ( size_t ) s->bytes, count, run->file ) == count;
}

void bn_lm_small_free( bn_lm_small *s )
{
   if( s == NULL )
      return;

   free( s->q );
   free( s->part );
   free( s->plain );
   free( s->now );
   free( s->next );
   free( s->sumNow );
   free( s->fedNow );
   free( s->x );
   free( s->z );
   free( s->u );
   free( s->w );
   free( s->b );
   free( s->logits );
   free( s );
}

bn_lm_small *bn_lm_small_load( const char *file, bn_lm *lm )
{
   FILE        *in = fopen( file, "rb" );
   char         name[ sizeof( PACK_HEAD ) ] = { 0 };
   bn_lm_small *s;
   packRun      run = { 0 };
   int          bytes = 0;
   size_t       H, wider;
   int          wide;

   if( in == NULL )
      return NULL;

   wide = 0;
   if( fread( name, 1, sizeof( PACK_HEAD ) - 1, in ) != sizeof( PACK_HEAD ) - 1 ||
       ( strcmp( name, PACK_HEAD ) != 0 && !( wide = strcmp( name, PACK_WIDE ) == 0 ) ) )
   {
      fclose( in );
      return NULL;
   }

   s = bn_alloc( 1, sizeof( bn_lm_small ) );
   if( !readHead( in, &s->lm, wide, &bytes ) )
   {
      fclose( in );
      free( s );
      return NULL;
   }

   s->bytes = bytes;
   s->np = ( size_t ) bn_lm_size( &s->lm );
   run.small = s;
   parts( &s->lm, countPart, &run );
   s->q = bn_alloc( s->np, ( size_t ) bytes );
   s->part = bn_alloc( s->parts, sizeof( smallPart ) );
   s->plain = bn_alloc( s->plains + 1, sizeof( float ) );
   s->parts = 0;
   s->plains = 0;
   run.file = in;
   run.ok = 1;
   run.ok = parts( &s->lm, loadPart, &run ) == s->np && run.ok;
   fclose( in );
   if( !run.ok )
   {
      bn_lm_small_free( s );
      return NULL;
   }

   /* The parameters point at s->lm, which stays in its place. */
   H = ( size_t ) s->lm.H;
   wider = IIF( ( size_t ) s->lm.head > H, ( size_t ) s->lm.head, H );
   s->now = bn_alloc( ( size_t ) layersOf( &s->lm ) * H, sizeof( real ) );
   s->next = bn_alloc( ( size_t ) layersOf( &s->lm ) * H, sizeof( real ) );
   s->sumNow = bn_alloc( H, sizeof( real ) );
   s->fedNow = bn_alloc( H, sizeof( real ) );
   s->x = bn_alloc( ( size_t ) s->lm.D, sizeof( real ) );
   s->z = bn_alloc( ( size_t ) s->lm.head + 1, sizeof( real ) );
   s->u = bn_alloc( ( size_t ) s->lm.head + 1, sizeof( real ) );
   s->w = bn_alloc( wider, sizeof( real ) );
   s->b = bn_alloc( wider, sizeof( real ) );
   s->logits = bn_alloc( ( size_t ) s->lm.V, sizeof( real ) );
   if( lm )
      *lm = s->lm;

   return s;
}

void bn_lm_small_model( const bn_lm_small *s, bn_lm *lm )
{
   *lm = s->lm;
}

int64_t bn_lm_small_bytes( const bn_lm_small *s )
{
   size_t H = ( size_t ) s->lm.H;
   size_t buffers = ( 2 * ( size_t ) layersOf( &s->lm ) + 2 ) * H + ( size_t ) s->lm.D + 2 * ( size_t ) s->lm.head +
                    2 * IIF( ( size_t ) s->lm.head > H, ( size_t ) s->lm.head, H ) + ( size_t ) s->lm.V;

   return ( int64_t )( sizeof( bn_lm_small ) + s->np * ( size_t ) s->bytes + s->parts * sizeof( smallPart ) +
                       s->plains * sizeof( float ) + buffers * sizeof( real ) );
}

void bn_lm_small_reset( bn_lm_small *s )
{
   memset( s->now, 0, sizeof( real ) * ( size_t ) layersOf( &s->lm ) * ( size_t ) s->lm.H );
   memset( s->sumNow, 0, sizeof( real ) * ( size_t ) s->lm.H );
}

/* One step of a network whose parameters start at the place base, as step in
 * src/recurrent.c: the state h becomes out, which is another buffer.
 */
static void smallStep( const bn_lm_small *s, const bn_rnn *net, size_t base, const real *x, const real *h, real *out )
{
   size_t m = ( size_t )( net->H / net->groups );
   size_t X = ( size_t ) net->X;
   size_t row = base + ( size_t ) bn_rnn_cross_at( net );     /* the row of the next neuron among C */
   size_t U = row + ( size_t ) bn_rnn_cross_size( net );
   size_t b = U + ( size_t ) net->H * X;
   size_t V = b + ( size_t ) net->H;
   size_t c = V + ( size_t ) net->groups * X;

   for( int n = 0; n < net->groups; ++n )
   {
      size_t far = ( size_t ) IIF( net->reach > 0 && net->reach < n, net->reach, n ) * m;
      double g = 1 / ( 1 + exp( -( smallValue( s, c + n ) + smallDot( s, V + n * X, X, x ) ) ) );

      for( size_t i = n * m; i < ( n + 1 ) * m; ++i )
      {
         double sum = smallValue( s, b + i ) + smallDot( s, base + i * m, m, h + n * m ) +
                      smallDot( s, row, far, h + n * m - far ) + smallDot( s, U + i * X, X, x );

         row += far;
         out[ i ] = ( real )( g * h[ i ] + ( 1 - g ) * tanh( sum ) );
      }
   }
}

/* The weights and the biases of a norm of n numbers at the place at. */
static void smallNorm( bn_lm_small *s, size_t at, int n )
{
   for( int i = 0; i < n; ++i )
   {
      s->w[ i ] = ( real ) smallValue( s, at + i );
      s->b[ i ] = ( real ) smallValue( s, at + n + i );
   }
}

/* Adds a token and leaves the scores of the next one in s->logits, as
 * feedScores does with the parameters of bn_lm_load.
 */
static void smallScores( bn_lm_small *s, int token )
{
   const bn_lm *lm = &s->lm;
   size_t       H = ( size_t ) lm->H;
   size_t       D = ( size_t ) lm->D;
   int          layers = layersOf( lm );
   bn_rnn       net = stateNet( lm );
   bn_rnn       upper = upperNet( lm );
   double       scale = tokenScale( lm );
   size_t       width = outWidth( lm );
   const real  *h;
   const real  *read;
   real        *swap;
   real         mean, rstd;

   for( size_t k = 0; k < D; ++k )
      s->x[ k ] = ( real )( scale * smallValue( s, tableAt( lm ) + ( size_t ) token * D + k ) );

   smallStep( s, &net, 0, s->x, s->now, s->next );
   if( layers > 1 )
   {
      memcpy( s->sumNow, s->next, sizeof( real ) * H );
      for( int k = 1; k < layers; ++k )
      {
         smallNorm( s, skipNormAt( lm, k ), lm->H );
         normForward( s->sumNow, s->w, s->b, lm->H, s->fedNow, &mean, &rstd );
         smallStep( s, &upper, upperAt( lm, k ), s->fedNow, s->now + k * H, s->next + k * H );
         for( size_t i = 0; i < H; ++i )
            s->sumNow[ i ] += s->next[ k * H + i ];
      }
   }
   swap = s->now;
   s->now = s->next;
   s->next = swap;
   h = IIF( layers > 1, s->sumNow, s->now );

   read = h;
   if( lm->head > 0 )
   {
      size_t A = hiddenAt( lm );
      size_t a = A + ( size_t ) lm->head * H;

      for( int i = 0; i < lm->head; ++i )
         s->z[ i ] = ( real ) tanh( ( double )( real ) smallDot( s, A + ( size_t ) i * H, H, h ) + smallValue( s, a + i ) );
      read = s->z;
      if( lm->lnorm )
      {
         smallNorm( s, normAt( lm ), lm->head );
         normForward( s->z, s->w, s->b, lm->head, s->u, &mean, &rstd );
         read = s->u;
      }
   }
   for( int j = 0; j < lm->V; ++j )
      s->logits[ j ] = ( real )( ( real ) smallDot( s, scoresAt( lm ) + ( size_t ) j * width, width, read ) +
                                 smallValue( s, biasAt( lm ) + j ) );
}

void bn_lm_small_feed( bn_lm_small *s, int token, real *prob )
{
   smallScores( s, token );
   softmax( s->logits, s->lm.V, 0, prob );
}

double bn_lm_small_bits( bn_lm_small *s, const bn_token *ids, long count )
{
   double nats = 0;

   if( count < 2 )
      return -1;

   bn_lm_small_reset( s );
   for( long t = 0; t + 1 < count; ++t )
   {
      smallScores( s, ids[ t ] );
      nats += softmax( s->logits, s->lm.V, ids[ t + 1 ], NULL );
   }

   return nats / log( 2.0 );
}

real *bn_lm_load( bn_lm *lm, const char *file )
{
   FILE *in = fopen( file, "rb" );
   char  name[ sizeof( FILE_HEAD ) ] = { 0 };
   bn_lm saved;
   real *p = NULL;

   if( in == NULL )
      return NULL;

   if( fread( name, 1, sizeof( FILE_HEAD ) - 1, in ) == sizeof( FILE_HEAD ) - 1 )
   {
      int packed = strcmp( name, PACK_HEAD ) == 0 || strcmp( name, PACK_WIDE ) == 0;
      int wide = strcmp( name, FILE_WIDE ) == 0 || strcmp( name, PACK_WIDE ) == 0;
      int bytes = 0;

      if( ( packed || wide || strcmp( name, FILE_HEAD ) == 0 ) &&
          readHead( in, &saved, wide, IIF( packed, &bytes, NULL ) ) )
      {
         size_t np = ( size_t ) bn_lm_size( &saved );
         int    ok;

         p = malloc( sizeof( real ) * np );
         if( p && packed )
         {
            packRun run = { 0 };

            run.lm = &saved;
            run.file = in;
            run.bytes = bytes;
            run.to = p;
            run.ok = 1;
            ok = parts( &saved, unpackPart, &run ) == np && run.ok;
            free( run.raw );
         }
         else
            ok = p && fread( p, sizeof( real ), np, in ) == np;
         if( !ok )
         {
            free( p );
            p = NULL;
         }
         if( p )
            *lm = saved;
      }
   }
   fclose( in );

   return p;
}
