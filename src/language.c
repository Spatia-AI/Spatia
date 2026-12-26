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
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define FILE_HEAD    "SPATIA-MODEL 2\n"
#define STATE_HEAD   "SPATIA-TRAINING 2\n"
#define HEAD_COUNT   10    /* numbers int32 in the description of a model */
#define STATE_WHOLE  5
#define MAX_SIDE     ( 1 << 20 )   /* the largest D, H, head and reach accepted from a file */
#define NORM_EPS     1e-5   /* added to the variance in the norm before the output table */
#define START_ROW    0.5   /* the largest sum of |weights| in a row and in a column of W at the start */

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
   real          *now;         /* the state after the last token in bn_lm_feed, H */
   real          *next;        /* H */
   real          *gate;        /* H */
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
   int          np;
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
   return outAt( lm ) + ( size_t ) lm->V * outWidth( lm );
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

int bn_lm_size( const bn_lm *lm )
{
   return ( int )( biasAt( lm ) + lm->V + IIF( lm->lnorm, 2 * ( size_t ) lm->head, 0 ) );
}

/* O and o lie one after the other, so one loop multiplies both. */
void bn_lm_scale_scores( const bn_lm *lm, real *p, double factor )
{
   size_t end = biasAt( lm ) + ( size_t ) lm->V;

   for( size_t i = outAt( lm ); i < end; ++i )
      p[ i ] = ( real )( p[ i ] * factor );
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
   for( int i = 0; i < bn_rnn_cross_size( &net ); ++i )
      p[ bn_rnn_cross_at( &net ) + i ] = 0;

   for( size_t i = tableAt( lm ); i < hiddenAt( lm ); ++i )
      p[ i ] = ( real ) bn_rng_uniform( rng );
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

   bn_lm_clamp( lm, p );
}

void bn_lm_clamp( const bn_lm *lm, real *p )
{
   bn_rnn net = stateNet( lm );

   bn_rnn_clamp( &net, p );
}

void bn_lm_clamp_exact( const bn_lm *lm, real *p )
{
   bn_rnn net = stateNet( lm );

   bn_rnn_clamp_exact( &net, p );
}

double bn_lm_norm( const bn_lm *lm, const real *p )
{
   bn_rnn net = stateNet( lm );

   return bn_rnn_norm( &net, p );
}

double bn_lm_norm_of( const bn_lm *lm, const real *p, int nt )
{
   bn_rnn net = stateNet( lm );

   return bn_rnn_norm_of( &net, p, nt );
}

double bn_lm_norm_group( const bn_lm *lm, const real *p, int group, int nt )
{
   bn_rnn net = stateNet( lm );

   return bn_rnn_norm_group( &net, p, group, nt );
}

int bn_lm_contracts( const bn_lm *lm, const real *p )
{
   bn_rnn net = stateNet( lm );

   return bn_rnn_contracts( &net, p );
}

bn_lm_run *bn_lm_run_new( const bn_lm *lm, int maxL )
{
   bn_lm_run *run;
   size_t     n = maxL;

   if( maxL < 1 || ( lm->lnorm && lm->head < 1 ) )   /* the norm needs a middle layer */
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
   run->now    = bn_alloc( ( size_t ) lm->H, sizeof( real ) );
   run->next   = bn_alloc( ( size_t ) lm->H, sizeof( real ) );
   run->gate   = bn_alloc( ( size_t ) lm->H, sizeof( real ) );

   return run;
}

void bn_lm_run_free( bn_lm_run *run )
{
   if( run )
   {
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

void bn_lm_run_drop( bn_lm_run *run, double rate, uint64_t seed )
{
   run->drop = IIF( rate > 0, IIF( rate < 0.9, rate, 0.9 ), 0 );
   run->dropSeed = seed;
}

/* Draws which numbers of the window stay. The ones that stay are multiplied by
 * 1 / ( 1 - drop ), so the mean does not change.
 */
static void fillKeep( bn_lm_run *run, int L )
{
   const bn_lm *lm = run->lm;
   real         keep = ( real )( 1 / ( 1 - run->drop ) );
   size_t       nx = ( size_t ) L * lm->D;
   size_t       nz = ( size_t ) L * lm->head;
   bn_rng       rng;

   bn_rng_seed( &rng, run->dropSeed );
   for( size_t i = 0; i < nx; ++i )
      run->keepX[ i ] = IIF( ( bn_rng_uniform( &rng ) + 1 ) / 2 < run->drop, 0, keep );
   for( size_t i = 0; i < nz; ++i )
      run->keepZ[ i ] = IIF( ( bn_rng_uniform( &rng ) + 1 ) / 2 < run->drop, 0, keep );
}

/* The scores[ L x V ] for the window ids[ 0..L-1 ]. */
static const real *forward( bn_lm_run *run, const real *p, const bn_token *ids, int L )
{
   const bn_lm *lm = run->lm;
   size_t       D = lm->D;
   size_t       H = lm->H;
   int          V = lm->V;
   const real  *table = p + tableAt( lm );
   const real  *out = p + outAt( lm );
   const real  *bias = p + biasAt( lm );

   for( int t = 0; t < L; ++t )
      memcpy( run->x + t * D, table + ids[ t ] * D, sizeof( real ) * D );

   if( run->dropping )
   {
      for( size_t i = 0; i < ( size_t ) L * D; ++i )
         run->x[ i ] *= run->keepX[ i ];
   }

   bn_rnn_forward( run->state, p, run->x, L );

   /* The state after token t scores token t + 1. */
   for( int t = 0; t < L; ++t )
   {
      real       *row = run->logits + ( size_t ) t * V;
      const real *h = run->state->h + ( t + 1 ) * H;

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
   const real  *out = p + outAt( lm );
   real        *dTable = grad + tableAt( lm );
   real        *dOut = grad + outAt( lm );
   real        *dBias = grad + biasAt( lm );

   for( int t = 0; t < L; ++t )
   {
      const real *g = run->gl + ( size_t ) t * V;
      const real *h = run->state->h + ( t + 1 ) * H;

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
         {
            real *row = dA + i * H;

            dz[ i ] *= 1 - z[ i ] * z[ i ];
            da[ i ] += dz[ i ];
            for( size_t k = 0; k < H; ++k )
               row[ k ] += dz[ i ] * h[ k ];
         }
         bn_matvecT( A, dz, run->gh + t * H, lm->head, lm->H );
         continue;
      }

      for( int j = 0; j < V; ++j )
      {
         real *row = dOut + j * H;

         dBias[ j ] += g[ j ];
         for( size_t i = 0; i < H; ++i )
            row[ i ] += g[ j ] * h[ i ];
      }
      bn_matvecT( out, g, run->gh + t * H, V, lm->H );
   }

   bn_rnn_backward( run->state, p, run->x, run->gh, grad, run->gx );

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

double bn_lm_loss( bn_lm_run *run, const real *p, const bn_token *ids, int L, real *grad )
{
   int         V = run->lm->V;
   const real *logits;
   double      loss = 0;

   /* Dropout works only here, so bn_lm_next and bn_lm_feed always use the whole
    * model.
    */
   run->dropping = run->drop > 0;
   if( run->dropping )
      fillKeep( run, L );
   logits = forward( run, p, ids, L );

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

void bn_lm_next( bn_lm_run *run, const real *p, const bn_token *ids, int L, real *prob )
{
   int         V = run->lm->V;
   const real *logits = forward( run, p, ids, L );

   softmax( logits + ( size_t )( L - 1 ) * V, V, 0, prob );
}

void bn_lm_reset( bn_lm_run *run )
{
   memset( run->now, 0, sizeof( real ) * ( size_t ) run->lm->H );
}

const real *bn_lm_gates( const bn_lm_run *run )
{
   return run->gate;
}

void bn_lm_feed( bn_lm_run *run, const real *p, int token, real *prob )
{
   const bn_lm *lm = run->lm;
   int          V = lm->V;
   const real  *bias = p + biasAt( lm );
   real        *swap = run->now;

   /* The same step as in bn_rnn_forward, but the state does not go back to
    * zero at the start of a window.
    */
   bn_rnn_step( &run->net, p, p + tableAt( lm ) + ( size_t ) token * lm->D, run->now, run->next, run->gate );
   run->now = run->next;
   run->next = swap;

   if( lm->head > 0 )
   {
      hidden( lm, p, run->now, run->z );
      if( lm->lnorm )
      {
         normForward( run->z, p + normAt( lm ), p + normAt( lm ) + lm->head, lm->head, run->u, run->uMean,
                      run->uRstd );
         bn_matvec( p + outAt( lm ), run->u, run->logits, V, lm->head );
      }
      else
         bn_matvec( p + outAt( lm ), run->z, run->logits, V, lm->head );
   }
   else
      bn_matvec( p + outAt( lm ), run->now, run->logits, V, lm->H );
   for( int j = 0; j < V; ++j )
      run->logits[ j ] += bias[ j ];

   softmax( run->logits, V, 0, prob );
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

char *bn_lm_reply_pieces( const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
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

   bn_lm_reset( run );
   for( size_t i = 0; i < count && going; ++i )
   {
      bn_lm_feed( run, p, ids[ i ], prob );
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

      bn_lm_feed( run, p, id, prob );
   }

   out[ used ] = 0;
   *size = used;

   return out;
}

double bn_lm_bits( const bn_lm *lm, const real *p, const bn_token *ids, long count, int L )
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
    * first one of the next.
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

         part[ k ] = n * bn_lm_loss( runs[ omp_get_thread_num() ], p, ids + from, n, NULL );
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

      nats += n * bn_lm_loss( run, p, ids + at, n, NULL );
      at += n;
   }

   bn_lm_run_free( run );
#endif

   return nats / log( 2.0 );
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
static uint64_t dropSeed( long step, long at, int i )
{
   return ( ( uint64_t ) step + 1 ) * 0x9E3779B97F4A7C15ULL ^ ( ( uint64_t ) at + 1 ) * 0xBF58476D1CE4E5B9ULL ^
          ( ( uint64_t ) i + 1 ) * 0x94D049BB133111EBULL;
}

void bn_lm_trainer_batch( bn_lm_trainer *trainer, bn_lm_batch_fn fn, void *cargo )
{
   trainer->batchFn = fn;
   trainer->batchCargo = cargo;
   if( trainer->batchAt == NULL )
      trainer->batchAt = bn_alloc( ( size_t ) trainer->setup.batch, sizeof( long ) );
}

double bn_lm_trainer_step( bn_lm_trainer *trainer, real *p, const bn_token *ids, long count,
                           bn_rng *rng )
{
   const bn_lm_setup *setup = &trainer->setup;
   int                np = trainer->np;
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
         real      *g = trainer->grads + ( size_t ) i * np;
         bn_lm_run *run = trainer->runs[ omp_get_thread_num() ];

         memset( g, 0, sizeof( real ) * np );
         if( setup->drop > 0 )
            bn_lm_run_drop( run, setup->drop, dropSeed( trainer->step, trainer->at[ i ], i ) );
         trainer->losses[ i ] = bn_lm_loss( run, p, ids + trainer->at[ i ], setup->L, g );
      }

      for( int i = 0; i < setup->batch; ++i )
         loss += trainer->losses[ i ];

      /* The gradients are always added from the first window to the last. */
      #pragma omp parallel for schedule( static ) num_threads( trainer->threads )
      for( int j = 0; j < np; ++j )
      {
         real sum = 0;

         for( int i = 0; i < setup->batch; ++i )
            sum += trainer->grads[ ( size_t ) i * np + j ];
         trainer->grad[ j ] = sum;
      }
#else
      memset( trainer->grad, 0, sizeof( real ) * np );

      for( int i = 0; i < setup->batch; ++i )
      {
         long at = ( long )( ( bn_rng_uniform( rng ) + 1 ) / 2 * starts );

         if( setup->drop > 0 )
            bn_lm_run_drop( trainer->run, setup->drop, dropSeed( trainer->step, at, i ) );
         loss += bn_lm_loss( trainer->run, p, ids + at, setup->L, trainer->grad );
      }
#endif
   }

   for( int i = 0; i < np; ++i )
      trainer->grad[ i ] /= setup->batch;

   if( setup->clip > 0 )
      bn_clamp_norm( trainer->grad, np, bn_norm( trainer->grad, np, 2 ), ( real ) setup->clip );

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

/* The description of a model in a file is HEAD_COUNT numbers int32 and the
 * limit.
 */
static int writeHead( FILE *out, const bn_lm *lm )
{
   int32_t head[ HEAD_COUNT ] = { bn_real_size(), lm->V, lm->D, lm->H, lm->memory, lm->groups, lm->head, lm->lnorm,
                                  bn_lm_size( lm ), lm->reach };

   return fwrite( head, sizeof( int32_t ), HEAD_COUNT, out ) == HEAD_COUNT &&
          fwrite( &lm->limit, sizeof( double ), 1, out ) == 1;
}

/* The number of parameters, as in bn_lm_size, but in int64_t. With sizes up to
 * MAX_SIDE it cannot overflow, so it tells whether the number fits in int.
 */
static int64_t countOf( const bn_lm *lm )
{
   bn_rnn  net = stateNet( lm );
   int64_t V = lm->V;
   int64_t head = lm->head;
   int64_t count = bn_rnn_count( &net ) + V * lm->D + V;

   if( head > 0 )
      count += head * lm->H + head + V * head;
   else
      count += V * lm->H;

   return count + IIF( lm->lnorm, 2 * head, 0 );
}

/* The result is 1 when the description was read, the type real is the same and
 * the sizes give the saved number of parameters. A file can come from anywhere,
 * so the number is first computed in int64_t. The saved number is int32, so
 * when both are the same, the number and all places in the buffer fit in int.
 */
static int readHead( FILE *in, bn_lm *lm )
{
   int32_t head[ HEAD_COUNT ];
   double  limit;

   /* H has to be divisible by the number of groups, which is checked before
    * countOf divides it. The norm before O needs a middle layer.
    */
   if( fread( head, sizeof( int32_t ), HEAD_COUNT, in ) != HEAD_COUNT ||
       fread( &limit, sizeof( double ), 1, in ) != 1 ||
       head[ 0 ] != bn_real_size() ||
       head[ 1 ] < 1 || head[ 1 ] > BN_TOK_MAX_VOCAB || head[ 2 ] < 1 || head[ 3 ] < 1 ||
       head[ 5 ] < 1 || head[ 3 ] % head[ 5 ] != 0 || head[ 6 ] < 0 ||
       ( head[ 7 ] != 0 && ( head[ 7 ] != 1 || head[ 6 ] < 1 ) ) || head[ 9 ] < 0 ||
       head[ 2 ] > MAX_SIDE || head[ 3 ] > MAX_SIDE || head[ 6 ] > MAX_SIDE || head[ 9 ] > MAX_SIDE )
      return 0;

   lm->V      = head[ 1 ];
   lm->D      = head[ 2 ];
   lm->H      = head[ 3 ];
   lm->limit  = limit;
   lm->memory = head[ 4 ];
   lm->groups = head[ 5 ];
   lm->head   = head[ 6 ];
   lm->lnorm  = head[ 7 ];
   lm->reach  = head[ 9 ];

   return head[ 8 ] == countOf( lm ) && head[ 8 ] == bn_lm_size( lm );
}

static int sameModel( const bn_lm *a, const bn_lm *b )
{
   return a->V == b->V && a->D == b->D && a->H == b->H && a->limit == b->limit && a->memory == b->memory &&
          a->groups == b->groups && a->head == b->head && a->lnorm == b->lnorm &&
          a->reach == b->reach;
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
   char              *temp;
   FILE              *out = bn_temp_open( file, &temp );
   int                ok;

   if( out == NULL )
      return 0;

   ok = fwrite( STATE_HEAD, 1, sizeof( STATE_HEAD ) - 1, out ) == sizeof( STATE_HEAD ) - 1 &&
        writeHead( out, trainer->lm ) &&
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
       strcmp( name, STATE_HEAD ) == 0 && readHead( in, &saved ) && sameModel( &saved, trainer->lm ) &&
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
   size_t np = ( size_t ) bn_lm_size( lm );
   char  *temp;
   FILE  *out = bn_temp_open( file, &temp );
   int    ok;

   if( out == NULL )
      return 0;

   ok = fwrite( FILE_HEAD, 1, sizeof( FILE_HEAD ) - 1, out ) == sizeof( FILE_HEAD ) - 1 &&
        writeHead( out, lm ) &&
        fwrite( p, sizeof( real ), np, out ) == np;

   return bn_temp_close( out, file, temp, ok );
}

real *bn_lm_load( bn_lm *lm, const char *file )
{
   FILE *in = fopen( file, "rb" );
   char  name[ sizeof( FILE_HEAD ) ] = { 0 };
   bn_lm saved;
   real *p = NULL;

   if( in == NULL )
      return NULL;

   if( fread( name, 1, sizeof( FILE_HEAD ) - 1, in ) == sizeof( FILE_HEAD ) - 1 &&
       strcmp( name, FILE_HEAD ) == 0 && readHead( in, &saved ) )
   {
      size_t np = ( size_t ) bn_lm_size( &saved );

      p = malloc( sizeof( real ) * np );
      if( p && fread( p, sizeof( real ), np, in ) != np )
      {
         free( p );
         p = NULL;
      }
      if( p )
         *lm = saved;
   }
   fclose( in );

   return p;
}
