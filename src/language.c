/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: language.c
 *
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

#define FILE_HEAD    "SPATIA-MODEL 2\n"
#define FILE_WIDE    "SPATIA-MODEL 3\n"
#define PACK_HEAD    "SPATIA-MODEL 4\n"
#define PACK_WIDE    "SPATIA-MODEL 5\n"
#define STATE_HEAD   "SPATIA-TRAINING 2\n"
#define STATE_WIDE   "SPATIA-TRAINING 3\n"
#define HEAD_COUNT   10
#define STATE_WHOLE  5
#define MAX_SIDE     ( 1 << 20 )
#define MAX_LAYERS   64
#define SEVERAL      32768
#define REMOVED      81666
#define NORM_EPS     1e-5
#define START_ROW    0.5
#define CACHE_PART   4096

struct bn_lm_run
{
   const bn_lm   *lm;
   int            maxL;
   bn_rnn         net;
   bn_rnn_run    *state;
   real          *x;
   real          *gx;
   real          *gh;
   real          *logits;
   real          *gl;
   real          *z;
   real          *gz;
   real          *now;
   real          *next;
   real          *gate;
   int            layers;
   bn_rnn         upper;
   bn_rnn_run   **above;
   real          *sum;
   real          *fed;
   real          *fedMean;
   real          *fedRstd;
   real          *gsum;
   real          *gfed;
   real          *sumNow;
   real          *fedNow;
   double         drop;
   uint64_t       dropSeed;
   int            dropping;
   real          *keepX;
   real          *keepZ;
   real          *zd;
   real          *u;
   real          *uMean;
   real          *uRstd;
   real          *gu;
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
   int          threads;
   bn_lm_run  **runs;
   real        *grads;
   long        *at;
   double      *losses;
   bn_lm_batch_fn batchFn;
   void          *batchCargo;
   long          *batchAt;
   bn_lm_update_fn updateFn;
   void           *updateCargo;
};

static bn_rnn stateNet( const bn_lm *lm )
{
   bn_rnn net = { lm->H, lm->D, lm->groups, lm->limit, lm->reach };

   return net;
}

// Return the place of the table of tokens
static size_t tableAt( const bn_lm *lm )
{
   bn_rnn net = stateNet( lm );

   return ( size_t ) bn_rnn_size( &net );
}

// Return the place of A and a of the middle layer of the readout
static size_t hiddenAt( const bn_lm *lm )
{
   return tableAt( lm ) + ( size_t ) lm->V * lm->D;
}

// Return the number of columns of O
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

// Return the place of the matrix read as O
static size_t scoresAt( const bn_lm *lm )
{
   return IIF( lm->tied, tableAt( lm ), outAt( lm ) );
}

// Return the factor of the numbers of a token: sqrt( D ) with a tied table, else 1
static double tokenScale( const bn_lm *lm )
{
   return IIF( lm->tied, sqrt( ( double ) lm->D ), 1 );
}

// Return the place of the weights and the biases of the norm before the scores
static size_t normAt( const bn_lm *lm )
{
   return biasAt( lm ) + ( size_t ) lm->V;
}

// Return the number of layers of a model
static int layersOf( const bn_lm *lm )
{
   return IIF( lm->layers > 1, lm->layers, 1 );
}

int bn_lm_layers( const bn_lm *lm )
{
   return layersOf( lm );
}

// Return the network of a layer above the first
static bn_rnn upperNet( const bn_lm *lm )
{
   bn_rnn net = { lm->H, lm->H, lm->groups, lm->limit, lm->reach };

   return net;
}

// Return the end of the parameters of a model with one layer
static size_t firstSize( const bn_lm *lm )
{
   return normAt( lm ) + IIF( lm->lnorm, 2 * ( size_t ) lm->head, 0 );
}

// Return the place of the network of layer k, counted from 0, for k above 0
static size_t upperAt( const bn_lm *lm, int k )
{
   bn_rnn net = upperNet( lm );

   return firstSize( lm ) + ( size_t )( k - 1 ) * ( size_t ) bn_rnn_size( &net );
}

// Return the place of the norm before the input of layer k
static size_t skipNormAt( const bn_lm *lm, int k )
{
   return upperAt( lm, layersOf( lm ) ) + ( size_t )( k - 1 ) * 2 * ( size_t ) lm->H;
}

// Set u = w ( x - m ) / s + b for n numbers, leave m in mean and 1 / s in rstd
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

// Go back through normForward: add to dw and db and set dx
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

// Compute the middle layer of the readout, z = tanh( A h + a )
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

// Multiply the scores of a model by a factor
int bn_lm_scale_scores( const bn_lm *lm, real *p, double factor )
{
   size_t from = IIF( lm->tied, biasAt( lm ), outAt( lm ) );
   size_t end = IIF( lm->tied, firstSize( lm ), biasAt( lm ) + ( size_t ) lm->V );

   if( lm->tied && !lm->lnorm )
      return 0;

   for( size_t i = from; i < end; ++i )
      p[ i ] = ( real )( p[ i ] * factor );

   return 1;
}

void bn_lm_init( const bn_lm *lm, bn_rng *rng, real *p )
{
   bn_rnn net  = stateNet( lm );
   size_t H    = lm->H;
   size_t m    = H / ( size_t ) lm->groups;
   size_t out  = outAt( lm );
   size_t bias = biasAt( lm );
   double byH  = 1 / sqrt( ( double ) lm->H );

   net.limit = 0;
   bn_rnn_init( &net, rng, lm->memory, p );
   for( size_t i = 0; i < H * m; ++i )
      p[ i ] = ( real )( START_ROW / ( double ) m * bn_rng_uniform( rng ) );
   {
      int64_t at   = bn_rnn_cross_at( &net );
      int64_t size = bn_rnn_cross_size( &net );

      for( int64_t i = 0; i < size; ++i )
         p[ at + i ] = 0;
   }

   for( size_t i = tableAt( lm ); i < hiddenAt( lm ); ++i )
      p[ i ] = ( real )( IIF( lm->tied, 1 / sqrt( ( double ) lm->D ), 1 ) * bn_rng_uniform( rng ) );
   for( size_t i = hiddenAt( lm ); i < out; ++i )
      p[ i ] = IIF( i < out - ( size_t ) lm->head, ( real )( byH * bn_rng_uniform( rng ) ), 0 );
   for( size_t i = out; i < bias; ++i )
      p[ i ] = ( real )( IIF( lm->head > 0, 1 / sqrt( ( double ) lm->head ), byH ) * bn_rng_uniform( rng ) );

   for( int j = 0; j < lm->V; ++j )
      p[ bias + j ] = 0;
   if( lm->lnorm )
   {
      for( int i = 0; i < lm->head; ++i )
      {
         p[ normAt( lm ) + i ] = 1;
         p[ normAt( lm ) + lm->head + i ] = 0;
      }
   }

   for( int k = 1; k < layersOf( lm ); ++k )
   {
      bn_rnn  upper = upperNet( lm );
      real   *q     = p + upperAt( lm, k );
      int64_t cross = bn_rnn_cross_at( &upper );
      int64_t crossSize = bn_rnn_cross_size( &upper );
      size_t  u = ( size_t )( cross + crossSize );
      size_t  v = u + H * H + H;
      size_t  c = v + ( size_t ) lm->groups * H;
      double  wider = 3.0 * ( double ) lm->H;
      double  less  = IIF( wider > lm->D, sqrt( ( double ) lm->D / wider ), 1 );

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

// Return the largest norm over the layers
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
   int    k = group / lm->groups;

   if( k < 1 )
      return bn_rnn_norm_group( &net, p, group, nt );

   return bn_rnn_norm_group( &upper, p + upperAt( lm, k ), group % lm->groups, nt );
}

// Tell whether the step of every layer is a contraction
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

   if( maxL < 1 || ( lm->lnorm && lm->head < 1 ) || ( lm->tied && lm->head != lm->D ) )
      return NULL;

   run       = bn_alloc( 1, sizeof( bn_lm_run ) );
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

// Return the part of the numbers to switch off, from 0 to 0.9
static double dropRate( double rate )
{
   return IIF( rate > 0, IIF( rate < 0.9, rate, 0.9 ), 0 );
}

void bn_lm_run_drop( bn_lm_run *run, double rate, uint64_t seed )
{
   run->drop = dropRate( rate );
   run->dropSeed = seed;
}

// Draw which numbers of the window stay
void bn_lm_keep( const bn_lm *lm, double rate, uint64_t seed, int L, real *keepX, real *keepZ )
{
   double drop = dropRate( rate );
   real   keep = ( real )( 1 / ( 1 - drop ) );
   size_t nx   = ( size_t ) L * lm->D;
   size_t nz   = ( size_t ) L * lm->head;
   bn_rng rng;

   bn_rng_seed( &rng, seed );
   for( size_t i = 0; i < nx; ++i )
      keepX[ i ] = IIF( ( bn_rng_uniform( &rng ) + 1 ) / 2 < drop, 0, keep );

   for( size_t i = 0; i < nz; ++i )
      keepZ[ i ] = IIF( ( bn_rng_uniform( &rng ) + 1 ) / 2 < drop, 0, keep );
}

// Return the run of layer k, counted from 0
static bn_rnn_run *layerRun( const bn_lm_run *run, int k )
{
   return IIF( k < 1, run->state, run->above[ k - 1 ] );
}

// Do one step of all layers for the numbers x[ D ] of a token
static void stepLayers( bn_lm_run *run, const real *p, const real *x )
{
   size_t H    = run->lm->H;
   real  *swap = run->now;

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

// Return the states read by the readout in a window, L + 1 of them
static const real *readStates( const bn_lm_run *run )
{
   if( run->layers > 1 )
      return run->sum + ( size_t )( run->layers - 1 ) * ( ( size_t ) run->maxL + 1 ) * run->lm->H;

   return run->state->h;
}

// Do the forward pass of the layers above the first
static void forwardSkip( bn_lm_run *run, const real *p, const real *h0, int L )
{
   const bn_lm *lm = run->lm;
   size_t       H = lm->H;
   size_t       kept = ( size_t ) run->maxL + 1;

   memcpy( run->sum, run->state->h, sizeof( real ) * ( size_t )( L + 1 ) * H );
   for( int k = 1; k < run->layers; ++k )
   {
      const real *below = run->sum + ( size_t )( k - 1 ) * kept * H;
      real       *here  = run->sum + ( size_t ) k * kept * H;
      real       *fed   = run->fed + ( size_t )( k - 1 ) * run->maxL * H;
      real       *mean  = run->fedMean + ( size_t )( k - 1 ) * run->maxL;
      real       *rstd  = run->fedRstd + ( size_t )( k - 1 ) * run->maxL;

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

// Go back through forwardSkip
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

// Compute scores[ L x V ] for the window ids[ 0..L-1 ]
static const real *forward( bn_lm_run *run, const real *p, const bn_token *ids, const real *h0, int L )
{
   const bn_lm *lm = run->lm;
   size_t       D  = lm->D;
   size_t       H  = lm->H;
   int          V  = lm->V;

   const real  *table = p + tableAt( lm );
   const real  *out   = p + scoresAt( lm );
   const real  *bias  = p + biasAt( lm );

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

   for( int t = 0; t < L; ++t )
   {
      real       *row = run->logits + ( size_t ) t * V;
      const real *h = readStates( run ) + ( t + 1 ) * H;

      if( lm->head > 0 )
      {
         real       *z = run->z + ( size_t ) t * lm->head;
         const real *read = z;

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

// Go back through forward, from dL/dscores in run->gl
static void backward( bn_lm_run *run, const real *p, const bn_token *ids, int L, real *grad )
{
   const bn_lm *lm = run->lm;
   size_t       D  = lm->D;
   size_t       H  = lm->H;
   int          V  = lm->V;

   const real  *out = p + scoresAt( lm );

   real        *dTable = grad + tableAt( lm );
   real        *dOut   = grad + scoresAt( lm );
   real        *dBias  = grad + biasAt( lm );
   real        *gh     = IIF( run->layers > 1, run->gsum, run->gh );

   for( int t = 0; t < L; ++t )
   {
      const real *g = run->gl + ( size_t ) t * V;
      const real *h = readStates( run ) + ( t + 1 ) * H;

      if( lm->head > 0 )
      {
         size_t      n  = lm->head;
         const real *A  = p + hiddenAt( lm );
         real       *dA = grad + hiddenAt( lm );
         real       *da = dA + n * H;

         const real *z  = run->z + ( size_t ) t * n;
         const real *keep = IIF( run->dropping, run->keepZ + ( size_t ) t * n, NULL );
         const real *read = z;

         real       *dz   = run->gz;

         if( keep )
         {
            for( size_t i = 0; i < n; ++i )
               run->zd[ i ] = z[ i ] * keep[ i ];
            read = run->zd;
         }

         {
            const real *seen = IIF( lm->lnorm, run->u + ( size_t ) t * n, read );

            for( int j = 0; j < V; ++j )
            {
               real *row = dOut + j * n;

               dBias[ j ] += g[ j ];
               for( size_t i = 0; i < n; ++i )
                  row[ i ] += g[ j ] * seen[ i ];
            }
         }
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

   if( run->layers > 1 )
      backwardSkip( run, p, L, grad );

   bn_rnn_backward( run->state, p, run->x, gh, grad, run->gx );
   if( lm->tied )
   {
      real scale = ( real ) tokenScale( lm );

      for( size_t i = 0; i < ( size_t ) L * D; ++i )
         run->gx[ i ] *= scale;
   }

   for( int t = 0; t < L; ++t )
   {
      real       *row = dTable + ids[ t ] * D;
      const real *g   = run->gx + t * D;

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

// Set prob[ V ] = softmax( row ) and return -ln prob[ target ]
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

// Return the loss of a window whose state starts from h0[ H ], or from zeros
static double lossFrom( bn_lm_run *run, const real *p, const bn_token *ids, const real *h0, int L, real *grad )
{
   int         V = run->lm->V;
   const real *logits;
   double      loss = 0;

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

// Read ids[ 0..n-1 ] from a zero state and leave the state in run->now
static void warmUp( bn_lm_run *run, const real *p, const bn_token *ids, int n )
{
   const bn_lm *lm    = run->lm;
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

// Return what the matrix of the scores reads in place t of the window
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

// Add a token to the text and return what the matrix of the scores reads
static const real *feedState( bn_lm_run *run, const real *p, int token )
{
   const bn_lm *lm = run->lm;
   const real  *h;

   stepLayers( run, p, p + tableAt( lm ) + ( size_t ) token * lm->D );
   h = IIF( run->layers > 1, run->sumNow, run->now );

   if( lm->head > 0 )
   {
      hidden( lm, p, h, run->z );
      if( lm->lnorm )
      {
         normForward( run->z, p + normAt( lm ), p + normAt( lm ) + lm->head, lm->head, run->u, run->uMean,
                      run->uRstd );
         return run->u;
      }
      return run->z;
   }

   return h;
}

// Add a token to the text and leave the scores of the next one in run->logits
static void feedScores( bn_lm_run *run, const real *p, int token )
{
   const bn_lm *lm = run->lm;
   int          V = lm->V;
   const real  *bias = p + biasAt( lm );
   const real  *read = feedState( run, p, token );

   bn_matvec( p + scoresAt( lm ), read, run->logits, V, ( int ) outWidth( lm ) );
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

struct bn_lm_cache
{
   size_t  W;
   int     V;
   size_t  size;
   double  theta;
   double  lambda;
   real   *keys;
   int    *next;
   size_t  first;
   size_t  count;
   real   *key;
   int     waits;
   double *dots;
};

bn_lm_cache *bn_lm_cache_new( const bn_lm *lm, int size, double theta, double lambda )
{
   bn_lm_cache *cache;

   if( size < 1 || !( theta >= 0 && theta <= DBL_MAX ) || !( lambda >= 0 && lambda < 1 ) )
      return NULL;

   cache = bn_alloc( 1, sizeof( bn_lm_cache ) );
   cache->W      = outWidth( lm );
   cache->V      = lm->V;
   cache->size   = ( size_t ) size;
   cache->theta  = theta;
   cache->lambda = lambda;
   cache->keys   = bn_alloc( cache->size * cache->W, sizeof( real ) );
   cache->next   = bn_alloc( cache->size, sizeof( int ) );
   cache->key    = bn_alloc( cache->W, sizeof( real ) );
   cache->dots   = bn_alloc( cache->size, sizeof( double ) );

   return cache;
}

void bn_lm_cache_clear( bn_lm_cache *cache )
{
   if( cache == NULL )
      return;

   cache->first = 0;
   cache->count = 0;
   cache->waits = 0;
}

void bn_lm_cache_free( bn_lm_cache *cache )
{
   if( cache == NULL )
      return;

   free( cache->keys );
   free( cache->next );
   free( cache->key );
   free( cache->dots );
   free( cache );
}

// Add the token that has come to the cache, as a pair with the place read last
static void cacheToken( bn_lm_cache *cache, int token )
{
   size_t at;

   if( cache == NULL || !cache->waits )
      return;

   if( cache->count < cache->size )
      at = cache->count++;
   else
   {
      at = cache->first;
      cache->first = ( cache->first + 1 ) % cache->size;
   }
   memcpy( cache->keys + at * cache->W, cache->key, sizeof( real ) * cache->W );
   cache->next[ at ] = token;
   cache->waits = 0;
}

// Keep key as the place that waits for the next token
static void cachePlaceRead( bn_lm_cache *cache, const real *key )
{
   if( cache == NULL )
      return;

   memcpy( cache->key, key, sizeof( real ) * cache->W );
   cache->waits = 1;
}

// Turn prob[ V ] of the model into the probabilities with the cache
static void cacheMix( bn_lm_cache *cache, real *prob )
{
   double most = 0;
   double all = 0;

   if( cache == NULL || !cache->waits || cache->count < 1 || cache->lambda <= 0 )
      return;

   for( size_t i = 0; i < cache->count; ++i )
   {
      double dot = bn_dot( cache->key, cache->keys + i * cache->W, ( int64_t ) cache->W );

      cache->dots[ i ] = dot;
      if( i == 0 || dot > most )
         most = dot;
   }

   for( size_t i = 0; i < cache->count; ++i )
   {
      cache->dots[ i ] = exp( cache->theta * ( cache->dots[ i ] - most ) );
      all += cache->dots[ i ];
   }

   for( int j = 0; j < cache->V; ++j )
      prob[ j ] = ( real )( ( 1 - cache->lambda ) * prob[ j ] );
   for( size_t i = 0; i < cache->count; ++i )
      prob[ cache->next[ i ] ] += ( real )( cache->lambda * cache->dots[ i ] / all );
}

// Add a token with a run or with a packed model and set prob
static void replyFeed( bn_lm_run *run, const real *p, bn_lm_small *small, int token, real *prob )
{
   if( small )
      bn_lm_small_feed( small, token, prob );
   else
      bn_lm_feed( run, p, token, prob );
}

static void smallState( bn_lm_small *s, int token );

static void replyPass( bn_lm_run *run, const real *p, bn_lm_small *small, int token )
{
   if( small )
      smallState( small, token );
   else
      feedState( run, p, token );
}

static const real *smallRead( const bn_lm_small *s );

static const real *replyRead( const bn_lm_run *run, const bn_lm_small *small )
{
   if( small )
      return smallRead( small );

   return bn_lm_read( run );
}

// Count a token that has come in seen[ V ], for the penalty
static void countToken( double *seen, int V, int token )
{
   if( seen == NULL )
      return;

   for( int j = 0; j < V; ++j )
      seen[ j ] *= BN_REPEAT_FADE;
   seen[ token ] += 1;
}

// Choose the token to write from prob[ V ] in the way given in style
static int chooseToken( const real *prob, int V, bn_lm_style *style, const double *seen, real *left )
{
   if( style == NULL )
      return bn_lm_sample( prob, V, 0, NULL );

   if( seen )
   {
      for( int j = 0; j < V; ++j )
         left[ j ] = ( real )( prob[ j ] * exp( -style->repeat * seen[ j ] ) );
      prob = left;
   }

   return bn_lm_sample( prob, V, style->temperature, &style->rng );
}

static char *reply( const bn_lm *lm, const real *p, bn_lm_run *run, bn_lm_small *small, real *prob, const bn_tok *tok,
                    const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo, bn_lm_cache *cache,
                    bn_lm_style *style, long *size )
{
   int     going = 1;
   int    *ids;
   size_t  count = 0;
   char   *out = bn_alloc( ( size_t ) IIF( most > 0, most, 0 ) * 64 + 1, 1 );
   long    used = 0;
   double *seen = NULL;
   real   *left = NULL;
   int     least = IIF( style, style->least, 0 );
   int     held  = 0;

   if( cache && ( cache->W != outWidth( lm ) || cache->V != lm->V ) )
      cache = NULL;

   if( style )
      style->token = -1;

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

   if( style == NULL || !style->carry )
   {
      if( small )
         bn_lm_small_reset( small );
      else
         bn_lm_reset( run );
   }

   if( cache )
      cache->waits = 0;

   if( style && style->repeat > 0 )
   {
      seen = bn_alloc( ( size_t ) lm->V, sizeof( double ) );
      left = bn_alloc( ( size_t ) lm->V, sizeof( real ) );
   }

   for( size_t i = 0; i < count && going; ++i )
   {
      cacheToken( cache, ids[ i ] );
      countToken( seen, lm->V, ids[ i ] );
      if( i + 1 < count )
         replyPass( run, p, small, ids[ i ] );
      else
         replyFeed( run, p, small, ids[ i ], prob );
      cachePlaceRead( cache, replyRead( run, small ) );
      going = piece == NULL || piece( cargo, "", 0 );
   }
   free( ids );

   for( int k = 0; k < most && going; ++k )
   {
      int    id;
      char   one[ 64 ];
      size_t n = 1;
      long   was = used;
      int    ended = 0;

      cacheMix( cache, prob );
      id = chooseToken( prob, lm->V, style, seen, left );
      if( style )
         style->token = id;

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
         {
            if( used > 0 && k < least )
               held = 1;
            else
               ended = used > 0;
         }
         else if( ( used > 0 && !held ) || one[ i ] != ' ' )
         {
            if( held )
               out[ used++ ] = '\n';
            held          = 0;
            out[ used++ ] = one[ i ];
         }
      }
      going = piece == NULL || piece( cargo, out + was, used - was );
      if( ended || !going )
         break;

      cacheToken( cache, id );
      countToken( seen, lm->V, id );
      replyFeed( run, p, small, id, prob );
      cachePlaceRead( cache, replyRead( run, small ) );
   }

   free( seen );
   free( left );
   out[ used ] = 0;
   *size = used;

   return out;
}

char *bn_lm_reply_pieces( const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                          const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo, long *size )
{
   return reply( lm, p, run, NULL, prob, tok, prompt, promptSize, most, piece, cargo, NULL, NULL, size );
}

char *bn_lm_small_reply_pieces( bn_lm_small *s, real *prob, const bn_tok *tok, const char *prompt, long promptSize,
                                int most, bn_lm_piece piece, void *cargo, long *size )
{
   bn_lm lm;

   bn_lm_small_model( s, &lm );

   return reply( &lm, NULL, NULL, s, prob, tok, prompt, promptSize, most, piece, cargo, NULL, NULL, size );
}

char *bn_lm_reply_cache( const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                         const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo,
                         bn_lm_cache *cache, long *size )
{
   return reply( lm, p, run, NULL, prob, tok, prompt, promptSize, most, piece, cargo, cache, NULL, size );
}

char *bn_lm_small_reply_cache( bn_lm_small *s, real *prob, const bn_tok *tok, const char *prompt, long promptSize,
                               int most, bn_lm_piece piece, void *cargo, bn_lm_cache *cache, long *size )
{
   bn_lm lm;

   bn_lm_small_model( s, &lm );

   return reply( &lm, NULL, NULL, s, prob, tok, prompt, promptSize, most, piece, cargo, cache, NULL, size );
}

char *bn_lm_reply_style( const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                         const char *prompt, long promptSize, int most, bn_lm_piece piece, void *cargo,
                         bn_lm_cache *cache, bn_lm_style *style, long *size )
{
   return reply( lm, p, run, NULL, prob, tok, prompt, promptSize, most, piece, cargo, cache, style, size );
}

char *bn_lm_small_reply_style( bn_lm_small *s, real *prob, const bn_tok *tok, const char *prompt, long promptSize,
                               int most, bn_lm_piece piece, void *cargo, bn_lm_cache *cache, bn_lm_style *style,
                               long *size )
{
   bn_lm lm;

   bn_lm_small_model( s, &lm );

   return reply( &lm, NULL, NULL, s, prob, tok, prompt, promptSize, most, piece, cargo, cache, style, size );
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

#ifdef _OPENMP
   {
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

   for( long t = 0; t + 1 < count; ++t )
   {
      feedScores( run, p, ids[ t ] );
      nats += softmax( run->logits, lm->V, ids[ t + 1 ], NULL );
   }

   bn_lm_run_free( run );

   return nats / log( 2.0 );
}

// Compute the bits of one place of the text for every theta and lambda of the cache
static void cachePlace( const real *keys, const bn_token *next, size_t W, size_t first, size_t e, double nat,
                        const double *theta, int thetas, const double *lambda, int lambdas, double *dots, double *out )
{
   const real *key = keys + e * W;
   size_t      pairs = e - first;
   int         target = next[ e ];
   double      most = 0;

   for( size_t i = 0; i < pairs; ++i )
   {
      double dot = bn_dot( key, keys + ( first + i ) * W, ( int64_t ) W );

      dots[ i ] = dot;
      if( i == 0 || dot > most )
         most = dot;
   }

   for( int a = 0; a < thetas; ++a )
   {
      double all = 0;
      double hit = 0;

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

         if( pairs < 1 || lambda[ b ] <= 0 )
            *one = nat;
         else
         {
            double prob = ( 1 - lambda[ b ] ) * exp( -nat ) + lambda[ b ] * hit / all;

            *one = IIF( prob > 0, -log( prob ), nat - log( 1 - lambda[ b ] ) );
         }
      }
   }
}

// Return the number of the thread inside a loop of OpenMP, and 0 without it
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
   long        places = count - 1;
   int         carried = L < 1;
   int         window;
   size_t      part;
   size_t      kept;
   size_t      have = 0;
   size_t      results;
   int         threads = 1;
   int         readers;
   bn_lm_run **runs;
   real       *keys;
   bn_token   *next;
   double     *nats;
   double     *sums;
   double     *dots;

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

#ifdef _OPENMP
      #pragma omp parallel for schedule( dynamic, 64 ) num_threads( threads )
#endif
      for( long j = 0; j < n; ++j )
      {
         size_t e = have + ( size_t ) j;

         cachePlace( keys, next, W, IIF( e > kept, e - kept, 0 ), e, nats[ j ], theta, thetas, lambda, lambdas,
                     dots + ( size_t ) threadNow() * kept, sums + ( size_t ) j * results );
      }

      for( long j = 0; j < n; ++j )
      {
         for( size_t i = 0; i < results; ++i )
            bits[ i ] += sums[ ( size_t ) j * results + i ];
      }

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

   seen = bn_alloc( BN_TOK_MAX_VOCAB, sizeof( long ) );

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

// Return the dropout seed of one window of a step
uint64_t bn_lm_drop_seed( long step, long at, int i )
{
   return ( ( uint64_t ) step + 1 ) * 0x9E3779B97F4A7C15ULL ^ ( ( uint64_t ) at + 1 ) * 0xBF58476D1CE4E5B9ULL ^
          ( ( uint64_t ) i + 1 ) * 0x94D049BB133111EBULL;
}

// Multiply the matrices of a model by keep, which is the weight decay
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

// Return the loss of the window that starts at at, read after its warm-up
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
   long               starts = count - setup->L;
   double             done = IIF( trainer->step < setup->steps, ( double ) trainer->step / setup->steps, 1 );
   double             rate = setup->lr * ( 1 - 0.9 * done );
   double             loss = 0;

   if( starts < 1 )
      return -1;

   if( trainer->step < setup->rise )
      rate *= ( double )( trainer->step + 1 ) / setup->rise;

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

   if( trainer->batchFn && trainer->updateFn )
   {
      ++trainer->step;
      trainer->updateFn( trainer->updateCargo, p, trainer->adam, rate, trainer->step >= setup->steps );

      return loss / setup->batch / log( 2.0 );
   }

   for( int64_t i = 0; i < np; ++i )
      trainer->grad[ i ] /= setup->batch;

   if( setup->clip > 0 )
      bn_clamp_norm( trainer->grad, np, bn_norm( trainer->grad, np, 2 ), ( real ) setup->clip );

   if( setup->decay > 0 && setup->matrices )
   {
      decayMatrices( trainer->lm, p, 1 - rate * setup->decay );
      bn_adam_step( trainer->adam, p, trainer->grad, rate, 0 );
   }
   else
      bn_adam_step( trainer->adam, p, trainer->grad, rate, setup->decay );
   ++trainer->step;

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

// Return 1 when the number of parameters does not fit in int32
static int isWide( const bn_lm *lm )
{
   return bn_lm_size( lm ) > INT32_MAX;
}

// Write the description of a model to a file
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

// Return the number of parameters computed from the sizes alone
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

// Read the description of a model from a file, return 1 when it is right
static int readHead( FILE *in, bn_lm *lm, int wide, int *packed )
{
   int32_t head[ HEAD_COUNT ];
   double  limit;
   int64_t count;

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

#define PART_PLAIN   0
#define PART_ROW     1
#define PART_BLOCK   2

typedef struct
{
   const bn_lm *lm;
   FILE        *file;
   int          bytes;
   int          ok;
   const real  *from;
   real        *to;
   void        *raw;
   size_t       room;
   real        *block;
   int64_t      written;
   int          shrunk;
   bn_lm_small *small;
} packRun;

typedef void ( *partFn )( packRun *run, size_t at, size_t count, int kind );

// Call part for every part of one network whose parameters start at at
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

// Call part for every part of a model, in the order of the parameters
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

// Add up the bytes that one part takes in a packed file
static void sizePart( packRun *run, size_t at, size_t count, int kind )
{
   ( void ) at;
   if( kind == PART_PLAIN )
      run->written += ( int64_t )( count * sizeof( float ) );
   else if( count > 0 )
      run->written += ( int64_t )( sizeof( float ) + count * ( size_t ) run->bytes );
}

// Return the number of bytes left in a file, or -1 when it cannot be told
static int64_t bytesLeft( FILE *in )
{
#ifdef _WIN32
   int64_t at  = _ftelli64( in );
   int64_t end = IIF( at >= 0 && _fseeki64( in, 0, SEEK_END ) == 0, _ftelli64( in ), -1 );

   return IIF( at >= 0 && end >= at && _fseeki64( in, at, SEEK_SET ) == 0, end - at, -1 );
#else
   long at = ftell( in );
   long end = IIF( at >= 0 && fseek( in, 0, SEEK_END ) == 0, ftell( in ), -1 );

   return IIF( at >= 0 && end >= at && fseek( in, at, SEEK_SET ) == 0, end - at, -1 );
#endif
}

// Return 1 when the file holds exactly the bytes of the parameters
static int rightLength( FILE *in, const bn_lm *lm, int packed )
{
   int64_t left = bytesLeft( in );
   packRun run = { 0 };

   run.bytes = packed;
   if( packed )
      parts( lm, sizePart, &run );
   else
      run.written = bn_lm_size( lm ) * bn_real_size();

   return left < 0 || left == run.written;
}

// Make room in run->raw for count numbers of one part
static int rawRoom( packRun *run, size_t count )
{
   if( count > run->room )
   {
      void *more = realloc( run->raw, count * sizeof( float ) );

      if( more == NULL )
         return 0;
      run->raw  = more;
      run->room = count;
   }

   return 1;
}

// Return 1 when at x there is an ordinary number, not an infinity or a NaN
static int isNumber( const void *x, size_t size )
{
   uint32_t narrow;
   uint64_t wide;

   if( size == sizeof( narrow ) )
   {
      memcpy( &narrow, x, sizeof( narrow ) );
      return ( narrow >> 23 & 255 ) != 255;
   }
   memcpy( &wide, x, sizeof( wide ) );

   return ( wide >> 52 & 2047 ) != 2047;
}

// Return the whole number i of the part in run->raw
static int rounded( const packRun *run, size_t i )
{
   if( run->bytes == 1 )
      return ( ( const int8_t * ) run->raw )[ i ];

   return ( ( const int16_t * ) run->raw )[ i ];
}

// Return a weight as it is read from a packed file
static real unpacked( float scale, int whole )
{
   return ( real )( ( double ) scale * whole );
}

// Write one part to a packed file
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

      if( !isNumber( w + i, sizeof( real ) ) || size > FLT_MAX )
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

         run->shrunk += tries == 0;
         run->ok = tries < 64;
         scale = ( float )( ( double ) scale * run->lm->limit / size * ( 1 - 1e-6 ) );
      }
   }

   run->ok = run->ok && fwrite( &scale, sizeof( float ), 1, run->file ) == 1 &&
             fwrite( run->raw, ( size_t ) run->bytes, count, run->file ) == count;
   run->written += ( int64_t )( sizeof( float ) + count * ( size_t ) run->bytes );
}

// Read one part from a packed file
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

   run->ok = fread( &scale, sizeof( float ), 1, run->file ) == 1 && isNumber( &scale, sizeof( float ) ) &&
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

typedef struct
{
   size_t at;
   size_t count;
   size_t plain;
   float  scale;
   int    kind;
} smallPart;

struct bn_lm_small
{
   bn_lm      lm;
   int        bytes;
   size_t     np;
   void      *q;
   smallPart *part;
   size_t     parts;
   float     *plain;
   size_t     plains;
   real      *now;
   real      *next;
   real      *sumNow;
   real      *fedNow;
   real      *x;
   real      *z;
   real      *u;
   real      *w;
   real      *b;
   real      *logits;
};

// Return the part that holds the parameter at the place i
static const smallPart *partOf( const bn_lm_small *s, size_t i )
{
   size_t low = 0, high = s->parts;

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

// Return the whole number at the place i
static int wholeAt( const bn_lm_small *s, size_t i )
{
   if( s->bytes == 1 )
      return ( ( const int8_t * ) s->q )[ i ];

   return ( ( const int16_t * ) s->q )[ i ];
}

// Return the parameter at the place i, as bn_lm_load gives it
static double smallValue( const bn_lm_small *s, size_t i )
{
   const smallPart *pt = partOf( s, i );

   if( pt->kind == PART_PLAIN )
      return s->plain[ pt->plain + ( i - pt->at ) ];

   return ( double ) pt->scale * wholeAt( s, i );
}

// Make bn_dot for weights of another type than real
#define SMALL_DOT( name, type )                                                             \
static double name( const type *w, const real *x, size_t count )                            \
{                                                                                           \
   double s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;                   \
   size_t j  = 0;                                                                           \
                                                                                            \
   for( ; j + BN_DOT_PARTS <= count; j += BN_DOT_PARTS )                                    \
   {                                                                                        \
      s0 += ( double ) w[ j     ] * x[ j     ];                                             \
      s1 += ( double ) w[ j + 1 ] * x[ j + 1 ];                                             \
      s2 += ( double ) w[ j + 2 ] * x[ j + 2 ];                                             \
      s3 += ( double ) w[ j + 3 ] * x[ j + 3 ];                                             \
      s4 += ( double ) w[ j + 4 ] * x[ j + 4 ];                                             \
      s5 += ( double ) w[ j + 5 ] * x[ j + 5 ];                                             \
      s6 += ( double ) w[ j + 6 ] * x[ j + 6 ];                                             \
      s7 += ( double ) w[ j + 7 ] * x[ j + 7 ];                                             \
   }                                                                                        \
   for( ; j < count; ++j )                                                                  \
      s0 += ( double ) w[ j ] * x[ j ];                                                     \
                                                                                            \
   return ( ( s0 + s1 ) + ( s2 + s3 ) ) + ( ( s4 + s5 ) + ( s6 + s7 ) );                    \
}

SMALL_DOT( dotPlain, float )
SMALL_DOT( dotBytes, int8_t )
SMALL_DOT( dotWords, int16_t )

// Return the sum of the parameters at .. at + count - 1 times x[ 0..count-1 ]
static double smallDot( const bn_lm_small *s, size_t at, size_t count, const real *x )
{
   const smallPart *pt;

   if( count == 0 )
      return 0;

   pt = partOf( s, at );
   if( pt->kind == PART_PLAIN )
      return dotPlain( s->plain + pt->plain + ( at - pt->at ), x, count );

   if( s->bytes == 1 )
      return ( double ) pt->scale * dotBytes( ( const int8_t * ) s->q + at, x, count );

   return ( double ) pt->scale * dotWords( ( const int16_t * ) s->q + at, x, count );
}

// Count one part of a model kept packed
static void countPart( packRun *run, size_t at, size_t count, int kind )
{
   ( void ) at;
   if( count == 0 )
      return;

   run->small->parts++;
   if( kind == PART_PLAIN )
      run->small->plains += count;
}

// Read one part of a model kept packed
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
   run->ok = fread( &pt->scale, sizeof( float ), 1, run->file ) == 1 && isNumber( &pt->scale, sizeof( float ) ) &&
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

// Allocate memory for a model kept packed, filled with zeros
static void *smallRoom( size_t count, size_t size, int *ok )
{
   void *memory = calloc( count, size );

   if( memory == NULL )
      *ok = 0;

   return memory;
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

   run.ok = 1;
   s = smallRoom( 1, sizeof( bn_lm_small ), &run.ok );
   if( !run.ok || !readHead( in, &s->lm, wide, &bytes ) || !rightLength( in, &s->lm, bytes ) )
   {
      fclose( in );
      free( s );
      return NULL;
   }

   s->bytes = bytes;
   s->np = ( size_t ) bn_lm_size( &s->lm );
   run.small = s;
   parts( &s->lm, countPart, &run );
   
   s->q      = smallRoom( s->np, ( size_t ) bytes, &run.ok );
   s->part   = smallRoom( s->parts, sizeof( smallPart ), &run.ok );
   s->plain  = smallRoom( s->plains + 1, sizeof( float ), &run.ok );
   s->parts  = 0;
   s->plains = 0;
   run.file  = in;
   run.ok    = parts( &s->lm, loadPart, &run ) == s->np && run.ok;
   fclose( in );

   H         = ( size_t ) s->lm.H;
   wider     = IIF( ( size_t ) s->lm.head > H, ( size_t ) s->lm.head, H );
   s->now    = smallRoom( ( size_t ) layersOf( &s->lm ) * H, sizeof( real ), &run.ok );
   s->next   = smallRoom( ( size_t ) layersOf( &s->lm ) * H, sizeof( real ), &run.ok );
   s->sumNow = smallRoom( H, sizeof( real ), &run.ok );
   s->fedNow = smallRoom( H, sizeof( real ), &run.ok );

   s->x = smallRoom( ( size_t ) s->lm.D, sizeof( real ), &run.ok );
   s->z = smallRoom( ( size_t ) s->lm.head + 1, sizeof( real ), &run.ok );
   s->u = smallRoom( ( size_t ) s->lm.head + 1, sizeof( real ), &run.ok );
   s->w = smallRoom( wider, sizeof( real ), &run.ok );
   s->b = smallRoom( wider, sizeof( real ), &run.ok );
   s->logits = smallRoom( ( size_t ) s->lm.V, sizeof( real ), &run.ok );
   if( !run.ok )
   {
      bn_lm_small_free( s );
      return NULL;
   }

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

// Do one step of a network of a packed model: the state h becomes out
static void smallStep( const bn_lm_small *s, const bn_rnn *net, size_t base, const real *x, const real *h, real *out )
{
   size_t m = ( size_t )( net->H / net->groups );
   size_t X = ( size_t ) net->X;
   size_t row = base + ( size_t ) bn_rnn_cross_at( net );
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

// Copy the weights and the biases of a norm of n numbers from the place at
static void smallNorm( bn_lm_small *s, size_t at, int n )
{
   for( int i = 0; i < n; ++i )
   {
      s->w[ i ] = ( real ) smallValue( s, at + i );
      s->b[ i ] = ( real ) smallValue( s, at + n + i );
   }
}

// Add a token to the text of a packed model, as feedState
static void smallState( bn_lm_small *s, int token )
{
   const bn_lm *lm = &s->lm;
   size_t       H = ( size_t ) lm->H;
   size_t       D = ( size_t ) lm->D;
   int          layers = layersOf( lm );
   bn_rnn       net = stateNet( lm );
   bn_rnn       upper = upperNet( lm );
   double       scale = tokenScale( lm );
   const real  *h;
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

   if( lm->head > 0 )
   {
      size_t A = hiddenAt( lm );
      size_t a = A + ( size_t ) lm->head * H;

      for( int i = 0; i < lm->head; ++i )
         s->z[ i ] = ( real ) tanh( ( double )( real ) smallDot( s, A + ( size_t ) i * H, H, h ) + smallValue( s, a + i ) );
      if( lm->lnorm )
      {
         smallNorm( s, normAt( lm ), lm->head );
         normForward( s->z, s->w, s->b, lm->head, s->u, &mean, &rstd );
      }
   }
}

// Add a token and leave the scores of the next one in s->logits
static void smallScores( bn_lm_small *s, int token )
{
   const bn_lm *lm = &s->lm;
   size_t       width = outWidth( lm );
   const real  *read;

   smallState( s, token );
   read = smallRead( s );
   for( int j = 0; j < lm->V; ++j )
      s->logits[ j ] = ( real )( ( real ) smallDot( s, scoresAt( lm ) + ( size_t ) j * width, width, read ) +
                                 smallValue( s, biasAt( lm ) + j ) );
}

void bn_lm_small_feed( bn_lm_small *s, int token, real *prob )
{
   smallScores( s, token );
   softmax( s->logits, s->lm.V, 0, prob );
}

// Return what the matrix of the scores of a packed model reads now
static const real *smallRead( const bn_lm_small *s )
{
   const bn_lm *lm = &s->lm;

   if( lm->head > 0 )
      return IIF( lm->lnorm, s->u, s->z );

   return IIF( layersOf( lm ) > 1, s->sumNow, s->now );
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
          readHead( in, &saved, wide, IIF( packed, &bytes, NULL ) ) && rightLength( in, &saved, bytes ) )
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
