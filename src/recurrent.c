/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: recurrent.c
 *
 */

#include "spatia.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define POWER_STEPS 100

// Return the number of neurons in one group
static int width( const bn_rnn *net )
{
   return net->H / net->groups;
}

// Return the place of the weights between the groups
int64_t bn_rnn_cross_at( const bn_rnn *net )
{
   return ( int64_t ) net->H * width( net );
}

// Return the number of earlier groups read by group blk
static int reads( const bn_rnn *net, int blk )
{
   return IIF( net->reach > 0 && net->reach < blk, net->reach, blk );
}

// Return the number of earlier groups read by the groups 0 .. blk - 1 together
static int64_t readsBefore( const bn_rnn *net, int64_t blk )
{
   int64_t r = net->reach;

   if( r <= 0 || blk <= r + 1 )
      return blk * ( blk - 1 ) / 2;

   return r * ( r + 1 ) / 2 + ( blk - r - 1 ) * r;
}

// Return the number of the weights between the groups
int64_t bn_rnn_cross_size( const bn_rnn *net )
{
   int64_t m = width( net );

   return m * m * readsBefore( net, net->groups );
}

// Return the start of the row of neuron i among the weights between the groups
static int64_t crossRow( const bn_rnn *net, int i )
{
   int64_t m = width( net );
   int64_t blk = i / m;

   return m * m * readsBefore( net, blk ) + ( i % m ) * reads( net, ( int ) blk ) * m;
}

// Return the place of U in the buffer of the parameters
static int64_t uAt( const bn_rnn *net )
{
   return bn_rnn_cross_at( net ) + bn_rnn_cross_size( net );
}

static int64_t bAt( const bn_rnn *net )
{
   return uAt( net ) + ( int64_t ) net->H * net->X;
}

static int64_t vAt( const bn_rnn *net )
{
   return bAt( net ) + net->H;
}

static int64_t cAt( const bn_rnn *net )
{
   return vAt( net ) + ( int64_t ) net->groups * net->X;
}

int64_t bn_rnn_size( const bn_rnn *net )
{
   return cAt( net ) + net->groups;
}

int64_t bn_rnn_count( const bn_rnn *net )
{
   int64_t H = net->H;
   int64_t X = net->X;
   int64_t m = width( net );

   return H * m + m * m * readsBefore( net, net->groups ) + H * X + H + net->groups * X + net->groups;
}

void bn_rnn_decay( const bn_rnn *net, real *p, double keep )
{
   int64_t b = bAt( net );
   int64_t V = vAt( net );
   int64_t c = cAt( net );

   for( int64_t i = 0; i < b; ++i )
      p[ i ] = ( real )( keep * p[ i ] );
   for( int64_t i = V; i < c; ++i )
      p[ i ] = ( real )( keep * p[ i ] );
}

void bn_rnn_init( const bn_rnn *net, bn_rng *rng, int L, real *p )
{
   int64_t size = bn_rnn_size( net );
   int64_t inner = uAt( net );

   for( int64_t i = 0; i < size; ++i )
      p[ i ] = ( real )( 0.3 * bn_rng_uniform( rng ) );

   for( int64_t i = 0; i < inner; ++i )
      p[ i ] /= 3;

   for( int i = 0; i < net->H; ++i )
      p[ bAt( net ) + i ] = 0;
   for( int i = 0; i < net->groups; ++i )
      p[ cAt( net ) + i ] = ( real )IIF( L > 2, log( L - 1.0 ), 0 );

   bn_rnn_clamp( net, p );
}

// Make every block W_j not larger than the limit
static void clampW( const bn_rnn *net, real *p, int exact )
{
   int   m = width( net );
   real *work;

   if( net->limit <= 0 )
      return;

   work = IIF( exact, NULL, bn_alloc( 3 * ( size_t ) m, sizeof( real ) ) );
   for( int j = 0; j < net->groups; ++j )
   {
      real  *block = p + ( size_t ) j * m * m;
      double size;

      if( exact )
         size = bn_opnorm_l2( block, m, m );
      else
         size = bn_opnorm( block, m, m, 2, POWER_STEPS, work, work + m, work + 2 * m );

      bn_clamp_norm( block, m * m, ( real ) size, ( real ) net->limit );
   }
   free( work );
}

void bn_rnn_clamp( const bn_rnn *net, real *p )
{
   clampW( net, p, 0 );
}

void bn_rnn_clamp_exact( const bn_rnn *net, real *p )
{
   clampW( net, p, 1 );
}

double bn_rnn_norm_group( const bn_rnn *net, const real *p, int group, int nt )
{
   int         m = width( net );
   const real *block = p + ( size_t ) group * m * m;

   if( nt == 2 )
      return bn_opnorm_l2( block, m, m );

   return bn_opnorm( block, m, m, IIF( nt == 1, 1, 0 ), 0, NULL, NULL, NULL );
}

// Return the largest of the norms of the blocks W_j
double bn_rnn_norm_of( const bn_rnn *net, const real *p, int nt )
{
   double most = bn_rnn_norm_group( net, p, 0, nt );

   for( int j = 1; j < net->groups; ++j )
   {
      double size = bn_rnn_norm_group( net, p, j, nt );

      if( size > most )
         most = size;
   }

   return most;
}

double bn_rnn_norm( const bn_rnn *net, const real *p )
{
   return bn_rnn_norm_of( net, p, 2 );
}

// Tell whether the norm of every block W_j is below 1
int bn_rnn_contracts( const bn_rnn *net, const real *p )
{
   return IIF( bn_rnn_norm_of( net, p, 0 ) < 1, 1, 0 ) + IIF( bn_rnn_norm_of( net, p, 2 ) < 1, 2, 0 );
}

// Do one step of the network: the state h becomes out
static void step( const bn_rnn *net, const real *p, const real *x, const real *h,
                  real *out, real *gate, real *cand )
{
   int         X = net->X;
   const real *U = p + uAt( net );
   const real *b = p + bAt( net );
   const real *V = p + vAt( net );
   const real *c = p + cAt( net );
   int         m = width( net );

   for( int n = 0; n < net->groups; ++n )
   {
      int    far = reads( net, n ) * m;
      double a = c[ n ] + bn_dot( V + ( size_t ) n * X, x, X );
      double g = 1 / ( 1 + exp( -a ) );

      for( int i = n * m; i < ( n + 1 ) * m; ++i )
      {
         const real *row = p + bn_rnn_cross_at( net ) + crossRow( net, i );
         const real *from = h + n * m - far;
         double      s = b[ i ] + bn_dot( p + ( size_t ) i * m, h + n * m, m ) + bn_dot( row, from, far ) +
                         bn_dot( U + ( size_t ) i * X, x, X );

         cand[ i ] = ( real ) tanh( s );
         gate[ i ] = ( real ) g;
         out[ i ] = ( real )( g * h[ i ] + ( 1 - g ) * cand[ i ] );
      }
   }
}

void bn_rnn_step( const bn_rnn *net, const real *p, const real *x, const real *h, real *out, real *gate )
{
   step( net, p, x, h, out, gate, out );
}

bn_rnn_run *bn_rnn_run_new( const bn_rnn *net, int maxL )
{
   bn_rnn_run *run = bn_alloc( 1, sizeof( bn_rnn_run ) );
   size_t      H = net->H;

   run->net  = net;
   run->L    = 0;
   run->h    = bn_alloc( ( maxL + 1 ) * H, sizeof( real ) );
   run->cand = bn_alloc( maxL * H, sizeof( real ) );
   run->gate = bn_alloc( maxL * H, sizeof( real ) );
   run->tmp  = bn_alloc( 2 * H, sizeof( real ) );

   return run;
}

void bn_rnn_run_free( bn_rnn_run *run )
{
   if( run )
   {
      free( run->h );
      free( run->cand );
      free( run->gate );
      free( run->tmp );
      free( run );
   }
}

void bn_rnn_forward( bn_rnn_run *run, const real *p, const real *x, int L )
{
   bn_rnn_forward_from( run, p, x, NULL, L );
}

void bn_rnn_forward_from( bn_rnn_run *run, const real *p, const real *x, const real *h0, int L )
{
   const bn_rnn *net = run->net;
   int           H = net->H;

   run->L = L;
   if( h0 )
      memcpy( run->h, h0, sizeof( real ) * H );
   else
      memset( run->h, 0, sizeof( real ) * H );

   for( int t = 0; t < L; ++t )
      step( net, p, x + ( size_t ) t * net->X, run->h + ( size_t ) t * H, run->h + ( size_t )( t + 1 ) * H,
            run->gate + ( size_t ) t * H, run->cand + ( size_t ) t * H );
}

void bn_rnn_backward( bn_rnn_run *run, const real *p, const real *x, const real *gh, real *grad, real *gx )
{
   const bn_rnn *net = run->net;
   int           H = net->H;
   int           X = net->X;
   int           m = width( net );
   const real   *U = p + uAt( net );
   const real   *V = p + vAt( net );
   real         *dU = grad + uAt( net );
   real         *db = grad + bAt( net );
   real         *dV = grad + vAt( net );
   real         *dc = grad + cAt( net );
   real         *g = run->tmp;
   real         *back = run->tmp + H;

   memset( g, 0, sizeof( real ) * H );

   for( int t = run->L - 1; t >= 0; --t )
   {
      const real *h = run->h + ( size_t ) t * H;
      const real *cand = run->cand + ( size_t ) t * H;
      const real *gate = run->gate + ( size_t ) t * H;
      const real *xt = x + ( size_t ) t * X;
      const real *direct = gh + ( size_t ) t * H;
      real       *gxt = IIF( gx, gx + ( size_t ) t * X, NULL );

      if( gxt )
         memset( gxt, 0, sizeof( real ) * X );

      for( int j = 0; j < H; ++j )
      {
         g[ j ] += direct[ j ];
         back[ j ] = g[ j ] * gate[ j ];
      }

      for( int i = 0; i < H; ++i )
      {
         int         blk = i / m;
         int         far = reads( net, blk ) * m;
         int         first = blk * m - far;
         real        ds = g[ i ] * ( 1 - gate[ i ] ) * ( 1 - cand[ i ] * cand[ i ] );
         real        da = g[ i ] * ( h[ i ] - cand[ i ] ) * gate[ i ] * ( 1 - gate[ i ] );
         const real *row = p + bn_rnn_cross_at( net ) + crossRow( net, i );
         real       *gRow = grad + bn_rnn_cross_at( net ) + crossRow( net, i );

         dc[ blk ] += da;
         for( int e = 0; e < X; ++e )
         {
            dV[ ( size_t ) blk * X + e ] += da * xt[ e ];
            if( gxt )
               gxt[ e ] += V[ ( size_t ) blk * X + e ] * da;
         }

         db[ i ] += ds;
         for( int e = 0; e < X; ++e )
         {
            dU[ ( size_t ) i * X + e ] += ds * xt[ e ];
            if( gxt )
               gxt[ e ] += U[ ( size_t ) i * X + e ] * ds;
         }
         for( int j = 0; j < m; ++j )
         {
            grad[ ( size_t ) i * m + j ] += ds * h[ blk * m + j ];
            back[ blk * m + j ] += p[ ( size_t ) i * m + j ] * ds;
         }
         for( int j = 0; j < far; ++j )
         {
            gRow[ j ] += ds * h[ first + j ];
            back[ first + j ] += row[ j ] * ds;
         }
      }

      memcpy( g, back, sizeof( real ) * H );
   }
}
