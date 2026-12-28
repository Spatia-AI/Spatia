/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: adam.c
 *
 */

/* The Adam optimizer with bias correction and decoupled weight decay (AdamW). */
#include "spatia.h"
#include <math.h>
#include <stdlib.h>

bn_adam *bn_adam_new( int64_t n )
{
   bn_adam *adam = bn_alloc( 1, sizeof( bn_adam ) );

   adam->n = n;
   adam->t = 0;
   adam->m = bn_alloc( ( size_t ) n, sizeof( real ) );
   adam->v = bn_alloc( ( size_t ) n, sizeof( real ) );

   return adam;
}

void bn_adam_free( bn_adam *adam )
{
   if( adam )
   {
      free( adam->m );
      free( adam->v );
      free( adam );
   }
}

void bn_adam_step( bn_adam *adam, real *p, const real *grad, double lr, double decay )
{
   const double b1 = 0.9;
   const double b2 = 0.999;
   const double keep = 1 - lr * decay;
   double       c1;
   double       c2;

   ++adam->t;
   c1 = 1 - pow( b1, adam->t );
   c2 = 1 - pow( b2, adam->t );

   for( int64_t i = 0; i < adam->n; ++i )
   {
      adam->m[ i ] = ( real )( b1 * adam->m[ i ] + ( 1 - b1 ) * grad[ i ] );
      adam->v[ i ] = ( real )( b2 * adam->v[ i ] + ( 1 - b2 ) * grad[ i ] * grad[ i ] );
      if( decay > 0 )
         p[ i ] = ( real )( keep * p[ i ] );
      p[ i ] -= ( real )( lr * ( adam->m[ i ] / c1 ) / ( sqrt( adam->v[ i ] / c2 ) + 1e-8 ) );
   }
}
