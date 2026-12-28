/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: random.c
 *
 */

/* The numbers come from the xorshift64 generator. */
#include "spatia.h"
#include <math.h>

static uint64_t next( bn_rng *rng )
{
   rng->state ^= rng->state << 13;
   rng->state ^= rng->state >> 7;
   rng->state ^= rng->state << 17;

   return rng->state;
}

void bn_rng_seed( bn_rng *rng, uint64_t seed )
{
   rng->state = seed * 0x9E3779B97F4A7C15ULL + 88172645463325252ULL;
   /* From the state zero the generator gives only zeros, and one seed leads to
    * it. For every other seed nothing changes.
    */
   if( rng->state == 0 )
      rng->state = 88172645463325252ULL;

   for( int i = 0; i < 8; ++i )
      next( rng );
}

double bn_rng_uniform( bn_rng *rng )
{
   return ( double )( next( rng ) >> 11 ) / 9007199254740992.0 * 2.0 - 1.0;
}

double bn_rng_normal( bn_rng *rng )
{
   double u1 = ( bn_rng_uniform( rng ) + 1 ) / 2 + 1e-12;
   double u2 = ( bn_rng_uniform( rng ) + 1 ) / 2;

   return sqrt( -2 * log( u1 ) ) * cos( 2 * M_PI * u2 );
}
