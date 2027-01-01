/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_bits_cache
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `ids` - the tokens of the text.
 * `count` - how many tokens there are, at least 2.
 * `L` - the number of predictions in one window, or 0 to never set the state to zero.
 * `warm` - the number of tokens read before each window, as in bn_lm_bits_warm(). It is not used when `L` is 0.
 * `size` - the number of places of the cache.
 * `theta` - the values of `theta` to be tried, each 0 or more.
 * `thetas` - how many of them there are.
 * `lambda` - the values of `lambda` to be tried, each from 0 to less than 1.
 * `lambdas` - how many of them there are.
 * `bits` - receives `thetas` rows of `lambdas` results, in bits.
 *
 * $RETURNS$
 * bn_lm_bits_cache() returns 1, or 0 when one of the numbers is out of its range.
 *
 * $DESCRIPTION$
 * bn_lm_bits_cache() scores a model with the cache of bn_lm_cache_new() for many settings at once. The model reads the text only once, and all pairs of `theta` and `lambda` are computed from the same reading, so it is much quicker than a separate run for each pair.
 *
 * Element `a * lambdas + b` of `bits` belongs to `theta[ a ]` and `lambda[ b ]`. The pair with the fewest bits is the one to use. A `lambda` of 0 gives the score without the cache, for comparison.
 *
 * $SEEALSO$
 * bn_lm_cache_new, bn_lm_bits_warm, bn_lm_bits_carried
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( void )
{
   bn_lm       lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng      rng;
   real       *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   const char *text = "to be or not to be, that is the question";
   bn_token    ids[ 64 ];
   long        count = ( long ) strlen( text );
   double      theta[ 2 ] = { 0.1, 0.3 };
   double      lambda[ 2 ] = { 0, 0.1 };
   double      bits[ 4 ];

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   if( !bn_lm_bits_cache( &lm, p, ids, count, 0, 0, 100, theta, 2, lambda, 2, bits ) )
      return 1;

   for( int a = 0; a < 2; ++a )
   {
      for( int b = 0; b < 2; ++b )
         printf( "theta %.1f lambda %.1f: %.3f\n", theta[ a ], lambda[ b ], bits[ a * 2 + b ] );
   }
   free( p );

   return 0;
}
