/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_loss_warm
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_lm_run_new() for at least `L` predictions.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `ids` - the tokens, `warm + L + 1` of them.
 * `warm` - the number of tokens read before the window, or 0 for none.
 * `L` - the number of predictions.
 * `grad` - the gradient, to which the result is added, or `NULL` when it is not needed.
 *
 * $RETURNS$
 * bn_lm_loss_warm() returns the mean loss of one prediction of the window, as a natural logarithm. The warm-up is not counted.
 *
 * $DESCRIPTION$
 * bn_lm_loss_warm() lets the model read the text before the window first. In bn_lm_loss() a window starts from a state of zeros, as if nothing stood before it, and its first predictions are hard to make. Here the state at the start already knows the last `warm` tokens.
 *
 * The gradient goes back only to the beginning of the window and not into the warm-up, so a long warm-up takes time but no more memory. `warm` may be larger than the window for which the run was made.
 *
 * $NOTES$
 * The warm-up uses the state of bn_lm_feed(). A text that was being read with the same run is lost when `warm` is above 0.
 *
 * $SEEALSO$
 * bn_lm_loss, bn_lm_bits_warm, bn_lm_feed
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
   bn_lm_run  *run = bn_lm_run_new( &lm, 8 );

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   printf( "%.4f\n", bn_lm_loss( run, p, ids + 8, 8, NULL ) );
   printf( "%.4f\n", bn_lm_loss_warm( run, p, ids, 8, 8, NULL ) );
   bn_lm_run_free( run );
   free( p );

   return 0;
}
