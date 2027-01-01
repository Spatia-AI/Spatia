/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_scale_scores
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model. They are changed.
 * `factor` - the number by which the scores are multiplied, above 0.
 *
 * $RETURNS$
 * bn_lm_scale_scores() returns 1, or 0 when the model cannot be changed in this way. This happens with a tied table and no norm before the scores.
 *
 * $DESCRIPTION$
 * bn_lm_scale_scores() makes a finished model more or less sure of itself. A factor above 1 makes the probable tokens still more probable, and a factor below 1 evens the probabilities out. The order of the tokens does not change.
 *
 * It is the same as a temperature `T = 1 / factor`, but it is written into the parameters for good, so the scores of bn_lm_bits() change too. The temperature in bn_lm_sample() works only while a text is being written. Choose the factor that gives the fewest bits on a text that the model has not seen.
 *
 * $SEEALSO$
 * bn_lm_sample, bn_lm_bits, bn_lm_save
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_lm  lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng rng;
   real  *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   if( bn_lm_scale_scores( &lm, p, 1.1 ) )
      printf( "The scores are 1.1 times larger\n" );
   free( p );

   return 0;
}
