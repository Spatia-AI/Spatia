/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_norm_of
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `nt` - the kind of the norm: 2 for the Euclidean length, 1 for the sum of absolute values, and 0 for the largest absolute value.
 *
 * $RETURNS$
 * bn_lm_norm_of() returns the largest norm of a block W_j in all the layers.
 *
 * $DESCRIPTION$
 * bn_lm_norm_of() measures the recurrent weights of the whole model in the norm that is chosen. The limit is applied in the Euclidean norm, so the other two may be larger than 1 also in a good model.
 *
 * $SEEALSO$
 * bn_lm_norm, bn_rnn_norm_of, bn_lm_contracts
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
   for( int nt = 0; nt <= 2; ++nt )
      printf( "%d: %.4f\n", nt, bn_lm_norm_of( &lm, p, nt ) );
   free( p );

   return 0;
}
