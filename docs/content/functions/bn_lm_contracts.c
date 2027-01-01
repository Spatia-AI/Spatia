/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_contracts
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 *
 * $RETURNS$
 * bn_lm_contracts() returns 0 when there is no norm in which all layers pass. Otherwise it returns 1 for the norm of the largest absolute value, 2 for the Euclidean norm, or 3 for both.
 *
 * $DESCRIPTION$
 * bn_lm_contracts() checks the property on which Spatia is built: in every layer the norm of every block W_j is less than 1, so the trace of a different beginning fades and the state depends on the text that was read.
 *
 * Use it to check a model from an unknown source. It changes nothing.
 *
 * $SEEALSO$
 * bn_rnn_contracts, bn_lm_norm, bn_lm_clamp_exact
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
   printf( "%s\n", bn_lm_contracts( &lm, p ) ? "A contraction" : "Not a contraction" );
   free( p );

   return 0;
}
