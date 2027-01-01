/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_norm
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 *
 * $RETURNS$
 * bn_lm_norm() returns the largest exact L2 norm of a block W_j in all the layers.
 *
 * $DESCRIPTION$
 * bn_lm_norm() gives one number that tells how far the model is from losing its stability. In a model finished by bn_lm_clamp_exact() it is at most `lm.limit`, up to rounding.
 *
 * It is the same as bn_lm_norm_of() with `nt` 2.
 *
 * $SEEALSO$
 * bn_lm_norm_of, bn_lm_norm_group, bn_lm_contracts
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
   printf( "%.4f\n", bn_lm_norm( &lm, p ) );
   free( p );

   return 0;
}
