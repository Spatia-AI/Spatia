/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_clamp_exact
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model. Only the blocks W_j may be changed.
 *
 * $RETURNS$
 * bn_lm_clamp_exact() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_clamp_exact() does the same as bn_lm_clamp(), but measures the blocks W_j exactly, with bn_opnorm_l2(). It is slower, and it is used once, when the training ends. bn_lm_trainer_step() does this by itself in the last of the planned steps.
 *
 * Call it in a program when the training is ended earlier than planned, before the model is saved.
 *
 * $SEEALSO$
 * bn_lm_clamp, bn_rnn_clamp_exact, bn_lm_save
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
   p[ 0 ] = 5;
   bn_lm_clamp_exact( &lm, p );
   printf( "%.6f\n", bn_lm_norm( &lm, p ) );
   free( p );

   return 0;
}
