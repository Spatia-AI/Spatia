/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_clamp
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model. Only the blocks W_j may be changed.
 *
 * $RETURNS$
 * bn_lm_clamp() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_clamp() keeps every layer of the model a contraction. It does the work of bn_rnn_clamp() for all layers: each block W_j with a norm above `lm.limit` is scaled down to the limit.
 *
 * bn_lm_trainer_step() calls it after every step. A program needs it only when it changes the parameters in its own way, for example in a function given to bn_lm_trainer_update().
 *
 * $SEEALSO$
 * bn_lm_clamp_exact, bn_rnn_clamp, bn_lm_trainer_update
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
   bn_lm_clamp( &lm, p );
   printf( "%.3f\n", bn_lm_norm( &lm, p ) );
   free( p );

   return 0;
}
