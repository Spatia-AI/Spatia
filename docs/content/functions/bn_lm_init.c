/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_init
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `rng` - the generator from which the weights are drawn.
 * `p` - receives the parameters, bn_lm_size() numbers.
 *
 * $RETURNS$
 * bn_lm_init() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_init() gives a new model its starting weights. The weights are small random numbers, the weights between the groups and the biases of the scores are 0, and the norms start as if they did nothing. At the end bn_lm_clamp() keeps the blocks W_j under the limit.
 *
 * `lm.memory` sets how long the first layer remembers at the start, as `L` in bn_rnn_init(). The gates of the layers above start the other way, open for new input, because what they read already holds the past.
 *
 * The same seed gives the same model. A model made in this way knows nothing until it is trained, and bn_lm_load() reads one that is ready.
 *
 * $SEEALSO$
 * bn_lm_size, bn_rng_seed, bn_lm_trainer_new, bn_lm_load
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
   printf( "%d\n", bn_lm_contracts( &lm, p ) != 0 );
   free( p );

   return 0;
}
