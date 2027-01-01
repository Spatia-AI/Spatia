/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_init
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 * `rng` - the generator from which the weights are drawn.
 * `L` - the number of steps for which the network should remember at the beginning.
 * `p` - receives the parameters, bn_rnn_size() numbers.
 *
 * $RETURNS$
 * bn_rnn_init() returns no value.
 *
 * $DESCRIPTION$
 * bn_rnn_init() gives a network its starting weights. They are small random numbers, the biases of the neurons are 0, and the blocks W_j are cut to the limit by bn_rnn_clamp().
 *
 * `L` sets the biases of the gates to `ln( L - 1 )`, so that every gate starts from about `g = ( L - 1 ) / L` and the state fades over about `L` steps. With `L` not above 2 the gates start from about one half. Training changes them later, and the groups become slow or fast.
 *
 * A language model has its own function, bn_lm_init(), with other starting weights.
 *
 * $SEEALSO$
 * bn_rng_seed, bn_rnn_size, bn_rnn_clamp, bn_lm_init
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_rnn net = { .H = 8, .X = 4, .groups = 2, .limit = 0.9 };
   bn_rng rng;
   real  *p = bn_alloc( ( size_t ) bn_rnn_size( &net ), sizeof( real ) );

   bn_rng_seed( &rng, 1 );
   bn_rnn_init( &net, &rng, 8, p );
   printf( "%d\n", bn_rnn_norm( &net, p ) < 1 );
   free( p );

   return 0;
}
