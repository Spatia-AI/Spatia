/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_decay
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 * `p` - the parameters of the network, bn_rnn_size() numbers.
 * `keep` - the number by which the matrices are multiplied, a little less than 1.
 *
 * $RETURNS$
 * bn_rnn_decay() returns no value.
 *
 * $DESCRIPTION$
 * bn_rnn_decay() shrinks all weights of the network and leaves the biases of the neurons and of the gates as they are. This is the weight decay for the matrices only. The biases of the gates decide how long the network remembers, so pulling them to 0 would shorten its memory.
 *
 * Use it just before bn_adam_step() with the decay 0, and give `1 - lr * decay` as `keep`. bn_adam_step() with a decay of its own shrinks every parameter.
 *
 * $SEEALSO$
 * bn_adam_step, bn_rnn_init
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
   double size;

   bn_rng_seed( &rng, 1 );
   bn_rnn_init( &net, &rng, 8, p );
   size = bn_rnn_norm( &net, p );
   bn_rnn_decay( &net, p, 0.5 );
   printf( "%.4f %.4f\n", size, bn_rnn_norm( &net, p ) );
   free( p );

   return 0;
}
