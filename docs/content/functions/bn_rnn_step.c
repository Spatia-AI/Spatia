/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_step
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 * `p` - the parameters of the network, bn_rnn_size() numbers.
 * `x` - the input of this step, `X` numbers.
 * `h` - the state before the step, `H` numbers.
 * `out` - receives the state after the step, `H` numbers.
 * `gate` - receives the gates, `H` numbers from 0 to 1. All neurons of a group have the same gate.
 *
 * $RETURNS$
 * bn_rnn_step() returns no value.
 *
 * $DESCRIPTION$
 * bn_rnn_step() reads one input and computes the new state. Every neuron makes a proposal from the input, its own group and the groups before it, and the gate mixes it with the old state: `out = g h + ( 1 - g ) tanh( s )`. A gate near 1 keeps the old state, so the group is slow, and a gate near 0 lets the proposal in.
 *
 * The function needs no other memory and keeps nothing for a gradient. To read a whole window for training, use bn_rnn_forward().
 *
 * $NOTES$
 * `out` has to be another memory than `h`, because later groups still read the old state of earlier ones.
 *
 * $SEEALSO$
 * bn_rnn_forward, bn_rnn_init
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
   real   x[ 4 ] = { 1, 0, 0, 0 };
   real   h[ 8 ] = { 0 };
   real   out[ 8 ], gate[ 8 ];

   bn_rng_seed( &rng, 1 );
   bn_rnn_init( &net, &rng, 8, p );
   bn_rnn_step( &net, p, x, h, out, gate );
   printf( "State %.4f, gate %.4f\n", ( double ) out[ 0 ], ( double ) gate[ 0 ] );
   free( p );

   return 0;
}
