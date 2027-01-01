/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_clamp
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 * `p` - the parameters of the network. Only the blocks W_j may be changed.
 *
 * $RETURNS$
 * bn_rnn_clamp() returns no value.
 *
 * $DESCRIPTION$
 * bn_rnn_clamp() keeps the network a contraction. Every block W_j, the weights inside one group, whose norm is above `net->limit` is multiplied by a number that brings it back to the limit. Smaller blocks stay as they are.
 *
 * Use it after every step of training. The norm is estimated by the power method of bn_opnorm(), which is quick, and the estimate may be slightly too small. At the end of training call bn_rnn_clamp_exact(), which leaves no doubt.
 *
 * $NOTES$
 * With a limit of 0 or less the function does nothing.
 *
 * $SEEALSO$
 * bn_rnn_clamp_exact, bn_rnn_norm, bn_rnn_contracts, bn_opnorm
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
   p[ 0 ] = 5;
   printf( "%.3f\n", bn_rnn_norm( &net, p ) );
   bn_rnn_clamp( &net, p );
   printf( "%.3f\n", bn_rnn_norm( &net, p ) );
   free( p );

   return 0;
}
