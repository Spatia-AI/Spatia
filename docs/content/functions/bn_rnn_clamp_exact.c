/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_clamp_exact
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 * `p` - the parameters of the network. Only the blocks W_j may be changed.
 *
 * $RETURNS$
 * bn_rnn_clamp_exact() returns no value.
 *
 * $DESCRIPTION$
 * bn_rnn_clamp_exact() does the same as bn_rnn_clamp(), but measures every block W_j with bn_opnorm_l2(). After it the norms really are at most `net->limit`, up to rounding.
 *
 * It takes more time, so it is used once, when the training ends, and not at every step.
 *
 * $NOTES$
 * With a limit of 0 or less the function does nothing.
 *
 * $SEEALSO$
 * bn_rnn_clamp, bn_opnorm_l2, bn_lm_clamp_exact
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
   bn_rnn_clamp_exact( &net, p );
   printf( "%.6f\n", bn_rnn_norm( &net, p ) );
   free( p );

   return 0;
}
