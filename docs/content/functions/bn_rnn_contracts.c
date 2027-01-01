/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_contracts
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 * `p` - the parameters of the network, bn_rnn_size() numbers.
 *
 * $RETURNS$
 * bn_rnn_contracts() returns 0 when neither norm is below 1. Otherwise it returns 1 for the norm of the largest absolute value, 2 for the Euclidean norm, or 3 for both.
 *
 * $DESCRIPTION$
 * bn_rnn_contracts() tells whether the network has the property on which Spatia is built: two different states come closer together after the same input. It checks that the norm of every block W_j is less than 1.
 *
 * It is a check and changes nothing. bn_rnn_clamp_exact() makes the Euclidean norm right when the limit is below 1.
 *
 * $SEEALSO$
 * bn_rnn_norm_of, bn_rnn_clamp_exact, bn_lm_contracts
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
   printf( "%s\n", bn_rnn_contracts( &net, p ) ? "A contraction" : "Not a contraction" );
   free( p );

   return 0;
}
