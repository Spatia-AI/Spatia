/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_norm
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 * `p` - the parameters of the network, bn_rnn_size() numbers.
 *
 * $RETURNS$
 * bn_rnn_norm() returns the largest of the exact L2 norms of the blocks W_j.
 *
 * $DESCRIPTION$
 * bn_rnn_norm() measures how strongly the recurrent weights can lengthen the state. When the result is less than 1, no group stretches its own state, whatever the input is.
 *
 * It is the same as bn_rnn_norm_of() with `nt` 2. The weights between the groups are not counted here, because they go only one way, from earlier groups to later ones, and cannot make a loop.
 *
 * $SEEALSO$
 * bn_rnn_norm_of, bn_rnn_norm_group, bn_rnn_contracts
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
   printf( "%.4f\n", bn_rnn_norm( &net, p ) );
   free( p );

   return 0;
}
