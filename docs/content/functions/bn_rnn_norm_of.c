/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_norm_of
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 * `p` - the parameters of the network, bn_rnn_size() numbers.
 * `nt` - the kind of the norm: 2 for the Euclidean length, 1 for the sum of absolute values, and 0 for the largest absolute value.
 *
 * $RETURNS$
 * bn_rnn_norm_of() returns the largest norm among the blocks W_j.
 *
 * $DESCRIPTION$
 * bn_rnn_norm_of() measures the recurrent weights in the norm that is chosen. A network may be a contraction in one norm and not in another, and one norm is enough. bn_rnn_contracts() checks two of them at once.
 *
 * All three norms are exact here.
 *
 * $SEEALSO$
 * bn_rnn_norm, bn_rnn_norm_group, bn_rnn_contracts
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
   for( int nt = 0; nt <= 2; ++nt )
      printf( "%d: %.4f\n", nt, bn_rnn_norm_of( &net, p, nt ) );
   free( p );

   return 0;
}
