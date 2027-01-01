/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_norm_group
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 * `p` - the parameters of the network, bn_rnn_size() numbers.
 * `group` - the number of the group, from 0 to `net->groups - 1`.
 * `nt` - the kind of the norm, as in bn_rnn_norm_of().
 *
 * $RETURNS$
 * bn_rnn_norm_group() returns the exact norm of the block W_j of that group.
 *
 * $DESCRIPTION$
 * bn_rnn_norm_group() looks at one group, while bn_rnn_norm_of() gives only the largest result of all. It shows which groups have reached the limit in training and which have weights far below it.
 *
 * $SEEALSO$
 * bn_rnn_norm_of, bn_lm_norm_group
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
   for( int j = 0; j < net.groups; ++j )
      printf( "Group %d: %.4f\n", j, bn_rnn_norm_group( &net, p, j, 2 ) );
   free( p );

   return 0;
}
