/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_cross_at
 *
 * $ARGUMENTS$
 * `net` - the sizes of the network.
 *
 * $RETURNS$
 * bn_rnn_cross_at() returns the place in the buffer of the parameters at which the weights between the groups begin.
 *
 * $DESCRIPTION$
 * bn_rnn_cross_at() finds the weights with which a group reads the states of the groups before it. They lie right after the blocks W_j, and bn_rnn_cross_size() tells how many of them there are.
 *
 * With both functions a program can look at these weights or set them to 0, as bn_lm_init() does at the start, when the groups do not yet read one another.
 *
 * $SEEALSO$
 * bn_rnn_cross_size, bn_rnn_size
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_rnn  net = { .H = 8, .X = 4, .groups = 2, .limit = 0.9 };
   bn_rng  rng;
   real   *p = bn_alloc( ( size_t ) bn_rnn_size( &net ), sizeof( real ) );
   int64_t at = bn_rnn_cross_at( &net );

   bn_rng_seed( &rng, 1 );
   bn_rnn_init( &net, &rng, 8, p );
   for( int64_t i = 0; i < bn_rnn_cross_size( &net ); ++i )
      p[ at + i ] = 0;
   printf( "From %lld\n", ( long long ) at );
   free( p );

   return 0;
}
