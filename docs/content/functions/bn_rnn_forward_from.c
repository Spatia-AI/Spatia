/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_forward_from
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_rnn_run_new().
 * `p` - the parameters of the network, bn_rnn_size() numbers.
 * `x` - the inputs of the window, `L` rows of `X` numbers.
 * `h0` - the state at the start, `H` numbers, or `NULL` for zeros.
 * `L` - the number of steps, at most the `maxL` of the run.
 *
 * $RETURNS$
 * bn_rnn_forward_from() returns no value.
 *
 * $DESCRIPTION$
 * bn_rnn_forward_from() does the same as bn_rnn_forward(), but goes on from a given state. In this way a long text can be read in windows without losing the state between them.
 *
 * The state is copied into the run. bn_rnn_backward() after it gives the gradient of this window only and does not go back before its beginning.
 *
 * $NOTES$
 * To go on from the previous window, copy its last state first, as in the example, because `run->h` is written anew.
 *
 * $SEEALSO$
 * bn_rnn_forward, bn_rnn_backward
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( void )
{
   bn_rnn      net = { .H = 8, .X = 4, .groups = 2, .limit = 0.9 };
   bn_rng      rng;
   real       *p = bn_alloc( ( size_t ) bn_rnn_size( &net ), sizeof( real ) );
   real        x[ 4 ] = { 1, 0, 0, 0 };
   real        h[ 8 ];
   bn_rnn_run *run = bn_rnn_run_new( &net, 1 );

   bn_rng_seed( &rng, 1 );
   bn_rnn_init( &net, &rng, 8, p );
   bn_rnn_forward( run, p, x, 1 );
   memcpy( h, run->h + net.H, sizeof( h ) );
   bn_rnn_forward_from( run, p, x, h, 1 );
   printf( "%.4f %.4f\n", ( double ) h[ 0 ], ( double ) run->h[ net.H ] );
   bn_rnn_run_free( run );
   free( p );

   return 0;
}
