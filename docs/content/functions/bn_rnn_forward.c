/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_forward
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_rnn_run_new().
 * `p` - the parameters of the network, bn_rnn_size() numbers.
 * `x` - the inputs of the window, `L` rows of `X` numbers.
 * `L` - the number of steps, at most the `maxL` of the run.
 *
 * $RETURNS$
 * bn_rnn_forward() returns no value.
 *
 * $DESCRIPTION$
 * bn_rnn_forward() reads a window of inputs one after another, starting from a state of zeros. The states are left in `run->h`: row 0 is the state at the start and row `t + 1` is the state after input `t`, so there are `L + 1` rows of `H` numbers.
 *
 * The run also keeps the gates and the proposals, from which bn_rnn_backward() computes the gradient. To start from another state use bn_rnn_forward_from(), and to do a single step without a run use bn_rnn_step().
 *
 * $NOTES$
 * The function does not check `L`.
 *
 * $SEEALSO$
 * bn_rnn_forward_from, bn_rnn_backward, bn_rnn_step
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_rnn      net = { .H = 8, .X = 4, .groups = 2, .limit = 0.9 };
   bn_rng      rng;
   real       *p = bn_alloc( ( size_t ) bn_rnn_size( &net ), sizeof( real ) );
   real        x[ 2 * 4 ] = { 1, 0, 0, 0,
                              0, 1, 0, 0 };
   bn_rnn_run *run = bn_rnn_run_new( &net, 2 );

   bn_rng_seed( &rng, 1 );
   bn_rnn_init( &net, &rng, 8, p );
   bn_rnn_forward( run, p, x, 2 );
   printf( "The last state starts with %.4f\n", ( double ) run->h[ 2 * net.H ] );
   bn_rnn_run_free( run );
   free( p );

   return 0;
}
