/*
 * $DOC$
 *
 * $NAME$
 * bn_rnn_backward
 *
 * $ARGUMENTS$
 * `run` - the run after bn_rnn_forward() or bn_rnn_forward_from().
 * `p` - the parameters used in the forward pass.
 * `x` - the inputs used in the forward pass.
 * `gh` - the gradient of the loss with respect to the states, `L` rows of `H` numbers. Row `t` belongs to the state after input `t`.
 * `grad` - the gradient of the parameters, bn_rnn_size() numbers. The result is added to it.
 * `gx` - receives the gradient of the inputs, `L` rows of `X` numbers, or `NULL` when it is not needed.
 *
 * $RETURNS$
 * bn_rnn_backward() returns no value.
 *
 * $DESCRIPTION$
 * bn_rnn_backward() goes back through the whole window, from the last step to the first, and computes how each parameter should change. The program gives in `gh` what the loss says about the states alone, and the function carries it through time.
 *
 * `gx` lets the gradient go further back, to a layer below or to a table of tokens. It is written anew, while `grad` is added to, so the gradients of several windows can be gathered before one step of bn_adam_step().
 *
 * $NOTES$
 * Set `grad` to zero before the first window. The parameters and the inputs must not change between the forward pass and this call.
 *
 * $SEEALSO$
 * bn_rnn_forward, bn_adam_step, bn_lm_loss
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
   real       *grad = bn_alloc( ( size_t ) bn_rnn_size( &net ), sizeof( real ) );
   real        x[ 4 ] = { 1, 0, 0, 0 };
   real        gh[ 8 ];
   bn_rnn_run *run = bn_rnn_run_new( &net, 1 );

   bn_rng_seed( &rng, 1 );
   bn_rnn_init( &net, &rng, 8, p );
   bn_rnn_forward( run, p, x, 1 );
   for( int i = 0; i < net.H; ++i )
      gh[ i ] = 1;
   bn_rnn_backward( run, p, x, gh, grad, NULL );
   printf( "The length of the gradient is %.4f\n", ( double ) bn_norm( grad, bn_rnn_size( &net ), 2 ) );
   bn_rnn_run_free( run );
   free( grad );
   free( p );

   return 0;
}
