/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_loss
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_lm_run_new() for at least `L` predictions.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `ids` - the tokens of the window, `L + 1` of them. Each one but the last is read, and each one but the first is predicted.
 * `L` - the number of predictions.
 * `grad` - the gradient, bn_lm_size() numbers, to which the result is added, or `NULL` when it is not needed.
 *
 * $RETURNS$
 * bn_lm_loss() returns the mean loss of one prediction, as a natural logarithm. Divide it by `log( 2 )` to get bits per token.
 *
 * $DESCRIPTION$
 * bn_lm_loss() reads a window from a state of zeros and tells how badly the model predicted each next token. A model that gives the right token the probability 1 has the loss 0. With `grad` it also goes back through the window and computes how every parameter should change to make the loss smaller.
 *
 * The gradient is added, so the gradients of several windows can be gathered before one step of bn_adam_step(). bn_lm_trainer_step() does all of this by itself, and bn_lm_loss_warm() lets the model read some text before the window.
 *
 * $NOTES$
 * Set `grad` to zero before the first window. The tokens are not checked and have to be less than `lm.V`.
 *
 * $SEEALSO$
 * bn_lm_loss_warm, bn_lm_run_drop, bn_lm_trainer_step, bn_lm_bits
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( void )
{
   bn_lm       lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng      rng;
   real       *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   const char *text = "to be or not to be, that is the question";
   bn_token    ids[ 64 ];
   long        count = ( long ) strlen( text );
   real       *grad = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   bn_lm_run  *run = bn_lm_run_new( &lm, 16 );
   double      loss;

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   loss = bn_lm_loss( run, p, ids, 16, grad );
   printf( "%.3f bits per token\n", loss / log( 2.0 ) );
   printf( "The length of the gradient is %.4f\n", ( double ) bn_norm( grad, bn_lm_size( &lm ), 2 ) );
   bn_lm_run_free( run );
   free( grad );
   free( p );

   return 0;
}
