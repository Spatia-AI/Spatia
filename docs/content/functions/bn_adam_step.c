/*
 * $DOC$
 *
 * $NAME$
 * bn_adam_step
 *
 * $ARGUMENTS$
 * `adam` - the state made by bn_adam_new().
 * `p` - the parameters, as many as were given to bn_adam_new(). They are changed.
 * `grad` - the gradient, one number for each parameter.
 * `lr` - the rate of learning.
 * `decay` - the weight decay, or 0 for none.
 *
 * $RETURNS$
 * bn_adam_step() returns no value.
 *
 * $DESCRIPTION$
 * bn_adam_step() moves every parameter a little against its gradient. The step is divided by the usual size of the gradient of that parameter, so parameters with small and with large gradients learn at a similar pace. The running means use the factors 0.9 and 0.999 and are corrected for their start from zeros.
 *
 * With `decay` above 0 every parameter is first multiplied by `1 - lr * decay`, apart from the step itself, as in AdamW. To shrink only the matrices, give 0 here and use bn_rnn_decay() before the step.
 *
 * $NOTES$
 * The function does not clear the gradient. Functions such as bn_lm_loss() add to it, so the program sets it to zero before the next step.
 *
 * $SEEALSO$
 * bn_adam_new, bn_clamp_norm, bn_rnn_decay
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_adam *adam = bn_adam_new( 1 );
   real     p = 0;

   for( int i = 0; i < 1000; ++i )
   {
      real grad = 2 * ( p - 3 );

      bn_adam_step( adam, &p, &grad, 0.1, 0 );
   }
   printf( "%.3f\n", ( double ) p );
   bn_adam_free( adam );

   return 0;
}
