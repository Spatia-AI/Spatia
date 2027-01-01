/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_trainer_new
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model. The trainer keeps this pointer, so the structure has to live as long as the trainer.
 * `setup` - the settings of the training. They are copied.
 *
 * $RETURNS$
 * bn_lm_trainer_new() returns the new trainer, or `NULL` when the sizes are wrong, as in bn_lm_run_new(). Without memory the program ends, as in bn_alloc().
 *
 * $DESCRIPTION$
 * bn_lm_trainer_new() prepares everything that is needed to train a model: the gradient, the state of Adam and the runs of all threads. The parameters stay in the program, which gives them to every bn_lm_trainer_step().
 *
 * In the setup `L` is the number of predictions in a window, `batch` the number of windows in one step and `steps` the planned number of steps. `lr` is the rate of learning, which falls evenly to about a tenth in the last step, and `rise` is the number of first steps in which it grows from almost 0.
 *
 * `clip` is the greatest length of the gradient, `drop` the part of the numbers switched off by dropout, `decay` the weight decay and `warm` the number of tokens read before every window. All four are off when they are 0. With `matrices` 1 the decay leaves out the biases and the norms.
 *
 * $NOTES$
 * With threads the trainer keeps a gradient for every window of a step, so a large `batch` takes much memory.
 *
 * $SEEALSO$
 * bn_lm_trainer_step, bn_lm_trainer_free, bn_lm_trainer_save, bn_lm_init
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( void )
{
   bn_lm          lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng         rng;
   real          *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   const char    *text = "to be or not to be, that is the question";
   bn_token       ids[ 64 ];
   long           count = ( long ) strlen( text );
   bn_lm_setup    setup = { .L = 16, .batch = 4, .steps = 100, .lr = 0.01, .clip = 1 };
   bn_lm_trainer *trainer;

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   trainer = bn_lm_trainer_new( &lm, &setup );
   if( trainer == NULL )
      return 1;

   printf( "%ld steps done\n", bn_lm_trainer_done( trainer ) );
   bn_lm_trainer_free( trainer );
   free( p );

   return 0;
}
