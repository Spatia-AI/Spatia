/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_trainer_step
 *
 * $ARGUMENTS$
 * `trainer` - a trainer made by bn_lm_trainer_new().
 * `p` - the parameters of the model. They are changed.
 * `ids` - the tokens of the text to learn from.
 * `count` - how many tokens there are, more than `L` of the setup.
 * `rng` - the generator that chooses the windows.
 *
 * $RETURNS$
 * bn_lm_trainer_step() returns the mean loss of this step in bits per token, measured before the change of the parameters. It returns -1 when the text is too short.
 *
 * $DESCRIPTION$
 * bn_lm_trainer_step() teaches the model a little. It draws `batch` windows from random places of the text, computes their loss and gradient, cuts the gradient to `clip`, makes one step of Adam and keeps the blocks W_j under the limit with bn_lm_clamp(). In the last of the planned steps bn_lm_clamp_exact() is used.
 *
 * A program calls it in a loop until bn_lm_trainer_done() reaches the planned number. The loss of a single step jumps up and down, because every step reads other windows, so look at the mean of many steps.
 *
 * $SEEALSO$
 * bn_lm_trainer_new, bn_lm_trainer_done, bn_lm_bits, bn_text_tokens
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

   while( bn_lm_trainer_done( trainer ) < setup.steps )
   {
      double bits = bn_lm_trainer_step( trainer, p, ids, count, &rng );

      if( bn_lm_trainer_done( trainer ) % 20 == 0 )
         printf( "%ld: %.3f\n", bn_lm_trainer_done( trainer ), bits );
   }
   bn_lm_trainer_free( trainer );
   free( p );

   return 0;
}
