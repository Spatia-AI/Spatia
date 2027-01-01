/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_trainer_save
 *
 * $ARGUMENTS$
 * `trainer` - the trainer.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `rng` - the generator used by bn_lm_trainer_step().
 * `id` - a number chosen by the program, for example one that stands for the text and the dictionary.
 * `count` - the number of tokens of the text.
 * `file` - the name of the file.
 *
 * $RETURNS$
 * bn_lm_trainer_save() returns 1 when the state was saved, and 0 when it was not. The previous file is then left as it was.
 *
 * $DESCRIPTION$
 * bn_lm_trainer_save() writes everything that is needed to go on with a training later: the parameters, the state of Adam, the number of steps done and the place of the generator. Call it every some number of steps, so that a break in the power does not waste the work.
 *
 * The file is about three times larger than the model and is meant only for training. For using the model save it with bn_lm_save(). `id` and `count` are checked by bn_lm_trainer_load(), so that the training does not go on with another text by mistake.
 *
 * $SEEALSO$
 * bn_lm_trainer_load, bn_lm_save, bn_temp_open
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

   bn_lm_trainer_step( trainer, p, ids, count, &rng );
   if( bn_lm_trainer_save( trainer, p, &rng, 1, count, "example.state" ) )
      printf( "Saved after %ld steps\n", bn_lm_trainer_done( trainer ) );
   bn_lm_trainer_free( trainer );
   free( p );

   return 0;
}
