/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_trainer_load
 *
 * $ARGUMENTS$
 * `trainer` - a new trainer with the same model and the same setup as the saved one.
 * `p` - receives the parameters of the model.
 * `rng` - receives the place of the generator.
 * `id` - the number given to bn_lm_trainer_save().
 * `count` - the number of tokens of the text.
 * `file` - the name of the file.
 *
 * $RETURNS$
 * bn_lm_trainer_load() returns 1 when the state was loaded, 0 when the file cannot be opened, and -1 when it is damaged or comes from another training. With 0 and -1 nothing is changed.
 *
 * $DESCRIPTION$
 * bn_lm_trainer_load() goes on with a training that was stopped. After it the next bn_lm_trainer_step() does what it would have done without the break. A program can call it always at the start: 0 means that there is nothing to go on with, and the training begins from bn_lm_init().
 *
 * The sizes of the model, `id`, `count`, and the fields `L`, `batch`, `steps`, `lr` and `clip` of the setup have to be the same as before.
 *
 * $NOTES$
 * The fields `drop`, `decay`, `matrices`, `warm` and `rise` are not written in the file, so they are not checked. Give the same ones as before.
 *
 * A state is read only by a library built with the same `REAL` as the one that wrote it.
 *
 * $SEEALSO$
 * bn_lm_trainer_save, bn_lm_trainer_done, bn_lm_init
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
   int            loaded;

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   trainer = bn_lm_trainer_new( &lm, &setup );
   if( trainer == NULL )
      return 1;

   loaded = bn_lm_trainer_load( trainer, p, &rng, 1, count, "example.state" );
   if( loaded < 0 )
      printf( "The file comes from another training\n" );
   else
      printf( "Going on after %ld steps\n", bn_lm_trainer_done( trainer ) );
   bn_lm_trainer_free( trainer );
   free( p );

   return 0;
}
