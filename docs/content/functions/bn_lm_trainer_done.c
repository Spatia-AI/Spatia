/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_trainer_done
 *
 * $ARGUMENTS$
 * `trainer` - a trainer made by bn_lm_trainer_new().
 *
 * $RETURNS$
 * bn_lm_trainer_done() returns the number of steps done so far, together with those from before bn_lm_trainer_load().
 *
 * $DESCRIPTION$
 * bn_lm_trainer_done() tells how far the training is. Use it as the condition of the loop and not a counter of your own, and a training that was stopped and loaded again will do only the steps that are left.
 *
 * $SEEALSO$
 * bn_lm_trainer_step, bn_lm_trainer_load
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
   printf( "%ld of %ld\n", bn_lm_trainer_done( trainer ), setup.steps );
   bn_lm_trainer_free( trainer );
   free( p );

   return 0;
}
