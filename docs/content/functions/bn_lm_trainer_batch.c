/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_trainer_batch
 *
 * $ARGUMENTS$
 * `trainer` - a trainer made by bn_lm_trainer_new().
 * `fn` - the function that computes the windows, or `NULL` to let the library do it again.
 * `cargo` - a pointer of the program, given to `fn` without a change.
 *
 * $RETURNS$
 * bn_lm_trainer_batch() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_trainer_batch() lets a program compute the loss and the gradient somewhere else, for example on a graphics card. bn_lm_trainer_step() still draws the windows, cuts the gradient and makes the step of Adam.
 *
 * `fn` receives the parameters, the tokens, the places `at` where the windows begin, their number `batch`, their length `L` and room for the gradient. It returns the sum of the losses of all the windows, as natural logarithms, and leaves in `grad` the sum of their gradients. The library divides both by the number of windows.
 *
 * $NOTES$
 * `grad` holds the numbers of the previous step, so `fn` has to set it to zero first. The warm-up and the dropout of the setup are then the work of `fn` too, and bn_lm_drop_seed() and bn_lm_keep() help to do the dropout in the same way.
 *
 * $SEEALSO$
 * bn_lm_trainer_update, bn_lm_trainer_step, bn_lm_drop_seed, bn_lm_keep
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
   bn_lm_run *run;
   int64_t    size;
} work;

static double windows( void *cargo, const real *p, const bn_token *ids, const long *at, int batch, int L, real *grad )
{
   work  *w = cargo;
   double loss = 0;

   memset( grad, 0, sizeof( real ) * ( size_t ) w->size );
   for( int i = 0; i < batch; ++i )
      loss += bn_lm_loss( w->run, p, ids + at[ i ], L, grad );

   return loss;
}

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
   work           w;

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   trainer = bn_lm_trainer_new( &lm, &setup );
   w.run = bn_lm_run_new( &lm, setup.L );
   w.size = bn_lm_size( &lm );
   if( trainer == NULL || w.run == NULL )
      return 1;

   bn_lm_trainer_batch( trainer, windows, &w );
   printf( "%.3f\n", bn_lm_trainer_step( trainer, p, ids, count, &rng ) );
   bn_lm_run_free( w.run );
   bn_lm_trainer_free( trainer );
   free( p );

   return 0;
}
