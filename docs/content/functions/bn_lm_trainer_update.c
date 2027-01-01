/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_trainer_update
 *
 * $ARGUMENTS$
 * `trainer` - a trainer made by bn_lm_trainer_new().
 * `fn` - the function that changes the parameters, or `NULL` to let the library do it again.
 * `cargo` - a pointer of the program, given to `fn` without a change.
 *
 * $RETURNS$
 * bn_lm_trainer_update() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_trainer_update() lets a program also do the second half of a step by itself. It is meant for a graphics card, on which the parameters and the gradient can stay all the time and do not have to be copied after every step.
 *
 * `fn` receives the parameters, the state of Adam, the rate of learning for this step and `last`, which is 1 when the planned number of steps has been reached. It has to do all that the library would do: divide the gradient by the number of windows, cut it, apply the weight decay, make the step of Adam and keep the blocks W_j under the limit, exactly so in the last step.
 *
 * $NOTES$
 * `fn` works only together with a function given to bn_lm_trainer_batch(). Alone it is not called. It does not receive the gradient, so both functions have to keep it in their `cargo`.
 *
 * `adam->t` has to grow by 1 in every step, as bn_adam_step() does, or bn_lm_trainer_load() will not accept the saved state.
 *
 * $SEEALSO$
 * bn_lm_trainer_batch, bn_clamp_norm, bn_adam_step, bn_lm_clamp, bn_lm_clamp_exact
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
   const bn_lm *lm;
   bn_lm_run   *run;
   real        *grad;
   int          batch;
} work;

static double windows( void *cargo, const real *p, const bn_token *ids, const long *at, int batch, int L, real *grad )
{
   work  *w = cargo;
   double loss = 0;

   ( void ) grad;
   memset( w->grad, 0, sizeof( real ) * ( size_t ) bn_lm_size( w->lm ) );
   for( int i = 0; i < batch; ++i )
      loss += bn_lm_loss( w->run, p, ids + at[ i ], L, w->grad );

   return loss;
}

static void update( void *cargo, real *p, bn_adam *adam, double rate, int last )
{
   work *w = cargo;

   for( int64_t i = 0; i < adam->n; ++i )
      w->grad[ i ] /= w->batch;

   bn_clamp_norm( w->grad, adam->n, bn_norm( w->grad, adam->n, 2 ), 1 );
   bn_adam_step( adam, p, w->grad, rate, 0 );
   if( last )
      bn_lm_clamp_exact( w->lm, p );
   else
      bn_lm_clamp( w->lm, p );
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
   w.lm = &lm;
   w.run = bn_lm_run_new( &lm, setup.L );
   w.grad = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   w.batch = setup.batch;
   if( trainer == NULL || w.run == NULL )
      return 1;

   bn_lm_trainer_batch( trainer, windows, &w );
   bn_lm_trainer_update( trainer, update, &w );
   printf( "%.3f\n", bn_lm_trainer_step( trainer, p, ids, count, &rng ) );
   bn_lm_run_free( w.run );
   free( w.grad );
   bn_lm_trainer_free( trainer );
   free( p );

   return 0;
}
