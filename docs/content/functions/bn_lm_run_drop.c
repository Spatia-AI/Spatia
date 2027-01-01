/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_run_drop
 *
 * $ARGUMENTS$
 * `run` - a run made by bn_lm_run_new().
 * `rate` - the part of the numbers to be switched off, from 0 for none to 0.9. Larger values are cut to 0.9.
 * `seed` - the number from which it is drawn what is switched off.
 *
 * $RETURNS$
 * bn_lm_run_drop() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_run_drop() turns on the dropout, which keeps a model from learning its text by heart. In each bn_lm_loss() and bn_lm_loss_warm() after it some numbers of the tokens and of the middle layer are replaced by 0, and the others are made larger to even it out.
 *
 * The same seed switches off the same numbers, so a new seed has to be given before every window. bn_lm_drop_seed() makes such seeds. With `rate` 0 the dropout is off again. Reading and writing with bn_lm_feed(), bn_lm_next() and bn_lm_reply() never use it.
 *
 * $NOTES$
 * Turn the dropout off before the loss is measured on a text for checking.
 *
 * $SEEALSO$
 * bn_lm_loss, bn_lm_drop_seed, bn_lm_keep
 *
 * $DOCEND$
 */

#include "spatia.h"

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
   bn_lm_run  *run = bn_lm_run_new( &lm, 16 );

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   bn_lm_run_drop( run, 0.1, bn_lm_drop_seed( 0, 0, 0 ) );
   printf( "With dropout %.4f\n", bn_lm_loss( run, p, ids, 16, NULL ) );
   bn_lm_run_drop( run, 0, 0 );
   printf( "Without it %.4f\n", bn_lm_loss( run, p, ids, 16, NULL ) );
   bn_lm_run_free( run );
   free( p );

   return 0;
}
