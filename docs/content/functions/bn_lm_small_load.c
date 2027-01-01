/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_small_load
 *
 * $ARGUMENTS$
 * `file` - the name of a file written by bn_lm_save_packed().
 * `lm` - receives the sizes of the model, or `NULL` when they are not needed.
 *
 * $RETURNS$
 * bn_lm_small_load() returns the packed model, or `NULL` when the file cannot be read, is damaged or is not packed, and when there is not enough memory. The program releases it with bn_lm_small_free().
 *
 * $DESCRIPTION$
 * bn_lm_small_load() loads a model and leaves its weights packed, with 8 or 16 bits each. bn_lm_load() reads the same file, but turns every weight into a `real` and needs several times more memory.
 *
 * A packed model is a closed whole with its own state. It can read a text with bn_lm_small_feed(), write with bn_lm_small_reply_style() and be scored with bn_lm_small_bits(). It cannot be trained or changed.
 *
 * $NOTES$
 * A model holds one state, so two threads must not use the same one. A file written by bn_lm_save() is not accepted here.
 *
 * $SEEALSO$
 * bn_lm_save_packed, bn_lm_small_free, bn_lm_small_feed, bn_lm_load
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_lm        lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng       rng;
   real        *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   bn_lm_small *s;

   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   if( bn_lm_save_packed( &lm, p, 8, "example.model", NULL ) == 0 )
      return 1;
   s = bn_lm_small_load( "example.model", NULL );
   if( s == NULL )
      return 1;

   printf( "%lld bytes in memory\n", ( long long ) bn_lm_small_bytes( s ) );
   bn_lm_small_free( s );
   free( p );

   return 0;
}
