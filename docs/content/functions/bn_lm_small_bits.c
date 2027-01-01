/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_small_bits
 *
 * $ARGUMENTS$
 * `s` - a model loaded by bn_lm_small_load().
 * `ids` - the tokens of the text.
 * `count` - how many tokens there are, at least 2.
 *
 * $RETURNS$
 * bn_lm_small_bits() returns the number of bits of the whole text, or -1 when `count` is less than 2.
 *
 * $DESCRIPTION$
 * bn_lm_small_bits() scores a packed model in the same way as bn_lm_bits_carried(): it reads the text from a state of zeros and never sets the state to zero on the way. Compared with the result of the original model it shows what the rounding costs.
 *
 * $NOTES$
 * The text that was being read with bn_lm_small_feed() is lost.
 *
 * $SEEALSO$
 * bn_lm_bits_carried, bn_lm_save_packed
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( void )
{
   bn_lm        lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_rng       rng;
   real        *p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   const char  *text = "to be or not to be, that is the question";
   bn_token     ids[ 64 ];
   long         count = ( long ) strlen( text );
   bn_lm_small *s;

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];
   bn_rng_seed( &rng, 1 );
   bn_lm_init( &lm, &rng, p );
   if( bn_lm_save_packed( &lm, p, 8, "example.model", NULL ) == 0 )
      return 1;
   s = bn_lm_small_load( "example.model", NULL );
   if( s == NULL )
      return 1;

   printf( "%.3f %.3f\n", bn_lm_bits_carried( &lm, p, ids, count ), bn_lm_small_bits( s, ids, count ) );
   bn_lm_small_free( s );
   free( p );

   return 0;
}
