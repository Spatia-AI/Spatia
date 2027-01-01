/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_cache_free
 *
 * $ARGUMENTS$
 * `cache` - the cache, or `NULL`.
 *
 * $RETURNS$
 * bn_lm_cache_free() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_cache_free() releases a cache. With `NULL` it does nothing, so the result of bn_lm_cache_new() can be given here without checking.
 *
 * $SEEALSO$
 * bn_lm_cache_new, bn_lm_cache_clear
 *
 * $DOCEND$
 */

#include "spatia.h"

int main( void )
{
   bn_lm        lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_lm_cache *cache = bn_lm_cache_new( &lm, 100, 0.1, 0.1 );

   bn_lm_cache_free( cache );

   return 0;
}
