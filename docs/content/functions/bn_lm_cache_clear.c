/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_cache_clear
 *
 * $ARGUMENTS$
 * `cache` - the cache, or `NULL`.
 *
 * $RETURNS$
 * bn_lm_cache_clear() returns no value.
 *
 * $DESCRIPTION$
 * bn_lm_cache_clear() makes a cache forget all its places. Its size, `theta` and `lambda` stay.
 *
 * The writing functions never clear a cache by themselves, so that it can remember the earlier messages of a conversation. Call this function when a new conversation or another text begins.
 *
 * $SEEALSO$
 * bn_lm_cache_new, bn_lm_reply_cache
 *
 * $DOCEND$
 */

#include "spatia.h"

int main( void )
{
   bn_lm        lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_lm_cache *cache = bn_lm_cache_new( &lm, 100, 0.1, 0.1 );

   bn_lm_cache_clear( cache );
   bn_lm_cache_free( cache );

   return 0;
}
