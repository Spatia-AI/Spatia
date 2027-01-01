/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_cache_new
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `size` - the number of places that the cache remembers, at least 1.
 * `theta` - how much more the similar places count than the others, 0 or more. With 0 all places count the same.
 * `lambda` - the part of the probability given to the cache, from 0 to less than 1.
 *
 * $RETURNS$
 * bn_lm_cache_new() returns an empty cache, or `NULL` when one of the numbers is out of its range. Without memory the program ends, as in bn_alloc().
 *
 * $DESCRIPTION$
 * bn_lm_cache_new() gives a model a memory of the exact words it has just read. For each of the last `size` places of the text the cache keeps the numbers of bn_lm_read() and the token that came next. When the model comes to a similar place, those tokens become more probable. Names and rare words that occurred in the text are then easier to repeat.
 *
 * Nothing is trained, and the cache works with any finished model. Choose `theta` and `lambda` with bn_lm_bits_cache() on a text that the model has not seen. The cache is given to bn_lm_reply_cache() or bn_lm_reply_style().
 *
 * $NOTES$
 * A cache fits only models with the same number of tokens and the same width of the readout. With another model the writing functions leave it out.
 *
 * $SEEALSO$
 * bn_lm_reply_cache, bn_lm_cache_clear, bn_lm_cache_free, bn_lm_bits_cache
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_lm        lm = { .V = BN_TOKENS, .D = 16, .H = 32, .limit = 0.9, .memory = 8, .groups = 4 };
   bn_lm_cache *cache = bn_lm_cache_new( &lm, 2000, 0.1, 0.1 );

   printf( "%s\n", cache ? "The cache is ready" : "Wrong numbers" );
   bn_lm_cache_free( cache );

   return 0;
}
