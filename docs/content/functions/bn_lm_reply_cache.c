/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_reply_cache
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `run` - a run made by bn_lm_run_new(). A `maxL` of 1 is enough.
 * `prob` - room for `lm.V` numbers, used for the work.
 * `tok` - the dictionary of the model, or `NULL` for a model of single bytes.
 * `prompt` - the beginning of the text, in UTF-8.
 * `promptSize` - the number of its bytes.
 * `most` - the greatest number of tokens to be written.
 * `piece` - the function called with every new piece of the text, or `NULL`, as in bn_lm_reply_pieces().
 * `cargo` - a pointer of the program, given to `piece` without a change.
 * `cache` - a cache made by bn_lm_cache_new(), or `NULL` for none.
 * `size` - receives the number of bytes of the new text.
 *
 * $RETURNS$
 * bn_lm_reply_cache() returns the new text. The program releases it with `free()`.
 *
 * $DESCRIPTION$
 * bn_lm_reply_cache() writes as bn_lm_reply_pieces(), and the cache raises the probability of tokens that came after similar places. The places of the beginning and of the new text are added to the cache while they are read, and the oldest ones are forgotten when it is full.
 *
 * The cache keeps its places for the next call. The state of the model starts anew each time, so the cache is then the only trace of earlier texts.
 *
 * $SEEALSO$
 * bn_lm_cache_new, bn_lm_cache_clear, bn_lm_reply_pieces, bn_lm_reply_style
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( int argc, char **argv )
{
   bn_lm        lm;
   real        *p;
   bn_lm_run   *run;
   real        *prob;
   bn_tok      *tok = bn_tok_new();
   const char  *prompt = "It was";
   char        *text;
   long         size;
   bn_lm_cache *cache;

   if( argc < 3 || tok == NULL || !bn_tok_load( tok, argv[ 2 ] ) ||
       ( p = bn_lm_load( &lm, argv[ 1 ] ) ) == NULL || lm.V != bn_tok_vocab( tok ) )
   {
      printf( "Give the file of a model and the file of its dictionary\n" );
      return 1;
   }
   bn_text_console();
   run = bn_lm_run_new( &lm, 1 );
   prob = bn_alloc( ( size_t ) lm.V, sizeof( real ) );

   cache = bn_lm_cache_new( &lm, 2000, 0.1, 0.1 );
   text = bn_lm_reply_cache( &lm, p, run, prob, tok, prompt, ( long ) strlen( prompt ), 60, NULL, NULL, cache, &size );
   bn_lm_cache_free( cache );
   printf( "%s%s\n", prompt, text );
   free( text );
   free( prob );
   bn_lm_run_free( run );
   free( p );
   bn_tok_free( tok );

   return 0;
}
