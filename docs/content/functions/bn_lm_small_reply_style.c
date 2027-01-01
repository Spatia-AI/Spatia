/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_small_reply_style
 *
 * $ARGUMENTS$
 * `s` - a model loaded by bn_lm_small_load().
 * `prob` - room for `V` numbers, used for the work.
 * `tok` - the dictionary of the model, or `NULL` for a model of single bytes.
 * `prompt` - the beginning of the text, in UTF-8.
 * `promptSize` - the number of its bytes.
 * `most` - the greatest number of tokens to be written.
 * `piece` - the function called with every new piece of the text, or `NULL`, as in bn_lm_reply_pieces().
 * `cargo` - a pointer of the program, given to `piece` without a change.
 * `cache` - a cache made by bn_lm_cache_new(), or `NULL` for none.
 * `style` - how to write, as in bn_lm_reply_style(), or `NULL` for the most probable tokens.
 * `size` - receives the number of bytes of the new text.
 *
 * $RETURNS$
 * bn_lm_small_reply_style() returns the new text. The program releases it with `free()`.
 *
 * $DESCRIPTION$
 * bn_lm_small_reply_style() is bn_lm_reply_style() for a model that stays packed in memory. All fields of the style work in the same way.
 *
 * $SEEALSO$
 * bn_lm_reply_style, bn_lm_small_load, bn_lm_small_reply_pieces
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
   bn_lm_small *s;
   real        *prob;
   bn_tok      *tok = bn_tok_new();
   const char  *prompt = "It was";
   char        *text;
   long         size;
   bn_lm_style  style = { 0 };

   if( argc < 3 || tok == NULL || !bn_tok_load( tok, argv[ 2 ] ) ||
       ( s = bn_lm_small_load( argv[ 1 ], &lm ) ) == NULL || lm.V != bn_tok_vocab( tok ) )
   {
      printf( "Give the file of a packed model and the file of its dictionary\n" );
      return 1;
   }
   bn_text_console();
   prob = bn_alloc( ( size_t ) lm.V, sizeof( real ) );

   style.temperature = 0.7;
   style.repeat = 1;
   bn_rng_seed( &style.rng, 1 );
   text = bn_lm_small_reply_style( s, prob, tok, prompt, ( long ) strlen( prompt ), 60, NULL, NULL, NULL, &style,
                                   &size );
   printf( "%s%s\n", prompt, text );
   free( text );
   free( prob );
   bn_lm_small_free( s );
   bn_tok_free( tok );

   return 0;
}
