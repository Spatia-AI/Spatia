/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_encode
 *
 * $ARGUMENTS$
 * `tok` - the dictionary.
 * `text` - the text, any bytes.
 * `size` - the number of bytes of the text.
 * `count` - receives the number of tokens.
 *
 * $RETURNS$
 * bn_tok_encode() returns the numbers of the tokens, or `NULL` when there is not enough memory. The program releases them with `free()`. An empty text gives a pointer and `count` 0.
 *
 * $DESCRIPTION$
 * bn_tok_encode() turns a text into the numbers that a model reads. Each chunk of the text, as cut by bn_tok_chunk(), starts as single bytes, and the rules of the dictionary join them in the order in which they were learned. Any text can be encoded, also one with signs the dictionary has never seen, and bn_tok_decode() gives back exactly the same bytes.
 *
 * To read a whole file as tokens, use bn_text_tokens().
 *
 * $NOTES$
 * The numbers are of the type `int`, while functions such as bn_lm_loss() read `bn_token`.
 *
 * $SEEALSO$
 * bn_tok_decode, bn_tok_chunk, bn_text_tokens
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main( void )
{
   const char *text = "abcab";
   bn_tok     *tok = bn_tok_new();
   size_t      count;
   int        *ids;

   if( tok == NULL )
      return 1;

   bn_tok_add_rule( tok, 'a', 'b' );
   ids = bn_tok_encode( tok, text, strlen( text ), &count );
   for( size_t i = 0; ids && i < count; ++i )
      printf( "%d\n", ids[ i ] );
   free( ids );
   bn_tok_free( tok );

   return 0;
}
