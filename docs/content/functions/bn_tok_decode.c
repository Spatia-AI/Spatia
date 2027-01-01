/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_decode
 *
 * $ARGUMENTS$
 * `tok` - the dictionary.
 * `ids` - the numbers of the tokens.
 * `count` - how many tokens there are.
 * `size` - receives the number of bytes of the text.
 *
 * $RETURNS$
 * bn_tok_decode() returns the text, or `NULL` when a number is not a token of the dictionary or there is not enough memory. The program releases it with `free()`.
 *
 * $DESCRIPTION$
 * bn_tok_decode() turns tokens back into a text, the opposite of bn_tok_encode(). A zero byte is added after the text, so a text without zero bytes can be used as a string of C. `size` does not count it.
 *
 * One token may be only a part of a letter, because tokens are made of bytes, and a letter outside ASCII has several bytes in UTF-8. Decode the whole text together, or wait for the rest of the letter before showing it.
 *
 * $SEEALSO$
 * bn_tok_encode, bn_tok_rule
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( void )
{
   bn_tok *tok = bn_tok_new();
   int     ids[ 3 ] = { 256, 'c', 256 };
   size_t  size;
   char   *text;

   if( tok == NULL )
      return 1;

   bn_tok_add_rule( tok, 'a', 'b' );
   text = bn_tok_decode( tok, ids, 3, &size );
   if( text )
      printf( "%s\n", text );
   free( text );
   bn_tok_free( tok );

   return 0;
}
