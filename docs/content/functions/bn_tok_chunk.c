/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_chunk
 *
 * $ARGUMENTS$
 * `text` - the text.
 * `pos` - the place where the chunk starts.
 * `size` - the number of bytes of the whole text.
 *
 * $RETURNS$
 * bn_tok_chunk() returns the number of bytes of the chunk, and 0 when `pos` is at the end of the text.
 *
 * $DESCRIPTION$
 * bn_tok_chunk() cuts a text into pieces which the tokens never cross. A chunk is a row of letters, of digits, of spaces or of other signs, and a single space goes together with what stands after it. All bytes outside ASCII count as letters, so Polish words stay whole. A chunk has at most `BN_TOK_MAX_CHUNK` bytes.
 *
 * bn_tok_train() and bn_tok_encode() cut the text with this function. A program can use it to see how a text will be divided.
 *
 * $SEEALSO$
 * bn_tok_encode, bn_tok_train
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <string.h>

int main( void )
{
   const char *text = "to be, or not 22";
   size_t      size = strlen( text );

   for( size_t pos = 0; pos < size; )
   {
      size_t n = bn_tok_chunk( text, pos, size );

      printf( "[%.*s]\n", ( int ) n, text + pos );
      pos += n;
   }

   return 0;
}
