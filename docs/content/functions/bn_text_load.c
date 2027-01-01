/*
 * $DOC$
 *
 * $NAME$
 * bn_text_load
 *
 * $ARGUMENTS$
 * `file` - the name of the file.
 * `count` - receives the number of bytes of the text, or 0 when nothing was read.
 *
 * $RETURNS$
 * bn_text_load() returns the bytes of the text, or `NULL` when the file cannot be read or is empty, and when there is not enough memory. The program releases them with `free()`.
 *
 * $DESCRIPTION$
 * bn_text_load() reads a whole file into memory. Ends of lines of Windows, `CR LF`, become a single `LF`, so the same text gives the same tokens on every system. `count` is then less than the length of the file.
 *
 * To get the text at once as tokens of a model, use bn_text_tokens().
 *
 * $NOTES$
 * There is no zero byte at the end, so the text is not a string of C. Its end is known only from `count`.
 *
 * $SEEALSO$
 * bn_text_tokens, bn_tok_encode, bn_tok_train
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( int argc, char **argv )
{
   long           count;
   unsigned char *text = bn_text_load( argc > 1 ? argv[ 1 ] : "README.md", &count );

   if( text == NULL )
   {
      printf( "The file cannot be read\n" );
      return 1;
   }
   printf( "%ld bytes\n", count );
   free( text );

   return 0;
}
