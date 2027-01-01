/*
 * $DOC$
 *
 * $NAME$
 * bn_text_tokens
 *
 * $ARGUMENTS$
 * `file` - the name of the file with the text.
 * `dictionary` - the name of the file with the dictionary, or `NULL` or `"-"` for single bytes.
 * `count` - receives the number of tokens.
 * `predicted` - receives the number of bytes of the text without its first token.
 * `vocab` - receives the number of tokens of the dictionary.
 *
 * $RETURNS$
 * bn_text_tokens() returns the tokens of the text, or `NULL` when the text or the dictionary cannot be read and when there is not enough memory. The program releases them with `free()`.
 *
 * $DESCRIPTION$
 * bn_text_tokens() prepares a text for training or for scoring in one call. It does the work of bn_text_load(), bn_tok_load() and bn_tok_encode(), and gives the tokens in the type `bn_token`, which bn_lm_trainer_step() and bn_lm_bits() read.
 *
 * `predicted` is made for the score in bits per byte. A model cannot predict the first token, so the sum from bn_lm_bits() is divided by the bytes of all the others.
 *
 * $SEEALSO$
 * bn_text_load, bn_tok_encode, bn_lm_bits, bn_lm_trainer_step
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>

int main( int argc, char **argv )
{
   long      count, predicted;
   int       vocab;
   bn_token *ids = bn_text_tokens( argc > 1 ? argv[ 1 ] : "README.md", argc > 2 ? argv[ 2 ] : NULL, &count, &predicted,
                                   &vocab );

   if( ids == NULL )
   {
      printf( "The text or the dictionary cannot be read\n" );
      return 1;
   }
   printf( "%ld tokens of %d\n", count, vocab );
   free( ids );

   return 0;
}
