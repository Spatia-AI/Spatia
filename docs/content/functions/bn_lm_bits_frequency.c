/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_bits_frequency
 *
 * $ARGUMENTS$
 * `ids` - the tokens of the text.
 * `count` - how many tokens there are, at least 2.
 *
 * $RETURNS$
 * bn_lm_bits_frequency() returns the number of bits of the text, or -1 when `count` is less than 2.
 *
 * $DESCRIPTION$
 * bn_lm_bits_frequency() gives a score to compare with. It is the result of the simplest model, one that knows how often every token occurs in this very text and does not look at what stands before it.
 *
 * A trained model has to get fewer bits in bn_lm_bits() than this one. If it does not, it has not learned anything about the order of the tokens.
 *
 * $SEEALSO$
 * bn_lm_bits, bn_text_tokens
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <string.h>

int main( void )
{
   const char *text = "to be or not to be, that is the question";
   bn_token    ids[ 64 ];
   long        count = ( long ) strlen( text );

   for( long i = 0; i < count; ++i )
      ids[ i ] = ( unsigned char ) text[ i ];

   printf( "%.3f bits per token\n", bn_lm_bits_frequency( ids, count ) / ( double )( count - 1 ) );

   return 0;
}
