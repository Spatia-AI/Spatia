/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_checksum
 *
 * $ARGUMENTS$
 * `tok` - the dictionary.
 *
 * $RETURNS$
 * bn_tok_checksum() returns a number computed from all the rules in their order.
 *
 * $DESCRIPTION$
 * bn_tok_checksum() tells whether two dictionaries are the same. Equal dictionaries have equal sums, and different ones have, in practice, different sums. bn_tok_vocab() compares only the number of tokens, and two dictionaries made from different texts often have the same.
 *
 * Keep the sum next to the results of a training to know later which dictionary was used.
 *
 * $NOTES$
 * The sum finds mistakes and not forgery.
 *
 * $SEEALSO$
 * bn_tok_vocab, bn_tok_load
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_tok *a = bn_tok_new();
   bn_tok *b = bn_tok_new();

   if( a == NULL || b == NULL )
      return 1;

   bn_tok_add_rule( a, 'a', 'b' );
   bn_tok_add_rule( b, 'b', 'a' );
   printf( "%d\n", bn_tok_checksum( a ) == bn_tok_checksum( b ) );
   bn_tok_free( a );
   bn_tok_free( b );

   return 0;
}
