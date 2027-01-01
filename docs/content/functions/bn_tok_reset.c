/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_reset
 *
 * $ARGUMENTS$
 * `tok` - the dictionary.
 *
 * $RETURNS$
 * bn_tok_reset() returns no value.
 *
 * $DESCRIPTION$
 * bn_tok_reset() removes all rules, and the dictionary again knows only the 256 single bytes, as after bn_tok_new(). The memory is kept for new rules.
 *
 * bn_tok_train() calls it by itself. It is needed only before rules are added anew with bn_tok_add_rule().
 *
 * $SEEALSO$
 * bn_tok_new, bn_tok_train, bn_tok_add_rule
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   bn_tok *tok = bn_tok_new();

   if( tok == NULL )
      return 1;

   bn_tok_add_rule( tok, 'a', 'b' );
   bn_tok_reset( tok );
   printf( "%d rules\n", bn_tok_rules( tok ) );
   bn_tok_free( tok );

   return 0;
}
