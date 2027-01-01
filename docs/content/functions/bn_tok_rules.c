/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_rules
 *
 * $ARGUMENTS$
 * `tok` - the dictionary.
 *
 * $RETURNS$
 * bn_tok_rules() returns the number of rules, and 0 for a new dictionary.
 *
 * $DESCRIPTION$
 * bn_tok_rules() tells how many tokens longer than one byte the dictionary has. Each rule makes one token, so the result is always bn_tok_vocab() less 256. The rules themselves are read with bn_tok_rule().
 *
 * $SEEALSO$
 * bn_tok_rule, bn_tok_vocab
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <string.h>

int main( void )
{
   const char *text = "abababab";
   bn_tok     *tok = bn_tok_new();

   if( tok == NULL )
      return 1;

   bn_tok_train( tok, text, strlen( text ), 300 );
   printf( "%d rules\n", bn_tok_rules( tok ) );
   bn_tok_free( tok );

   return 0;
}
