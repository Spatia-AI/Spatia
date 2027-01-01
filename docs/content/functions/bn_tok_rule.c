/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_rule
 *
 * $ARGUMENTS$
 * `tok` - the dictionary.
 * `i` - the number of the rule, from 0 to bn_tok_rules() less 1.
 * `a` - receives the first token of the pair.
 * `b` - receives the second token of the pair.
 *
 * $RETURNS$
 * bn_tok_rule() returns 1, or 0 when there is no such rule. `a` and `b` are then left as they were.
 *
 * $DESCRIPTION$
 * bn_tok_rule() shows of which two tokens a longer one is made. Rule `i` makes the token with the number `256 + i`. The rules are in the order in which they were learned, so the first ones join the most common pairs.
 *
 * To get the whole text of a token, give its number to bn_tok_decode().
 *
 * $SEEALSO$
 * bn_tok_rules, bn_tok_add_rule, bn_tok_decode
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
   int         a, b;

   if( tok == NULL )
      return 1;

   bn_tok_train( tok, text, strlen( text ), 300 );
   for( int i = 0; bn_tok_rule( tok, i, &a, &b ); ++i )
      printf( "%d = %d + %d\n", 256 + i, a, b );
   bn_tok_free( tok );

   return 0;
}
