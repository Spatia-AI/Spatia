/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_add_rule
 *
 * $ARGUMENTS$
 * `tok` - the dictionary.
 * `a` - the first token of the pair.
 * `b` - the second token of the pair.
 *
 * $RETURNS$
 * bn_tok_add_rule() returns the number of the new token. It returns -1 when `a` or `b` is not a token of the dictionary, the pair already has a rule, the dictionary has `BN_TOK_MAX_VOCAB` tokens, or there is not enough memory.
 *
 * $DESCRIPTION$
 * bn_tok_add_rule() joins two tokens into a new one. bn_tok_encode() will then put the new token wherever the two stand next to each other in one chunk of the text. Rules added earlier are applied first.
 *
 * Usually rules come from bn_tok_train(). Adding them by hand is useful for a dictionary read from a format of another program.
 *
 * $SEEALSO$
 * bn_tok_train, bn_tok_rule, bn_tok_encode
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

   printf( "%d\n", bn_tok_add_rule( tok, 'a', 'b' ) );
   printf( "%d\n", bn_tok_add_rule( tok, 256, 'c' ) );
   bn_tok_free( tok );

   return 0;
}
