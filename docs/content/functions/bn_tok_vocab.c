/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_vocab
 *
 * $ARGUMENTS$
 * `tok` - the dictionary.
 *
 * $RETURNS$
 * bn_tok_vocab() returns the number of tokens, which is 256 for the single bytes and one more for every rule.
 *
 * $DESCRIPTION$
 * bn_tok_vocab() gives the size of the dictionary. Tokens have numbers from 0 to this size less 1, so it is also the number of probabilities that a model computes, `lm.V`.
 *
 * A model works only with the dictionary with which it was trained. The same number of tokens does not yet prove that it is the same dictionary, but a different one proves that it is not.
 *
 * $SEEALSO$
 * bn_tok_rules, bn_tok_checksum, bn_lm_load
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
   printf( "%d tokens\n", bn_tok_vocab( tok ) );
   bn_tok_free( tok );

   return 0;
}
