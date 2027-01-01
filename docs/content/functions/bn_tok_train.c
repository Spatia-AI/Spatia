/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_train
 *
 * $ARGUMENTS$
 * `tok` - the dictionary. Its old rules are removed.
 * `text` - the text from which the rules are learned.
 * `size` - the number of bytes of the text.
 * `vocab` - the number of tokens the dictionary should have, together with the 256 single bytes.
 *
 * $RETURNS$
 * bn_tok_train() returns the number of rules learned, or -1 when there is not enough memory.
 *
 * $DESCRIPTION$
 * bn_tok_train() makes a dictionary that suits a text. It finds the pair of tokens that stands next to each other most often, joins it into a new token, and repeats this until the dictionary has `vocab` tokens. Common parts of words get tokens of their own, and a text then needs fewer tokens.
 *
 * The learning stops earlier when no pair occurs at least twice, so the result may be smaller than asked for. `vocab` above `BN_TOK_MAX_VOCAB` is cut to that number. The same text always gives the same dictionary.
 *
 * $NOTES$
 * Save the dictionary with bn_tok_save() and keep it together with the model. A model trained with one dictionary is useless with another.
 *
 * $SEEALSO$
 * bn_tok_save, bn_tok_encode, bn_text_load
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <string.h>

int main( void )
{
   const char *text = "to be or not to be, to be or not to be";
   bn_tok     *tok = bn_tok_new();

   if( tok == NULL || bn_tok_train( tok, text, strlen( text ), 270 ) < 0 )
      return 1;

   printf( "%d tokens\n", bn_tok_vocab( tok ) );
   bn_tok_free( tok );

   return 0;
}
