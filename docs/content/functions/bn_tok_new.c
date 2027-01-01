/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_new
 *
 * $RETURNS$
 * bn_tok_new() returns a new dictionary, or `NULL` when there is not enough memory.
 *
 * $DESCRIPTION$
 * bn_tok_new() makes a dictionary that knows only the 256 single bytes, so any text can already be written with it, one token for each byte. Longer tokens come from rules, and every rule joins two tokens into a new one.
 *
 * Rules are learned from a text with bn_tok_train(), read from a file with bn_tok_load(), or added one by one with bn_tok_add_rule().
 *
 * $SEEALSO$
 * bn_tok_free, bn_tok_train, bn_tok_load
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

   printf( "%d tokens\n", bn_tok_vocab( tok ) );
   bn_tok_free( tok );

   return 0;
}
