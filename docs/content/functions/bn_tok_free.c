/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_free
 *
 * $ARGUMENTS$
 * `tok` - the dictionary, or `NULL`.
 *
 * $RETURNS$
 * bn_tok_free() returns no value.
 *
 * $DESCRIPTION$
 * bn_tok_free() releases a dictionary. Tokens and texts returned by bn_tok_encode() and bn_tok_decode() are separate, and the program releases them with `free()`. With `NULL` the function does nothing.
 *
 * $SEEALSO$
 * bn_tok_new
 *
 * $DOCEND$
 */

#include "spatia.h"

int main( void )
{
   bn_tok *tok = bn_tok_new();

   bn_tok_free( tok );

   return 0;
}
