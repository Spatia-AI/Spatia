/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_load
 *
 * $ARGUMENTS$
 * `tok` - the dictionary that receives the rules. Its old rules are replaced.
 * `file` - the name of a file written by bn_tok_save().
 *
 * $RETURNS$
 * bn_tok_load() returns 1 when the dictionary was loaded. It returns 0 when the file cannot be read or is not a right dictionary, and `tok` then stays as it was.
 *
 * $DESCRIPTION$
 * bn_tok_load() reads a dictionary made earlier with bn_tok_train(). The whole file is checked: the name of the format, the number of rules and every pair.
 *
 * A model and its dictionary are two files. After loading both, check that bn_tok_vocab() equals `lm.V`.
 *
 * $SEEALSO$
 * bn_tok_save, bn_tok_vocab, bn_lm_load
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( int argc, char **argv )
{
   bn_tok *tok = bn_tok_new();

   if( tok == NULL || argc < 2 || !bn_tok_load( tok, argv[ 1 ] ) )
   {
      printf( "Give the file of a dictionary\n" );
      bn_tok_free( tok );
      return 1;
   }
   printf( "%d tokens\n", bn_tok_vocab( tok ) );
   bn_tok_free( tok );

   return 0;
}
