/*
 * $DOC$
 *
 * $NAME$
 * bn_tok_save
 *
 * $ARGUMENTS$
 * `tok` - the dictionary.
 * `file` - the name of the file.
 *
 * $RETURNS$
 * bn_tok_save() returns 1 when the dictionary was saved, and 0 when it was not. The previous file is then left as it was.
 *
 * $DESCRIPTION$
 * bn_tok_save() writes the rules to a small text file. The first line names the format, the second gives the number of rules, and every next line holds the two tokens of one rule. The file is the same for `float` and `double` and on every system.
 *
 * The file goes through bn_temp_open(), so a stopped program does not leave half of a dictionary.
 *
 * $SEEALSO$
 * bn_tok_load, bn_tok_train, bn_temp_open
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
   printf( "%s\n", bn_tok_save( tok, "example.bpe" ) ? "Saved" : "Not saved" );
   bn_tok_free( tok );

   return 0;
}
