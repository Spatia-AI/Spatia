/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_small_reply_pieces
 *
 * $ARGUMENTS$
 * `s` - a model loaded by bn_lm_small_load().
 * `prob` - room for `V` numbers, used for the work.
 * `tok` - the dictionary of the model, or `NULL` for a model of single bytes.
 * `prompt` - the beginning of the text, in UTF-8.
 * `promptSize` - the number of its bytes.
 * `most` - the greatest number of tokens to be written.
 * `piece` - the function called with every new piece of the text, or `NULL`. It returns 1 to go on and 0 to stop.
 * `cargo` - a pointer of the program, given to `piece` without a change.
 * `size` - receives the number of bytes of the new text.
 *
 * $RETURNS$
 * bn_lm_small_reply_pieces() returns the new text. The program releases it with `free()`.
 *
 * $DESCRIPTION$
 * bn_lm_small_reply_pieces() is bn_lm_reply_pieces() for a model that stays packed in memory. It needs no parameters and no run, because a packed model holds its own state. The text read before with the same model is forgotten.
 *
 * $SEEALSO$
 * bn_lm_reply_pieces, bn_lm_small_load, bn_lm_small_reply_style
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int show( void *cargo, const char *text, long size )
{
   ( void ) cargo;
   fwrite( text, 1, ( size_t ) size, stdout );
   fflush( stdout );

   return 1;
}

int main( int argc, char **argv )
{
   bn_lm        lm;
   bn_lm_small *s;
   real        *prob;
   bn_tok      *tok = bn_tok_new();
   const char  *prompt = "It was";
   char        *text;
   long         size;

   if( argc < 3 || tok == NULL || !bn_tok_load( tok, argv[ 2 ] ) ||
       ( s = bn_lm_small_load( argv[ 1 ], &lm ) ) == NULL || lm.V != bn_tok_vocab( tok ) )
   {
      printf( "Give the file of a packed model and the file of its dictionary\n" );
      return 1;
   }
   bn_text_console();
   prob = bn_alloc( ( size_t ) lm.V, sizeof( real ) );

   text = bn_lm_small_reply_pieces( s, prob, tok, prompt, ( long ) strlen( prompt ), 60, show, NULL, &size );
   printf( "\n" );
   free( text );
   free( prob );
   bn_lm_small_free( s );
   bn_tok_free( tok );

   return 0;
}
