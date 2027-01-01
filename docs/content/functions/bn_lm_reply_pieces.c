/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_reply_pieces
 *
 * $ARGUMENTS$
 * `lm` - the sizes of the model.
 * `p` - the parameters of the model, bn_lm_size() numbers.
 * `run` - a run made by bn_lm_run_new(). A `maxL` of 1 is enough.
 * `prob` - room for `lm.V` numbers, used for the work.
 * `tok` - the dictionary of the model, or `NULL` for a model of single bytes.
 * `prompt` - the beginning of the text, in UTF-8.
 * `promptSize` - the number of its bytes.
 * `most` - the greatest number of tokens to be written.
 * `piece` - the function called with every new piece of the text, or `NULL`. It returns 1 to go on and 0 to stop.
 * `cargo` - a pointer of the program, given to `piece` without a change.
 * `size` - receives the number of bytes of the new text.
 *
 * $RETURNS$
 * bn_lm_reply_pieces() returns the whole new text, as bn_lm_reply() does. The program releases it with `free()`.
 *
 * $DESCRIPTION$
 * bn_lm_reply_pieces() writes the same text as bn_lm_reply(), but the program does not have to wait for the end. After every token `piece` receives the bytes that were added, and can show them at once.
 *
 * `piece` is also called after every token of the beginning, with a text of 0 bytes. Reading a long beginning takes time, and in this way the program can stop it too.
 *
 * $NOTES$
 * A piece may hold only a part of a letter in UTF-8, and it does not end with a zero byte. Use the size that is given.
 *
 * $SEEALSO$
 * bn_lm_reply, bn_lm_reply_cache, bn_lm_reply_style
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
   bn_lm       lm;
   real       *p;
   bn_lm_run  *run;
   real       *prob;
   bn_tok     *tok = bn_tok_new();
   const char *prompt = "It was";
   char       *text;
   long        size;

   if( argc < 3 || tok == NULL || !bn_tok_load( tok, argv[ 2 ] ) ||
       ( p = bn_lm_load( &lm, argv[ 1 ] ) ) == NULL || lm.V != bn_tok_vocab( tok ) )
   {
      printf( "Give the file of a model and the file of its dictionary\n" );
      return 1;
   }
   bn_text_console();
   run = bn_lm_run_new( &lm, 1 );
   prob = bn_alloc( ( size_t ) lm.V, sizeof( real ) );

   text = bn_lm_reply_pieces( &lm, p, run, prob, tok, prompt, ( long ) strlen( prompt ), 60, show, NULL, &size );
   printf( "\n" );
   free( text );
   free( prob );
   bn_lm_run_free( run );
   free( p );
   bn_tok_free( tok );

   return 0;
}
