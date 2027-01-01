/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_reply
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
 * `size` - receives the number of bytes of the new text.
 *
 * $RETURNS$
 * bn_lm_reply() returns the new text, without the beginning and with a zero byte after it. The program releases it with `free()`. When the beginning is empty, the new text is empty too.
 *
 * $DESCRIPTION$
 * bn_lm_reply() lets the model go on with a text. It reads the beginning from a fresh state and then writes token after token, until the model ends the line or `most` tokens are written. Spaces and ends of lines before the first word are left out.
 *
 * It always takes the most probable token, so the same beginning gives the same text, but longer texts often fall into a loop. For better texts use bn_lm_reply_style(). bn_lm_reply_pieces() shows the text while it is being written, and bn_lm_reply_cache() adds a memory of the last places.
 *
 * $NOTES$
 * The dictionary has to be the one with which the model was trained.
 *
 * $SEEALSO$
 * bn_lm_reply_style, bn_lm_reply_pieces, bn_lm_reply_cache, bn_lm_small_reply_pieces
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

   text = bn_lm_reply( &lm, p, run, prob, tok, prompt, ( long ) strlen( prompt ), 60, &size );
   printf( "%s%s\n", prompt, text );
   free( text );
   free( prob );
   bn_lm_run_free( run );
   free( p );
   bn_tok_free( tok );

   return 0;
}
