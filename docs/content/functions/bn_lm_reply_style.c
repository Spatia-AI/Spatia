/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_reply_style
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
 * `piece` - the function called with every new piece of the text, or `NULL`, as in bn_lm_reply_pieces().
 * `cargo` - a pointer of the program, given to `piece` without a change.
 * `cache` - a cache made by bn_lm_cache_new(), or `NULL` for none.
 * `style` - how to write, or `NULL` for the most probable tokens.
 * `size` - receives the number of bytes of the new text.
 *
 * $RETURNS$
 * bn_lm_reply_style() returns the new text. The program releases it with `free()`.
 *
 * $DESCRIPTION$
 * bn_lm_reply_style() is the fullest of the writing functions. Besides everything that bn_lm_reply_cache() does, it takes a `bn_lm_style`, in which the program sets how the tokens are chosen.
 *
 * `temperature` works as in bn_lm_sample(). `repeat` is the penalty for repeating: the more often and the more lately a token was used, the less probable it becomes, and 0 turns the penalty off. `rng` is the generator, which has to be started with bn_rng_seed().
 *
 * `least` is the least number of tokens. An end of a line that comes earlier starts a new line and does not end the text. With `carry` 1 the state from the previous call is kept, and the model goes on from there in place of starting anew. Both are off when they are 0.
 *
 * `token` is set by the function. After the call it holds the last token that the model chose, or -1 when there was none.
 *
 * $NOTES$
 * Fill the whole structure, because a field left without a value has a random one. The simplest way is to set all fields to 0 and then the chosen ones, as in the example.
 *
 * $SEEALSO$
 * bn_lm_sample, bn_rng_seed, bn_lm_reply, bn_lm_reply_cache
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
   bn_lm_style style = { 0 };

   if( argc < 3 || tok == NULL || !bn_tok_load( tok, argv[ 2 ] ) ||
       ( p = bn_lm_load( &lm, argv[ 1 ] ) ) == NULL || lm.V != bn_tok_vocab( tok ) )
   {
      printf( "Give the file of a model and the file of its dictionary\n" );
      return 1;
   }
   bn_text_console();
   run = bn_lm_run_new( &lm, 1 );
   prob = bn_alloc( ( size_t ) lm.V, sizeof( real ) );

   style.temperature = 0.7;
   style.repeat = 1;
   bn_rng_seed( &style.rng, 1 );
   text = bn_lm_reply_style( &lm, p, run, prob, tok, prompt, ( long ) strlen( prompt ), 60, NULL, NULL, NULL, &style,
                             &size );
   printf( "%s%s\n", prompt, text );
   free( text );
   free( prob );
   bn_lm_run_free( run );
   free( p );
   bn_tok_free( tok );

   return 0;
}
