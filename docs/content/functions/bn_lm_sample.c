/*
 * $DOC$
 *
 * $NAME$
 * bn_lm_sample
 *
 * $ARGUMENTS$
 * `prob` - the probabilities, for example from bn_lm_feed(). They do not have to add up to 1.
 * `V` - how many of them there are.
 * `temperature` - how freely the token is drawn. With 0 or less the most probable one is always taken.
 * `rng` - the generator. It may be `NULL` when `temperature` is 0 or less.
 *
 * $RETURNS$
 * bn_lm_sample() returns the number of the chosen token.
 *
 * $DESCRIPTION$
 * bn_lm_sample() chooses the next token of a text. With the temperature 1 tokens come out as often as their probabilities say. A lower temperature prefers the probable ones, and a higher one gives the rare ones more chance.
 *
 * A text written always with the most probable token easily falls into a loop and repeats itself. A temperature a little below 1 avoids this, and bn_lm_reply_style() adds a penalty for repeating.
 *
 * $SEEALSO$
 * bn_lm_feed, bn_lm_reply_style, bn_rng_seed
 *
 * $DOCEND$
 */

#include "spatia.h"

#include <stdio.h>

int main( void )
{
   real   prob[ 3 ] = { 0.2, 0.7, 0.1 };
   bn_rng rng;

   bn_rng_seed( &rng, 1 );
   printf( "%d\n", bn_lm_sample( prob, 3, 0, NULL ) );
   printf( "%d\n", bn_lm_sample( prob, 3, 1, &rng ) );

   return 0;
}
