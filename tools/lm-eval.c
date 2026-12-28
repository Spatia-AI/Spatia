/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-eval.c
 *
 */

/* Scores language models on a text file in bits per byte.
 *
 *    bin/lm-eval text dictionary window model [model ...]
 *
 * The dictionary is a file made by bn_tok_save and has to be the one the
 * models were trained with. A minus in its place means that a token is one
 * byte. The window is the number of predictions made from a zero state, and a
 * minus gives 64, as in training.
 *
 * The window can also be given as WINDOW+WARM, for example 64+192. Before
 * every window the model then reads the WARM tokens that stand before it in
 * the text, as in training with a warm-up, see bn_lm_bits_warm. With the word
 * all in place of the window the whole text is read once and the state is
 * never set to zero, see bn_lm_bits_carried, which works in one thread. In all
 * three cases the same tokens are scored, so the numbers can be compared.
 *
 * After the window there can stand ,SIZE,THETA,LAMBDA, for example
 * 64,2000,0.3,0.1 or all,2000,0.3,0.1. The model then also looks back at the
 * last SIZE tokens with a cache, see bn_lm_bits_cache: THETA, 0 or more, says
 * how much a similar place counts, and LAMBDA, from 0 to below 1, is the part
 * of the probability taken from the cache. The model itself is not changed.
 * THETA and LAMBDA have to be chosen on another text than the one the result
 * is given for.
 *
 * The bits of all tokens but the first are divided by the bytes of these
 * tokens, so the numbers can be compared between dictionaries. The printout
 * starts with a check, which is the same number for a model that knows only
 * how often the tokens of this text occur. Every model has to get less.
 *
 * The columns:
 *    reach        number of earlier groups read by a group, or all, with t for
 *                 the tied table and with /K when the state has K layers. The
 *                 columns state and groups then count all layers
 *    ||W||2       the largest L2 norm of the blocks W_j, computed exactly
 *    at limit     how many blocks have an L2 norm of at least 0.899
 *    q            the constant of the contraction, the same for all texts. In
 *                 one step a group shrinks the difference of two of its states
 *                 at least to q times that difference. The whole step is a
 *                 contraction in a norm weighted over the groups, with a
 *                 constant that can be taken as close above q as wanted
 *    contraction  the norm in which the step certainly shrinks the difference
 *                 of two states, computed from W and not from the settings
 *
 * The program only measures and prints.
 *
 * Built with BN_CUDA, which make cuda does, the program is bin/lm-eval-cuda.
 * The bits are then computed on a graphics card by cuda/lm-train.cu, many
 * windows at once, and the other columns on the processor as before. The
 * numbers on the card are float and all sums too, so the bits differ from
 * bin/lm-eval in the last digits. Before a model is scored, its first two
 * windows are computed both on the card and on the processor, and the model is
 * not scored when they differ too much. With a warm-up the second window has
 * it, and the first, which starts at the beginning of the text, does not. With
 * the word all and with a cache the bits are computed on the processor also
 * there.
 */

#include "spatia.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LENGTH       64      /* predictions in a window by default */
#define AT_LIMIT     0.899   /* a block is at the limit when its L2 norm is at least this */
#define MOST_WINDOW  2.0e9   /* the window is an int */

#ifdef BN_CUDA
/* In cuda/lm-train.cu. */
int    bn_cuda_card( void );
void  *bn_cuda_new( const bn_lm *lm, int L, int batch, double drop, int warm );
double bn_cuda_bits( void *cargo, const real *p, const bn_token *ids, long count );
void   bn_cuda_free( void *cargo );

#define CARD_BATCH   256     /* windows computed at once on the card, at most */
#define CARD_MEMORY  4.0e9   /* bytes on the card for the buffers of the windows, at most */
#define CARD_CHECK   1e-3    /* largest relative difference of the first window from the processor */

/* The bits of the text computed on the card, every window after a warm-up of
 * warm tokens. The result is -1 when the card cannot be used or when it differs
 * from the processor on the first two windows.
 */
static double cardBits( const bn_lm *lm, const real *p, const bn_token *ids, long count, int window, int warm,
                        const char *file )
{
   long   windows = ( count - 1 + window - 1 ) / window;
   long   some = IIF( count < 2 * window + 1, count, 2 * window + 1 );   /* the tokens of the first two windows */
   /* The buffers of the state have room for the longer of the window and the
    * warm-up.
    */
   double longer = IIF( warm > window, ( double ) warm / window, 1.0 );
   /* The numbers kept on the card for one place of a window, see bn_cuda_new:
    * those of every layer, with the sum, the input and the norm of a layer
    * above the first, then those of the readout.
    */
   double layers = bn_lm_layers( lm );
   double place = longer * layers * ( 8.0 * lm->H + 2.0 * lm->groups + IIF( layers > 1, 2.0 * lm->H + 2, 0 ) ) +
                  2.0 * lm->H + lm->V + ( 2.0 + ( lm->lnorm != 0 ) ) * lm->head + 2.0 * lm->D + 2;
   int    batch = CARD_BATCH;
   void  *cuda;
   double card;
   double proc;
   double bits = -1;

   while( batch > 1 && ( batch / 2 >= windows || sizeof( float ) * place * window * batch > CARD_MEMORY ) )
      batch /= 2;

   cuda = bn_cuda_new( lm, window, batch, 0, warm );
   if( cuda == NULL )
      return -1;

   card = bn_cuda_bits( cuda, p, ids, some );
   proc = bn_lm_bits_warm( lm, p, ids, some, window, warm );
   if( proc > 0 && fabs( card - proc ) <= CARD_CHECK * proc )
      bits = bn_cuda_bits( cuda, p, ids, count );
   else
      printf( "   the first two windows have %.6f bits on the card and %.6f on the processor, TOO MUCH: %s\n", card, proc,
              file );
   bn_cuda_free( cuda );

   return bits;
}
#endif

/* The sum of the bits of the text, or -1 when the model cannot be scored. With
 * carried = 1 the state is never set to zero, and otherwise every window is
 * read after a warm-up of warm tokens. With cache above 0 the model also looks
 * back at so many tokens, see bn_lm_bits_cache.
 */
static double score( const bn_lm *lm, const real *p, const bn_token *ids, long count, int window, int warm,
                     int carried, int cache, double theta, double lambda, const char *file )
{
   ( void ) file;

   if( cache > 0 )
   {
      double bits;

      return IIF( bn_lm_bits_cache( lm, p, ids, count, IIF( carried, 0, window ), warm, cache, &theta, 1, &lambda, 1,
                                    &bits ),
                  bits, -1 );
   }

   if( carried )
      return bn_lm_bits_carried( lm, p, ids, count );

#ifdef BN_CUDA
   return cardBits( lm, p, ids, count, window, warm, file );
#else
   return bn_lm_bits_warm( lm, p, ids, count, window, warm );
#endif
}

/* The gate g of a group depends only on the token, and tanh has a slope of at
 * most 1. For one token group j shrinks the difference of two of its states
 * to at most g + ( 1 - g ) ||W_j||2 of it. A dictionary has V tokens, so the
 * largest of these numbers over all tokens and groups is one constant. The
 * norms of the blocks W_j are given in norms. The result is -1 when the model
 * cannot be run.
 */
static double constant( const bn_lm *lm, const real *p, const double *norms )
{
   bn_lm_run *run = bn_lm_run_new( lm, 1 );
   real      *prob;
   int        m = lm->H / lm->groups;
   int        all = bn_lm_layers( lm ) * lm->groups;   /* the groups of all layers */
   double     q = 0;

   if( run == NULL )
      return -1;

   prob = bn_alloc( ( size_t ) lm->V, sizeof( real ) );
   for( int token = 0; token < lm->V; ++token )
   {
      const real *gate;

      bn_lm_reset( run );
      bn_lm_feed( run, p, token, prob );
      gate = bn_lm_gates( run );
      for( int j = 0; j < all; ++j )
      {
         double g = gate[ j * m ];
         double factor = g + ( 1 - g ) * norms[ j ];

         if( factor > q )
            q = factor;
      }
   }
   free( prob );
   bn_lm_run_free( run );

   return q;
}

int main( int argc, char **argv )
{
   static const char *s_contracts[ 4 ] = { "none", "Linf", "L2", "Linf+L2" };
   const char        *dictionary;
   bn_token          *ids;
   long               count;
   long               predicted;
   int                vocab;
   int                window = LENGTH;
   int                warm = 0;
   int                carried = 0;
   int                failed = 0;
   int                cache = 0;
   double             theta = 0;
   double             lambda = 0;
   char               given3[ 96 ];   /* the window as given, cut before the cache */
   char              *comma;
   char               span[ 224 ];

   if( argc < 5 )
   {
      printf( "lm-eval text dictionary window model [model ...]\n"
              "   dictionary: a file made by bn_tok_save, a minus means that a token is a byte\n"
              "   window: predictions made from a zero state, a minus gives 64\n"
              "           WINDOW+WARM: before every window the model reads WARM earlier tokens, for example 64+192\n"
              "           all: the whole text is read once and the state is never set to zero\n"
              "           after any of them ,SIZE,THETA,LAMBDA: the model also looks back at the last SIZE tokens\n"
              "           with a cache, THETA 0 or more, LAMBDA from 0 to below 1, for example 64,2000,0.3,0.1\n" );
      return 1;
   }

   dictionary = IIF( strcmp( argv[ 2 ], "-" ) == 0, NULL, argv[ 2 ] );

   /* The cache stands after the first comma. A wrong one makes the window
    * wrong too.
    */
   snprintf( given3, sizeof( given3 ), "%s", argv[ 3 ] );
   comma = strchr( given3, ',' );
   if( comma )
   {
      const char *from = comma + 1;
      char       *end;
      double      pairs = ( double ) strtol( from, &end, 10 );

      *comma = 0;
      if( end != from && *end == ',' && pairs >= 1 && pairs <= MOST_WINDOW )
      {
         from = end + 1;
         theta = strtod( from, &end );
         if( end != from && *end == ',' && theta >= 0 )
         {
            from = end + 1;
            lambda = strtod( from, &end );
            if( end != from && *end == 0 && lambda >= 0 && lambda < 1 )
               cache = ( int ) pairs;
         }
      }
   }

   if( comma && cache < 1 )
      window = 0;
   else if( strcmp( given3, "all" ) == 0 )
      carried = 1;
   else if( strcmp( given3, "-" ) != 0 )
   {
      char  *end;
      double given = ( double ) strtol( given3, &end, 10 );

      /* atoi would read 64x as 64, and the name 1M.model of a model, given
       * where the window was forgotten, as 1.
       */
      window = IIF( end != given3 && ( *end == 0 || *end == '+' ) && given >= 1 && given <= MOST_WINDOW,
                    ( int ) given, 0 );
      if( window > 0 && *end == '+' )
      {
         const char *from = end + 1;
         double      before = ( double ) strtol( from, &end, 10 );

         /* A wrong warm-up makes the window wrong too. */
         if( end != from && *end == 0 && before >= 0 && before <= MOST_WINDOW )
            warm = ( int ) before;
         else
            window = 0;
      }
   }

   ids = bn_text_tokens( argv[ 1 ], dictionary, &count, &predicted, &vocab );
   if( ids == NULL || count < 2 || predicted < 1 || window < 1 )
   {
      printf( "Cannot read the text or the dictionary, or the window is wrong\n" );
      return 1;
   }

   if( carried )
      snprintf( span, sizeof( span ), "all, the state is never set to zero" );
   else if( warm > 0 )
      snprintf( span, sizeof( span ), "%d after a warm-up of %d tokens", window, warm );
   else
      snprintf( span, sizeof( span ), "%d", window );
   if( cache > 0 )
      snprintf( span + strlen( span ), sizeof( span ) - strlen( span ),
                ", with a cache of the last %d tokens, theta %g, lambda %g", cache, theta, lambda );

   bn_print_run();
   printf( "Text %s, %ld tokens, %ld bytes without the first token, dictionary %s (%d tokens), window %s\n",
           argv[ 1 ], count, predicted, IIF( dictionary, dictionary, "none, a token is a byte" ), vocab, span );
   printf( "Check, the frequencies of the tokens of this text alone: %.4f bit/byte. Every model has to get less\n",
           bn_lm_bits_frequency( ids, count ) / ( double ) predicted );
#ifdef BN_CUDA
   if( !bn_cuda_card() )
      return 1;
#endif
   printf( "   bit/byte   parameters   state   groups   reach   limit       ||W||2    at limit            q"
           "   contraction   model\n" );

   for( int m = 4; m < argc; ++m )
   {
      bn_lm lm;
      real *p = bn_lm_load( &lm, argv[ m ] );

      if( p == NULL )
      {
         printf( "   wrong file of a model: %s\n", argv[ m ] );
         failed = 1;
      }
      else if( lm.V != vocab )
      {
         printf( "   the model has %d tokens and the dictionary %d: %s\n", lm.V, vocab, argv[ m ] );
         failed = 1;
      }
      else
      {
         double  bits = score( &lm, p, ids, count, window, warm, carried, cache, theta, lambda, argv[ m ] );
         int     layers = bn_lm_layers( &lm );
         int     all = layers * lm.groups;   /* the groups of all layers */
         double *norms = bn_alloc( ( size_t ) all, sizeof( double ) );
         int     atLimit = 0;
         double  most = 0;
         char    reach[ 32 ] = "all";
         char    share[ 32 ];

         for( int j = 0; j < all; ++j )
         {
            norms[ j ] = bn_lm_norm_group( &lm, p, j, 2 );

            if( norms[ j ] > most )
               most = norms[ j ];
            if( norms[ j ] >= AT_LIMIT )
               ++atLimit;
         }
         if( lm.reach > 0 && lm.reach < lm.groups - 1 )
            snprintf( reach, sizeof( reach ), "%d", lm.reach );
         if( lm.tied )
            strcat( reach, "t" );
         if( layers > 1 )
            snprintf( reach + strlen( reach ), sizeof( reach ) - strlen( reach ), "/%d", layers );
         snprintf( share, sizeof( share ), "%d/%d", atLimit, all );

         if( bits < 0 )
         {
            printf( "   cannot score the model: %s\n", argv[ m ] );
            failed = 1;
         }
         else
            printf( "   %8.4f   %10" PRId64 "   %5d   %6d   %5s   %5.2f   %10.6f   %9s   %10.8f   %-11s   %s\n",
                    bits / ( double ) predicted, bn_lm_size( &lm ), layers * lm.H, all, reach, lm.limit, most, share,
                    constant( &lm, p, norms ), s_contracts[ bn_lm_contracts( &lm, p ) ], argv[ m ] );
         free( norms );
      }
      fflush( stdout );
      free( p );
   }

   free( ids );

   return failed;
}
