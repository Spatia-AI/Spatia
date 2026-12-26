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
 * The bits of all tokens but the first are divided by the bytes of these
 * tokens, so the numbers can be compared between dictionaries. The printout
 * starts with a check, which is the same number for a model that knows only
 * how often the tokens of this text occur. Every model has to get less.
 *
 * The columns:
 *    reach        number of earlier groups read by a group, or all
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
 */

#include "spatia.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LENGTH    64      /* predictions in a window by default */
#define AT_LIMIT  0.899   /* a block is at the limit when its L2 norm is at least this */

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
      for( int j = 0; j < lm->groups; ++j )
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

   if( argc < 5 )
   {
      printf( "lm-eval text dictionary window model [model ...]\n"
              "   dictionary: a file made by bn_tok_save, a minus means that a token is a byte\n"
              "   window: predictions made from a zero state, a minus gives 64\n" );
      return 1;
   }

   dictionary = IIF( strcmp( argv[ 2 ], "-" ) == 0, NULL, argv[ 2 ] );
   if( strcmp( argv[ 3 ], "-" ) != 0 )
      window = atoi( argv[ 3 ] );

   ids = bn_text_tokens( argv[ 1 ], dictionary, &count, &predicted, &vocab );
   if( ids == NULL || count < 2 || predicted < 1 || window < 1 )
   {
      printf( "Cannot read the text or the dictionary, or the window is wrong\n" );
      return 1;
   }

   bn_print_run();
   printf( "Text %s, %ld tokens, %ld bytes without the first token, dictionary %s (%d tokens), window %d\n",
           argv[ 1 ], count, predicted, IIF( dictionary, dictionary, "none, a token is a byte" ), vocab, window );
   printf( "Check, the frequencies of the tokens of this text alone: %.4f bit/byte. Every model has to get less\n",
           bn_lm_bits_frequency( ids, count ) / ( double ) predicted );
   printf( "   bit/byte   parameters   state   groups   reach   limit       ||W||2    at limit            q"
           "   contraction   model\n" );

   for( int m = 4; m < argc; ++m )
   {
      bn_lm lm;
      real *p = bn_lm_load( &lm, argv[ m ] );

      if( p == NULL )
         printf( "   wrong file of a model: %s\n", argv[ m ] );
      else if( lm.V != vocab )
         printf( "   the model has %d tokens and the dictionary %d: %s\n", lm.V, vocab, argv[ m ] );
      else
      {
         double  bits = bn_lm_bits( &lm, p, ids, count, window );
         double *norms = bn_alloc( ( size_t ) lm.groups, sizeof( double ) );
         int     atLimit = 0;
         double  most = 0;
         char    reach[ 16 ] = "all";
         char    share[ 32 ];

         for( int j = 0; j < lm.groups; ++j )
         {
            norms[ j ] = bn_lm_norm_group( &lm, p, j, 2 );

            if( norms[ j ] > most )
               most = norms[ j ];
            if( norms[ j ] >= AT_LIMIT )
               ++atLimit;
         }
         if( lm.reach > 0 && lm.reach < lm.groups - 1 )
            snprintf( reach, sizeof( reach ), "%d", lm.reach );
         snprintf( share, sizeof( share ), "%d/%d", atLimit, lm.groups );

         if( bits < 0 )
            printf( "   cannot score the model: %s\n", argv[ m ] );
         else
            printf( "   %8.4f   %10d   %5d   %6d   %5s   %5.2f   %10.6f   %9s   %10.8f   %-11s   %s\n",
                    bits / ( double ) predicted, bn_lm_size( &lm ), lm.H, lm.groups, reach, lm.limit, most, share,
                    constant( &lm, p, norms ), s_contracts[ bn_lm_contracts( &lm, p ) ], argv[ m ] );
         free( norms );
      }
      fflush( stdout );
      free( p );
   }

   free( ids );

   return 0;
}
