/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-eval.c
 *
 */

#include "spatia.h"
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
   #include <omp.h>
#endif

#define LENGTH       64
#define AT_LIMIT     0.899
#define MOST_WINDOW  2.0e9
#define MOST_GRID    8

#ifdef BN_CUDA
int    bn_cuda_card( void );
void  *bn_cuda_new( const bn_lm *lm, int L, int batch, double drop, int warm );
double bn_cuda_bits( void *cargo, const real *p, const bn_token *ids, long count );
void   bn_cuda_free( void *cargo );

#define CARD_BATCH   256
#define CARD_MEMORY  4.0e9
#define CARD_CHECK   1e-3

// Return the bits of the text computed on the card
static double cardBits( const bn_lm *lm, const real *p, const bn_token *ids, long count, int window, int warm,
                        const char *file )
{
   long   windows = ( count - 1 + window - 1 ) / window;
   long   some = IIF( count < 2 * window + 1, count, 2 * window + 1 );
   double longer = IIF( warm > window, ( double ) warm / window, 1.0 );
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

// Return the sum of the bits of the text, or -1 when the model cannot be scored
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

// Return the constant of the contraction of a model, or -1 when it cannot be run
static double constant( const bn_lm *lm, const real *p, const double *norms )
{
   int         m = lm->H / lm->groups;
   int         all = bn_lm_layers( lm ) * lm->groups;
   int         threads = 1;
   bn_lm_run **runs;
   real       *probs;
   double      q = 0;

#ifdef _OPENMP
   threads = omp_get_max_threads();
#endif
   runs = bn_alloc( ( size_t ) threads, sizeof( bn_lm_run * ) );
   for( int i = 0; i < threads; ++i )
      runs[ i ] = bn_lm_run_new( lm, 1 );

   if( runs[ 0 ] == NULL )
   {
      free( runs );
      return -1;
   }

   probs = bn_alloc( ( size_t ) threads * lm->V, sizeof( real ) );

#ifdef _OPENMP
   #pragma omp parallel for schedule( dynamic, 64 ) num_threads( threads ) reduction( max : q )
#endif
   for( int token = 0; token < lm->V; ++token )
   {
#ifdef _OPENMP
      int         now = omp_get_thread_num();
#else
      int         now = 0;
#endif
      bn_lm_run  *run = runs[ now ];
      const real *gate;

      bn_lm_reset( run );
      bn_lm_feed( run, p, token, probs + ( size_t ) now * lm->V );
      gate = bn_lm_gates( run );
      for( int j = 0; j < all; ++j )
      {
         double g = gate[ j * m ];
         double factor = g + ( 1 - g ) * norms[ j ];

         if( factor > q )
            q = factor;
      }
   }

   for( int i = 0; i < threads; ++i )
      bn_lm_run_free( runs[ i ] );
   free( runs );
   free( probs );

   return q;
}

// Compute the sums of the bits with a cache for every theta and lambda given
static double scoreGrid( const bn_lm *lm, const real *p, const bn_token *ids, long count, int window, int warm,
                         int carried, int cache, const double *theta, int thetas, const double *lambda, int lambdas,
                         double *bits )
{
   return IIF( bn_lm_bits_cache( lm, p, ids, count, IIF( carried, 0, window ), warm, cache, theta, thetas, lambda,
                                 lambdas, bits ),
               bits[ 0 ], -1 );
}

// Print the bits per byte with the cache for every theta and lambda
static void printGrid( const double *bits, const double *theta, int thetas, const double *lambda, int lambdas,
                       long predicted )
{
   char   row[ MOST_GRID ][ 40 ];
   char   column[ 40 ];
   int    wide[ MOST_GRID ];
   int    label = 5;
   int    bestA = 0;
   int    bestB = 0;
   double alone = bits[ 0 ];
   double least;

   for( int a = 0; a < thetas; ++a )
   {
      snprintf( row[ a ], sizeof( row[ a ] ), "theta %g", theta[ a ] );
      if( ( int ) strlen( row[ a ] ) > label )
         label = ( int ) strlen( row[ a ] );
   }

   printf( "      %-*s", label, "cache" );
   for( int b = 0; b < lambdas; ++b )
   {
      snprintf( column, sizeof( column ), "lambda %g", lambda[ b ] );
      wide[ b ] = ( int ) strlen( column );
      printf( "   %s", column );
   }
   printf( "\n" );

   for( int a = 0; a < thetas; ++a )
   {
      const double *with = bits + ( size_t ) a * ( lambdas + 1 ) + 1;

      printf( "      %-*s", label, row[ a ] );
      for( int b = 0; b < lambdas; ++b )
      {
         if( with[ b ] < bits[ ( size_t ) bestA * ( lambdas + 1 ) + 1 + bestB ] )
         {
            bestA = a;
            bestB = b;
         }
         printf( "   %*.4f", wide[ b ], with[ b ] / ( double ) predicted );
      }
      printf( "\n" );
   }

   least = bits[ ( size_t ) bestA * ( lambdas + 1 ) + 1 + bestB ];
   if( least < alone )
      printf( "      least: theta %g, lambda %g, %.4f bit/byte, %.4f less than the model alone\n", theta[ bestA ],
              lambda[ bestB ], least / ( double ) predicted, ( alone - least ) / ( double ) predicted );
   else
      printf( "      the cache gives nothing here, no pair has fewer bits than the model alone\n" );
}

// Read numbers separated by colons into to and return how many
static int numbers( const char *from, char last, double most, int open, double *to, const char **after )
{
   int count = 0;

   for( ;; )
   {
      char  *end;
      double value = strtod( from, &end );

      if( end == from || count >= MOST_GRID || !( value >= 0 && IIF( open, value < most, value <= most ) ) )
         return 0;

      to[ count++ ] = value;
      if( *end != ':' )
      {
         *after = end;

         return IIF( *end == last, count, 0 );
      }
      from = end + 1;
   }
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
   double             theta[ MOST_GRID ] = { 0 };
   double             lambda[ MOST_GRID + 1 ] = { 0 };
   int                thetas = 1;
   int                lambdas = 1;
   int                several;
   char               given3[ 256 ];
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
              "           with a cache, THETA 0 or more, LAMBDA from 0 to below 1, for example 64,2000,0.3,0.1\n"
              "           several THETA or LAMBDA separated by colons, at most 8 of each, are scored in one reading\n"
              "           of the text, for example 64,2000,0.1:0.3:1,0.02:0.05:0.1\n" );
      return 1;
   }

   dictionary = IIF( strcmp( argv[ 2 ], "-" ) == 0, NULL, argv[ 2 ] );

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
         thetas = numbers( end + 1, ',', DBL_MAX, 0, theta, &from );
         lambdas = IIF( thetas > 0, numbers( from + 1, 0, 1, 1, lambda + 1, &from ), 0 );
         if( lambdas > 0 )
            cache = ( int ) pairs;
      }
   }
   several = cache > 0 && ( thetas > 1 || lambdas > 1 );

   if( strlen( argv[ 3 ] ) >= sizeof( given3 ) || ( comma && cache < 1 ) )
      window = 0;
   else if( strcmp( given3, "all" ) == 0 )
      carried = 1;
   else if( strcmp( given3, "-" ) != 0 )
   {
      char  *end;
      double given = ( double ) strtol( given3, &end, 10 );

      window = IIF( end != given3 && ( *end == 0 || *end == '+' ) && given >= 1 && given <= MOST_WINDOW,
                    ( int ) given, 0 );
      if( window > 0 && *end == '+' )
      {
         const char *from = end + 1;
         double      before = ( double ) strtol( from, &end, 10 );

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

   if( cache > count - 1 )
   {
      printf( "The cache of %d tokens is longer than the text, so it keeps all %ld places of the text\n", cache,
              count - 1 );
      cache = ( int )( count - 1 );
   }

   if( carried )
      snprintf( span, sizeof( span ), "all, the state is never set to zero" );
   else if( warm > 0 )
      snprintf( span, sizeof( span ), "%d after a warm-up of %d tokens", window, warm );
   else
      snprintf( span, sizeof( span ), "%d", window );
   if( several )
      snprintf( span + strlen( span ), sizeof( span ) - strlen( span ),
                ", with a cache of the last %d tokens, %d numbers of theta and %d of lambda", cache, thetas,
                lambdas );
   else if( cache > 0 )
      snprintf( span + strlen( span ), sizeof( span ) - strlen( span ),
                ", with a cache of the last %d tokens, theta %g, lambda %g", cache, theta[ 0 ], lambda[ 1 ] );

   bn_print_run();
   printf( "Text %s, %ld tokens, %ld bytes without the first token, dictionary %s (%d tokens), window %s\n",
           argv[ 1 ], count, predicted, IIF( dictionary, dictionary, "none, a token is a byte" ), vocab, span );
   printf( "Check, the frequencies of the tokens of this text alone: %.4f bit/byte. Every model has to get less\n",
           bn_lm_bits_frequency( ids, count ) / ( double ) predicted );
   if( several )
      printf( "The row of a model has the bits of the model alone, and the rows under it those with the cache. The pair\n"
              "with the least bits is chosen on this text, so a result with it has to be given for another text\n" );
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
         double  grid[ MOST_GRID * ( MOST_GRID + 1 ) ];
         double  bits = IIF( several,
                             scoreGrid( &lm, p, ids, count, window, warm, carried, cache, theta, thetas, lambda,
                                        lambdas + 1, grid ),
                             score( &lm, p, ids, count, window, warm, carried, cache, theta[ 0 ], lambda[ 1 ],
                                    argv[ m ] ) );
         int     layers = bn_lm_layers( &lm );
         int     all = layers * lm.groups;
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
         if( several && bits >= 0 )
            printGrid( grid, theta, thetas, lambda + 1, lambdas, predicted );
         free( norms );
      }
      fflush( stdout );
      free( p );
   }

   free( ids );

   return failed;
}
