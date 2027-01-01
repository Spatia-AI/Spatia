/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-write.c
 *
 */

#include "spatia.h"
#include <ctype.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MORE         60
#define CACHE_SIZE   2000
#define CACHE_THETA  0.1
#define CACHE_LAMBDA 0.1

#define MOST_TOKENS  1000000
#define MOST_SEED    2000000000
#define MOST_STYLES  100
#define BACK         10
#define LOOP         10
#define TIMES        3
#define SIGN_TIMES   5
#define FEW          5

typedef struct
{
   const char *text;
   const char *book;
} opening;

typedef struct
{
   const char *at;
   size_t      size;
} word;

typedef struct
{
   long texts;
   long words;
   long repeated;
   long loops;
   long brief;
} tally;

// Return the whole number from 1 to most given in an argument, or usual
static long wholeNumber( int argc, char **argv, int index, long usual, long most )
{
   char *end;
   long  value;

   if( index >= argc || strcmp( argv[ index ], "-" ) == 0 )
      return usual;

   value = strtol( argv[ index ], &end, 10 );

   return IIF( end != argv[ index ] && *end == 0 && value >= 1 && value <= most, value, 0 );
}

// Read a style written as TEMPERATURE:REPEAT or TEMPERATURE:REPEAT:LEAST
static int readStyle( const char *text, bn_lm_style *style )
{
   char *end;

   style->temperature = strtod( text, &end );
   if( end == text || *end != ':' )
      return 0;

   text = end + 1;
   style->repeat = strtod( text, &end );
   if( end != text && *end == ':' )
   {
      long least = strtol( end + 1, &end, 10 );

      if( end[ -1 ] == ':' || least < 0 || least > MOST_TOKENS )
         return 0;
      style->least = ( int ) least;
   }

   return end != text && *end == 0 && style->temperature >= 0 && style->temperature <= DBL_MAX &&
          style->repeat >= 0 && style->repeat <= DBL_MAX;
}

// Return the beginnings given in an argument, from a .txt file or the argument itself
static char *readOpenings( int argc, char **argv, int index )
{
   const char    *file = argv[ index ];
   size_t         length = strlen( file );
   unsigned char *bytes;
   char          *text;
   long           count;

   if( length < 4 || strcmp( file + length - 4, ".txt" ) != 0 )
      return bn_text_argument( argc, argv, index );

   bytes = bn_text_load( file, &count );
   if( bytes == NULL )
      return NULL;

   text = bn_alloc( ( size_t ) count + 1, 1 );
   memcpy( text, bytes, ( size_t ) count );
   free( bytes );

   return text;
}

// Return the text without the spaces at both ends
static char *trimmed( char *text )
{
   size_t size;

   while( *text == ' ' || *text == '\t' )
      ++text;

   size = strlen( text );
   while( size > 0 && ( text[ size - 1 ] == ' ' || text[ size - 1 ] == '\t' ) )
      text[ --size ] = 0;

   return text;
}

// Divide the text into beginnings, one in a line
static opening *findOpenings( char *text, long *count )
{
   long     lines = 1;
   opening *list;

   for( const char *c = text; *c; ++c )
      if( *c == '\n' )
         ++lines;
   list = bn_alloc( ( size_t ) lines, sizeof( opening ) );

   *count = 0;
   while( text )
   {
      char *line = text;
      char *bar;

      text = strchr( line, '\n' );
      if( text )
         *text++ = 0;
      bar = strchr( line, '|' );
      if( bar )
         *bar++ = 0;

      list[ *count ].text = trimmed( line );
      list[ *count ].book = IIF( bar, trimmed( bar ), "" );
      if( *list[ *count ].text )
         ++*count;
   }

   return list;
}

// Return what the model writes after the beginning
static char *writeText( const bn_lm *lm, const real *p, bn_lm_run *run, real *prob, const bn_tok *tok,
                        const char *begin, int most, bn_lm_cache *cache, bn_lm_style *style )
{
   long  size;
   char *text;

   bn_lm_cache_clear( cache );
   text = bn_lm_reply_style( lm, p, run, prob, tok, begin, ( long ) strlen( begin ), most, NULL, NULL, cache, style,
                             &size );

   for( long back = 1; back <= 3 && back <= size; ++back )
   {
      unsigned char c = ( unsigned char ) text[ size - back ];

      if( ( c & 0xC0 ) == 0x80 )
         continue;

      if( back < IIF( c >= 0xF0, 4, IIF( c >= 0xE0, 3, IIF( c >= 0xC0, 2, 1 ) ) ) )
         text[ size - back ] = 0;
      break;
   }

   return text;
}

// Add the words of the text to items and return the new number of them
static int split( const char *text, int signs, word *items, int count )
{
   int inside = 0;

   while( *text )
   {
      unsigned char first = ( unsigned char ) *text;
      size_t        size = 1;

      while( ( ( unsigned char ) text[ size ] & 0xC0 ) == 0x80 )
         ++size;

      if( IIF( first < 0x80, isalnum( first ), first != 0xC2 && first != 0xE2 ) )
      {
         if( !inside )
            items[ count++ ] = ( word ){ text, 0 };
         items[ count - 1 ].size += size;
         inside = 1;
      }
      else
      {
         if( signs && first != ' ' && first != '\t' && !( first == 0xC2 && ( unsigned char ) text[ 1 ] == 0xA0 ) )
            items[ count++ ] = ( word ){ text, size };
         inside = 0;
      }
      text += size;
   }

   return count;
}

static int same( const word *a, const word *b )
{
   return a->size == b->size && memcmp( a->at, b->at, a->size ) == 0;
}

// Return how many words already stand among the BACK words before them
static int countRepeated( const word *words, int first, int count )
{
   int repeated = 0;

   for( int i = first; i < count; ++i )
   {
      for( int back = 1; back <= BACK && back <= i; ++back )
      {
         if( same( words + i, words + i - back ) )
         {
            ++repeated;
            break;
         }
      }
   }

   return repeated;
}

// Tell whether the same items stand one after another at least times times
static int repeats( const word *items, int count, int times )
{
   for( int n = 1; n <= LOOP; ++n )
   {
      int row = 0;

      for( int i = 0; i + n < count; ++i )
      {
         row = IIF( same( items + i, items + i + n ), row + 1, 0 );
         if( row == ( times - 1 ) * n )
            return 1;
      }
   }

   return 0;
}

// Print a text written after the beginning and add its numbers to sum
static void show( const char *name, const char *begin, const char *text, tally *sum )
{
   word *items = bn_alloc( strlen( begin ) + strlen( text ) + 1, sizeof( word ) );
   int   first = split( begin, 0, items, 0 );
   int   count = split( text, 0, items, first );
   int   repeated = countRepeated( items, first, count );
   int   loop = repeats( items + first, count - first, TIMES );

   if( !loop )
      loop = repeats( items, split( text, 1, items, 0 ), SIGN_TIMES );

   printf( "   %-9s %3d of %3d   %-4s   ", name, repeated, count - first, IIF( loop, "loop", "" ) );
   for( const char *c = text; *c; ++c )
   {
      if( *c == '\n' )
         printf( " / " );
      else
         putchar( *c );
   }
   printf( "\n" );
   free( items );

   sum->texts    += 1;
   sum->words    += count - first;
   sum->repeated += repeated;
   sum->loops    += loop;
   sum->brief    += count - first < FEW;
}

// Print the row of the table with what was counted in the texts of a style
static void showSum( const char *name, const tally *sum )
{
   printf( "   %-9s   %5ld   %7ld   %13.1f%%   %17ld   %19ld\n", name, sum->texts, sum->words,
           IIF( sum->words > 0, 100.0 * ( double ) sum->repeated / ( double ) sum->words, 0.0 ), sum->loops, sum->brief );
}

int main( int argc, char **argv )
{
   static char *s_styles[] = { "0:0", "0.7:1" };
   char       **names = IIF( argc > 6, argv + 6, s_styles );
   int          styles = IIF( argc > 6, argc - 6, 2 );
   long         most = wholeNumber( argc, argv, 4, MORE, MOST_TOKENS );
   long         seed = wholeNumber( argc, argv, 5, 1, MOST_SEED );
   bn_lm_style *style;
   int          again[ MOST_STYLES ] = { 0 };
   char        *text;
   opening     *list;
   long         count;
   bn_lm        lm;
   real        *p;
   bn_tok      *tok = NULL;
   bn_lm_run   *trial;
   tally       *sums;

   if( argc < 4 )
   {
      printf( "lm-write model dictionary beginning [tokens [seed [style ...]]]\n"
              "   goes on with every beginning in every style and counts how often the texts repeat themselves\n"
              "   dictionary: a file made by bn_tok_save, a minus means that a token is a byte\n"
              "   beginning: a text in quotes, or a file .txt with one beginning in a line\n"
              "              after a bar | there can stand what comes next in a book, which is only counted\n"
              "   tokens: at most so many are written after a beginning, a minus gives %d\n"
              "   seed: starts the drawing of the tokens, a minus gives 1\n"
              "   style: TEMPERATURE:REPEAT, for example 0.7:1, without styles %s and %s are compared\n"
              "          TEMPERATURE:REPEAT:LEAST, for example 0.7:1:20, writes at least LEAST tokens: an end of a\n"
              "          line that comes earlier starts a new line and does not end the text\n",
              MORE, s_styles[ 0 ], s_styles[ 1 ] );
      return 1;
   }

   bn_text_console();

   if( most < 1 )
   {
      printf( "The number of tokens has to be from 1 to %d: %s\n", MOST_TOKENS, argv[ 4 ] );
      return 1;
   }
   if( seed < 1 )
   {
      printf( "The seed has to be from 1 to %d: %s\n", MOST_SEED, argv[ 5 ] );
      return 1;
   }
   if( styles > MOST_STYLES )
   {
      printf( "At most %d styles can be compared at once\n", MOST_STYLES );
      return 1;
   }
   style = bn_alloc( ( size_t ) styles, sizeof( bn_lm_style ) );
   for( int s = 0; s < styles; ++s )
   {
      if( !readStyle( names[ s ], style + s ) )
      {
         printf( "A style is TEMPERATURE:REPEAT, two numbers from 0 up with a dot, like 0.7:1, and after them\n"
                 "there can be :LEAST, a whole number from 0 to %d, like 0.7:1:20: %s\n", MOST_TOKENS, names[ s ] );
         return 1;
      }

      for( int t = 0; t < s; ++t )
         if( style[ t ].temperature == style[ s ].temperature && style[ t ].repeat == style[ s ].repeat &&
             style[ t ].least == style[ s ].least )
            ++again[ s ];
   }

   text = readOpenings( argc, argv, 3 );
   if( text == NULL )
   {
      printf( "Cannot read the beginnings: %s\n", argv[ 3 ] );
      return 1;
   }
   list = findOpenings( text, &count );
   if( count < 1 )
   {
      printf( "There is no beginning in %s\n", argv[ 3 ] );
      return 1;
   }

   p = bn_lm_load( &lm, argv[ 1 ] );
   if( p == NULL )
   {
      printf( "Wrong file of a model: %s\n", argv[ 1 ] );
      return 1;
   }
   if( strcmp( argv[ 2 ], "-" ) != 0 )
   {
      tok = bn_tok_new();
      if( tok == NULL || !bn_tok_load( tok, argv[ 2 ] ) )
      {
         printf( "Wrong file of a dictionary: %s\n", argv[ 2 ] );
         return 1;
      }
   }
   if( lm.V != IIF( tok, bn_tok_vocab( tok ), BN_TOKENS ) )
   {
      printf( "The model has %d tokens and the dictionary %d\n", lm.V, IIF( tok, bn_tok_vocab( tok ), BN_TOKENS ) );
      return 1;
   }

   trial = bn_lm_run_new( &lm, 1 );
   if( trial == NULL )
   {
      printf( "The model cannot write: %s\n", argv[ 1 ] );
      return 1;
   }
   bn_lm_run_free( trial );
   sums = bn_alloc( ( size_t ) styles + 1, sizeof( tally ) );

   bn_print_run();
   printf( "Model %s, dictionary %s, beginnings %ld, at most %ld tokens after each, seed %ld\n", argv[ 1 ],
           IIF( tok, argv[ 2 ], "none, a token is a byte" ), count, most, seed );
   printf( "Written as in a new chat of the window, with a cache of the last %d tokens, theta %g, lambda %g\n",
           CACHE_SIZE, CACHE_THETA, CACHE_LAMBDA );
   printf( "Before every text stands the number of its repeated words, of all its words, and the word loop when it\n"
           "has one\n" );

#ifdef _OPENMP
   #pragma omp parallel
#endif
   {
      bn_lm_run   *run = bn_lm_run_new( &lm, 1 );
      real        *prob = bn_alloc( ( size_t ) lm.V, sizeof( real ) );
      bn_lm_cache *cache = bn_lm_cache_new( &lm, CACHE_SIZE, CACHE_THETA, CACHE_LAMBDA );

#ifdef _OPENMP
      #pragma omp for ordered schedule( dynamic, 1 )
#endif
      for( long k = 0; k < count * styles; ++k )
      {
         long           at = k / styles;
         int            s = ( int )( k % styles );
         const opening *from = list + at;
         bn_lm_style    one = style[ s ];
         char          *more;

         bn_rng_seed( &one.rng, ( ( uint64_t ) seed << 32 ) + ( uint64_t ) at * MOST_STYLES +
                                ( uint64_t ) again[ s ] );
         more = writeText( &lm, p, run, prob, tok, from->text, ( int ) most, cache, &one );

#ifdef _OPENMP
         #pragma omp ordered
#endif
         {
            if( s == 0 )
            {
               printf( "\n%ld. %s\n", at + 1, from->text );
               if( *from->book )
                  show( "book", from->text, from->book, sums );
            }
            show( names[ s ], from->text, more, sums + 1 + s );
            fflush( stdout );
         }
         free( more );
      }

      bn_lm_run_free( run );
      bn_lm_cache_free( cache );
      free( prob );
   }

   printf( "\n   style       texts     words   repeated words   texts with a loop   texts under %d words\n", FEW );
   if( sums[ 0 ].texts > 0 )
      showSum( "book", sums );
   for( int s = 0; s < styles; ++s )
      showSum( names[ s ], sums + 1 + s );
   printf( "\nA repeated word already stands among the %d words before it. In a loop the same words, at most %d of\n"
           "them, stand at least %d times one after another, or the same signs at least %d times. The table does\n"
           "not show whether the texts make sense, so they have to be read too. A new line inside a text is shown\n"
           "as /\n",
           BACK, LOOP, TIMES, SIGN_TIMES );

   free( sums );
   free( style );
   free( list );
   free( text );
   free( p );
   bn_tok_free( tok );

   return 0;
}
