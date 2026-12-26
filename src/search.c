/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: search.c
 *
 */

/* The order of the fragments comes from the BM25 formula and the forms of
 * Polish words are recognised by a list of endings, so nothing is trained.
 *
 * This file is in UTF-8, because the endings and the function words have Polish
 * letters.
 */
#include "spatia.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define FRAGMENT_BYTES 600    /* a fragment takes whole paragraphs until it has at least this many bytes */
#define WORD_BYTES     64     /* longer words are compared by their beginning */
#define MAX_STEMS      32
#define MIN_LETTERS    3      /* a shorter stem would fit too many words */
#define BM25_K1        1.2
#define BM25_B         0.75

typedef struct
{
   const unsigned char *body;         /* the text the fragment comes from */
   int                  text;
   long                 start;
   long                 end;
   long                 line;
   long                 chapter;      /* the heading goes from chapter to chapterEnd */
   long                 chapterEnd;
   long                 words;
} fragment;

struct bn_search
{
   int       texts;
   fragment *list;
   long      count;
   long      room;
   double    words;    /* in all fragments */
};

/* The possible stems of one word. The first one is the whole word. */
typedef struct
{
   int  count;
   char stem[ MAX_STEMS ][ WORD_BYTES ];
} stems;

/* An ending and what replaces it in the stem. The words have already gone
 * through foldWord, so ą is written as ę and ó as o.
 */
static const char *const s_endings[][ 2 ] =
{
   /* Endings of nouns and adjectives. */
   { "a", "" },    { "e", "" },    { "ę", "" },    { "i", "" },    { "o", "" },    { "u", "" },    { "y", "" },
   { "ia", "" },   { "ie", "" },   { "ię", "" },   { "io", "" },   { "iu", "" },   { "em", "" },   { "iem", "" },
   { "om", "" },   { "iom", "" },  { "ow", "" },   { "owi", "" },  { "iowi", "" }, { "owie", "" }, { "mi", "" },
   { "ami", "" },  { "iami", "" }, { "ach", "" },  { "iach", "" }, { "ej", "" },   { "iej", "" },  { "ego", "" },
   { "iego", "" }, { "emu", "" },  { "iemu", "" }, { "im", "" },   { "ym", "" },   { "ich", "" },  { "ych", "" },
   { "imi", "" },  { "ymi", "" },

   /* Endings of verbs, as in kochać, kochał and kochają. */
   { "ć", "" },    { "ł", "" },    { "ła", "" },   { "ło", "" },   { "li", "" },   { "ły", "" },   { "łem", "" },
   { "łam", "" },  { "łeś", "" },  { "łaś", "" },  { "m", "" },    { "ję", "" },

   /* Softened consonants, as in lalka and lalce, noga and nodze, student and
    * studenci, Wisła and Wiśle, gość and gościa.
    */
   { "ce", "k" },    { "cy", "k" },    { "dze", "g" },   { "cie", "t" },   { "ci", "t" },    { "dzie", "d" },
   { "dzi", "d" },   { "rze", "r" },   { "rzy", "r" },   { "le", "ł" },    { "sze", "ch" },  { "szy", "ch" },
   { "ście", "st" }, { "ści", "st" },  { "śle", "sł" },  { "ć", "c" },     { "ń", "n" },     { "ś", "s" },
   { "ź", "z" },

   /* The letter e that comes and goes, as in majątek and majątku, kupiec and
    * kupca, wojen and wojna, Paweł and Pawła, Mincel and Mincla, ojciec and
    * ojca.
    */
   { "ek", "k" },    { "iek", "k" },   { "ec", "c" },    { "iec", "c" },   { "ciec", "c" },  { "en", "n" },
   { "ien", "n" },   { "eł", "ł" },    { "el", "l" },    { "iel", "l" },   { "er", "r" },    { "ier", "r" }
};

/* Question words and other function words after foldWord. They do not tell what
 * to look for.
 */
static const char *const s_common[] =
{
   "a", "aby", "albo", "ale", "bo", "by", "być", "był", "była", "było", "były", "byli", "będzie",
   "co", "czego", "czemu", "czy", "czyj", "czyja", "czyje", "czym", "dla", "dlaczego", "do", "dokęd",
   "gdy", "gdzie", "i", "ich", "ile", "ilu", "im", "jacy", "jak", "jaka", "jakę", "jaki", "jakich",
   "jakie", "jakiego", "jakiej", "jakiemu", "jakim", "jakimi", "jako", "je", "jego", "jej", "jemu", "jest",
   "kiedy", "kim", "kogo", "komu", "kto", "ktora", "ktorę", "ktore", "ktorego", "ktorej", "ktoremu",
   "ktory", "ktorych", "ktorym", "ktorymi", "ktorzy", "lub", "ma", "mi", "mu", "na", "nad", "nie", "niej",
   "nim", "o", "od", "on", "ona", "one", "oni", "ono", "oraz", "po", "pod", "przed", "przez", "przy",
   "się", "skęd", "sę", "ta", "tak", "te", "tego", "tej", "temu", "ten", "to", "tu", "tych", "tym", "tę",
   "u", "w", "we", "więc", "z", "za", "ze", "że"
};

/* The number of bytes of the letter or digit at the beginning of s, or 0 when
 * there is something else. There are left bytes to the end of the text, at
 * least 1.
 *
 * Polish letters have two bytes in UTF-8. Polish quotation marks, the dash and
 * the ellipsis have three, so they separate words.
 */
static int letterBytes( const unsigned char *s, long left )
{
   if( ( s[ 0 ] >= 'a' && s[ 0 ] <= 'z' ) || ( s[ 0 ] >= 'A' && s[ 0 ] <= 'Z' ) || ( s[ 0 ] >= '0' && s[ 0 ] <= '9' ) )
      return 1;

   if( left > 1 && s[ 0 ] >= 0xC3 && s[ 0 ] <= 0xDF && ( s[ 1 ] & 0xC0 ) == 0x80 )
      return 2;

   return 0;
}

/* Finds the next word from *at and before end. The number of its bytes is
 * returned, or 0 when there is none, and *at is moved to its beginning.
 */
static long nextWord( const unsigned char *text, long end, long *at )
{
   long start = *at;
   long stop;
   int  size;

   while( start < end && letterBytes( text + start, end - start ) == 0 )
      ++start;

   stop = start;
   while( stop < end && ( size = letterBytes( text + stop, end - stop ) ) > 0 )
      stop += size;

   *at = start;

   return stop - start;
}

/* Prepares a word for comparing. The letters become lower case, ą becomes ę
 * as in rąk and ręka, and ó becomes o as in Bóg and Boga. The result goes
 * to word[ WORD_BYTES ] and its number of bytes is returned.
 */
static int foldWord( const unsigned char *text, long length, char *word )
{
   int size = 0;

   for( long i = 0; i < length && size < WORD_BYTES - 2; )
   {
      unsigned char first = text[ i ];
      unsigned char second;

      if( first < 0x80 )
      {
         word[ size++ ] = ( char )IIF( first >= 'A' && first <= 'Z', first - 'A' + 'a', first );
         ++i;
         continue;
      }

      second = text[ i + 1 ];
      i += 2;

      if( first == 0xC3 && second <= 0x9E && second != 0x97 )                                   /* Ó, É, Ü */
         second += 0x20;
      else if( first == 0xC4 && ( second == 0x84 || second == 0x86 || second == 0x98 ) )        /* Ą, Ć, Ę */
         ++second;
      else if( first == 0xC5 && ( second == 0x81 || second == 0x83 || second == 0x9A ||         /* Ł, Ń, Ś */
                                  second == 0xB9 || second == 0xBB ) )                          /* Ź, Ż */
         ++second;

      if( first == 0xC4 && second == 0x85 )        /* ą */
         second = 0x99;

      if( first == 0xC3 && second == 0xB3 )        /* ó */
      {
         word[ size++ ] = 'o';
      }
      else
      {
         word[ size++ ] = ( char ) first;
         word[ size++ ] = ( char ) second;
      }
   }
   word[ size ] = '\0';

   return size;
}

static int countLetters( const char *word )
{
   int letters = 0;

   for( ; *word; ++word )
   {
      if( ( ( unsigned char ) *word & 0xC0 ) != 0x80 )
         ++letters;
   }

   return letters;
}

/* Finds all stems of a word after foldWord, which are the word itself and the
 * word without every ending that fits.
 */
static void findStems( const char *word, int size, stems *set )
{
   memcpy( set->stem[ 0 ], word, ( size_t ) size + 1 );
   set->count = 1;

   for( size_t i = 0; i < sizeof( s_endings ) / sizeof( s_endings[ 0 ] ) && set->count < MAX_STEMS; ++i )
   {
      int   ending = ( int ) strlen( s_endings[ i ][ 0 ] );
      int   tail = ( int ) strlen( s_endings[ i ][ 1 ] );
      int   keep = size - ending;
      char *stem = set->stem[ set->count ];

      /* The replacement is never longer than the ending, so the stem fits in
       * WORD_BYTES.
       */
      if( keep < 1 || memcmp( word + keep, s_endings[ i ][ 0 ], ( size_t ) ending ) != 0 )
         continue;

      memcpy( stem, word, ( size_t ) keep );
      memcpy( stem + keep, s_endings[ i ][ 1 ], ( size_t ) tail + 1 );

      if( countLetters( stem ) >= MIN_LETTERS )
         ++set->count;
   }
}

/* Two words are taken as forms of one word when they have a common stem. */
static int sameWord( const stems *a, const stems *b )
{
   for( int i = 0; i < a->count; ++i )
   {
      for( int j = 0; j < b->count; ++j )
      {
         if( strcmp( a->stem[ i ], b->stem[ j ] ) == 0 )
            return 1;
      }
   }

   return 0;
}

static int isCommon( const char *word )
{
   for( size_t i = 0; i < sizeof( s_common ) / sizeof( s_common[ 0 ] ); ++i )
   {
      if( strcmp( word, s_common[ i ] ) == 0 )
         return 1;
   }

   return 0;
}

/* The heading of a chapter is one line that starts with a Roman numeral, a full
 * stop and a space, like IV. Powrót.
 */
static int isChapter( const unsigned char *s, long length )
{
   long i = 0;

   while( i < length && ( s[ i ] == 'I' || s[ i ] == 'V' || s[ i ] == 'X' || s[ i ] == 'L' || s[ i ] == 'C' ) )
      ++i;

   return i > 0 && i + 1 < length && s[ i ] == '.' && s[ i + 1 ] == ' ' &&
          memchr( s, '\n', ( size_t ) length ) == NULL;
}

/* Adds the open fragment to the list and starts the next one. */
static void closeFragment( bn_search *search, fragment *open )
{
   fragment *last = IIF( search->count > 0, &search->list[ search->count - 1 ], NULL );
   long      at = open->start;
   long      length;

   if( open->end == open->start )
      return;

   open->words = 0;
   while( ( length = nextWord( open->body, open->end, &at ) ) > 0 )
   {
      ++open->words;
      at += length;
   }
   search->words += ( double ) open->words;

   if( open->end - open->start < FRAGMENT_BYTES && last && last->text == open->text &&
       last->chapter == open->chapter && last->chapterEnd == open->chapterEnd )
   {
      /* A short end of a chapter belongs to the previous fragment. */
      last->end = open->end;
      last->words += open->words;
   }
   else
   {
      if( search->count == search->room )
      {
         long      room = IIF( search->room > 0, 2 * search->room, 1024 );
         fragment *list = bn_alloc( ( size_t ) room, sizeof( fragment ) );

         if( search->count > 0 )
            memcpy( list, search->list, ( size_t ) search->count * sizeof( fragment ) );
         free( search->list );
         search->list = list;
         search->room = room;
      }
      search->list[ search->count++ ] = *open;
   }

   open->start = open->end;
}

bn_search *bn_search_new( void )
{
   return bn_alloc( 1, sizeof( bn_search ) );
}

void bn_search_free( bn_search *search )
{
   if( search )
   {
      free( search->list );
      free( search );
   }
}

void bn_search_add( bn_search *search, const unsigned char *text, long count )
{
   fragment open = { 0 };    /* empty as long as end == start */
   long     line = 1;
   long     at = 0;

   open.body = text;
   open.text = search->texts++;

   for( ;; )
   {
      long start;
      long first;

      while( at < count && text[ at ] == '\n' )
      {
         ++at;
         ++line;
      }
      if( at >= count )
         break;

      /* A paragraph goes to an empty line or to the end of the text. */
      start = at;
      first = line;
      while( at < count && !( text[ at ] == '\n' && ( at + 1 == count || text[ at + 1 ] == '\n' ) ) )
      {
         if( text[ at ] == '\n' )
            ++line;
         ++at;
      }

      if( isChapter( text + start, at - start ) )
      {
         closeFragment( search, &open );
         open.chapter = start;
         open.chapterEnd = at;
         continue;
      }

      if( open.end == open.start )
      {
         open.start = start;
         open.line = first;
      }
      open.end = at;

      if( open.end - open.start >= FRAGMENT_BYTES )
         closeFragment( search, &open );
   }

   closeFragment( search, &open );
}

long bn_search_count( const bn_search *search )
{
   return search->count;
}

/* Divides the question into words. The stems of the word terms[ i ] go to
 * wanted[ i ].
 */
static int readQuestion( const char *question, bn_term *terms, stems *wanted, int maxTerms )
{
   const unsigned char *text = ( const unsigned char * ) question;
   long                 end = ( long ) strlen( question );
   long                 at = 0;
   long                 length;
   int                  count = 0;

   while( count < maxTerms && ( length = nextWord( text, end, &at ) ) > 0 )
   {
      bn_term *term = &terms[ count ];
      char     word[ WORD_BYTES ];
      int      size = foldWord( text + at, length, word );

      findStems( word, size, &wanted[ count ] );
      term->word = question + at;
      term->length = ( int ) length;
      term->skipped = isCommon( word );
      term->fragments = 0;

      for( int i = 0; i < count; ++i )
      {
         if( !terms[ i ].skipped && sameWord( &wanted[ i ], &wanted[ count ] ) )
            term->skipped = 1;
      }

      at += length;
      ++count;
   }

   return count;
}

/* Adds to found[ i ] how many times word i of the question is in the fragment.
 */
static void countWords( const fragment *part, const bn_term *terms, const stems *wanted, int count, int *found )
{
   long at = part->start;
   long length;

   while( ( length = nextWord( part->body, part->end, &at ) ) > 0 )
   {
      char  word[ WORD_BYTES ];
      int   size = foldWord( part->body + at, length, word );
      int   ready = 0;
      stems seen;

      for( int i = 0; i < count; ++i )
      {
         /* Words with a common stem start with the same letter, so most words
          * are skipped at once.
          */
         if( terms[ i ].skipped || wanted[ i ].stem[ 0 ][ 0 ] != word[ 0 ] )
            continue;

         if( !ready )
         {
            findStems( word, size, &seen );
            ready = 1;
         }

         if( sameWord( &wanted[ i ], &seen ) )
            ++found[ i ];
      }

      at += length;
   }
}

int bn_search_find( const bn_search *search, const char *question, bn_term *terms, int maxTerms, int *termCount,
                    bn_quote *quotes, int maxQuotes )
{
   stems *wanted = bn_alloc( ( size_t ) maxTerms, sizeof( stems ) );
   int    used = readQuestion( question, terms, wanted, maxTerms );
   int   *found = bn_alloc( ( size_t ) search->count * ( size_t ) used, sizeof( int ) );
   double average = IIF( search->count > 0, search->words / ( double ) search->count, 0 );
   int    count = 0;

   for( long f = 0; f < search->count; ++f )
   {
      int *row = found + f * used;

      countWords( &search->list[ f ], terms, wanted, used, row );
      for( int i = 0; i < used; ++i )
      {
         if( row[ i ] > 0 )
            ++terms[ i ].fragments;
      }
   }

   for( long f = 0; f < search->count; ++f )
   {
      const fragment *part = &search->list[ f ];
      const int      *row = found + f * used;
      double          score = 0;
      int             words = 0;
      int             place = count;

      for( int i = 0; i < used; ++i )
      {
         double with;
         double without;
         double rare;
         double size;

         if( row[ i ] == 0 )
            continue;

         /* A word that is rare in the text weighs more, and repeating it in one
          * fragment adds less and less.
          */
         with = ( double ) terms[ i ].fragments;
         without = ( double ) search->count - with;
         rare = log( 1 + ( without + 0.5 ) / ( with + 0.5 ) );
         size = BM25_K1 * ( 1 - BM25_B + BM25_B * ( double ) part->words / average );
         score += rare * row[ i ] * ( BM25_K1 + 1 ) / ( row[ i ] + size );
         ++words;
      }

      if( words == 0 )
         continue;

      /* The best quote comes first. When two scores are equal, the fragment
       * that is earlier in the text comes first.
       */
      while( place > 0 && quotes[ place - 1 ].score < score )
         --place;

      if( place >= maxQuotes )
         continue;

      if( count < maxQuotes )
         ++count;
      for( int i = count - 1; i > place; --i )
         quotes[ i ] = quotes[ i - 1 ];

      quotes[ place ].text = part->text;
      quotes[ place ].start = part->start;
      quotes[ place ].length = part->end - part->start;
      quotes[ place ].line = part->line;
      quotes[ place ].chapter = part->chapter;
      quotes[ place ].chapterLength = part->chapterEnd - part->chapter;
      quotes[ place ].words = words;
      quotes[ place ].score = score;
   }

   free( wanted );
   free( found );
   *termCount = used;

   return count;
}

/* Checks whether a sentence ends at text[ at ]. It ends with a full stop, an
 * exclamation mark, a question mark or an ellipsis, which is E2 80 A6, followed
 * by a space, the end of the line or the end of the fragment. A full stop after
 * a single letter belongs to an abbreviation, as in J. Mincel. The number of
 * bytes of the mark is returned, or 0 when the sentence does not end here.
 */
static int sentenceEnd( const unsigned char *text, long at, long start, long end )
{
   int size = 0;

   if( text[ at ] == '.' || text[ at ] == '!' || text[ at ] == '?' )
      size = 1;
   else if( at + 2 < end && text[ at ] == 0xE2 && text[ at + 1 ] == 0x80 && text[ at + 2 ] == 0xA6 )
      size = 3;
   if( size == 0 )
      return 0;

   /* When there are several marks in a row, the sentence ends with the last
    * one, because after each earlier one there is a mark and not a space.
    */
   if( at + size < end && text[ at + size ] != ' ' && text[ at + size ] != '\n' )
      return 0;
   if( size == 1 && text[ at ] == '.' && at > start )
   {
      /* The letter before the full stop and the character before it are found
       * by their first bytes in UTF-8, so a word like mydło is not taken for
       * an abbreviation.
       */
      long letter = at - 1;
      long before;

      while( letter > start && ( text[ letter ] & 0xC0 ) == 0x80 )
         --letter;
      before = letter - 1;
      while( before > start && ( text[ before ] & 0xC0 ) == 0x80 )
         --before;
      if( letterBytes( text + letter, end - letter ) > 0 &&
          ( letter == start || letterBytes( text + before, end - before ) == 0 ) )
         return 0;
   }

   return size;
}

double bn_search_sentence( const bn_search *search, const char *question, const bn_term *terms, int termCount,
                           const bn_quote *quote, long *start, long *length )
{
   const unsigned char *body = NULL;
   bn_term             *mine = bn_alloc( ( size_t ) termCount + 1, sizeof( bn_term ) );
   stems               *wanted = bn_alloc( ( size_t ) termCount + 1, sizeof( stems ) );
   int                 *seen = bn_alloc( ( size_t ) termCount + 1, sizeof( int ) );
   long                 end = quote->start + quote->length;
   long                 from = quote->start;
   double               best = 0;

   for( long f = 0; f < search->count && body == NULL; ++f )
   {
      if( search->list[ f ].text == quote->text && search->list[ f ].start == quote->start )
         body = search->list[ f ].body;
   }

   *start = quote->start;
   *length = 0;
   if( body == NULL || readQuestion( question, mine, wanted, termCount ) != termCount )
   {
      free( mine );
      free( wanted );
      free( seen );
      return 0;
   }

   while( from < end )
   {
      long   stop = from;
      long   at;
      long   size;
      int    mark = 0;
      double weight = 0;

      /* A sentence goes to its end mark or to an empty line. */
      while( stop < end && !( mark = sentenceEnd( body, stop, from, end ) ) &&
             !( body[ stop ] == '\n' && stop + 1 < end && body[ stop + 1 ] == '\n' ) )
         ++stop;
      stop += mark;

      memset( seen, 0, ( size_t ) termCount * sizeof( int ) );
      at = from;
      while( ( size = nextWord( body, stop, &at ) ) > 0 )
      {
         char  word[ WORD_BYTES ];
         int   bytes = foldWord( body + at, size, word );
         stems set;
         int   ready = 0;

         for( int i = 0; i < termCount; ++i )
         {
            if( mine[ i ].skipped || seen[ i ] || wanted[ i ].stem[ 0 ][ 0 ] != word[ 0 ] )
               continue;
            if( !ready )
            {
               findStems( word, bytes, &set );
               ready = 1;
            }
            if( sameWord( &wanted[ i ], &set ) )
            {
               double with = ( double ) terms[ i ].fragments;

               seen[ i ] = 1;
               weight += log( 1 + ( ( double ) search->count - with + 0.5 ) / ( with + 0.5 ) );
            }
         }
         at += size;
      }

      /* When two sentences weigh the same, the earlier one wins. */
      if( weight > best )
      {
         long first = from;
         long last = stop;

         while( first < last && ( body[ first ] == ' ' || body[ first ] == '\n' ) )
            ++first;
         while( last > first && ( body[ last - 1 ] == ' ' || body[ last - 1 ] == '\n' ) )
            --last;
         best = weight;
         *start = first;
         *length = last - first;
      }

      from = IIF( stop > from, stop, from + 1 );
   }

   free( mine );
   free( wanted );
   free( seen );

   return best;
}

void bn_assist( const bn_search *search, const char *question, bn_answer *answer )
{
   double best = -1;

   memset( answer, 0, sizeof( *answer ) );
   answer->got = bn_search_find( search, question, answer->terms, BN_ANSWER_TERMS, &answer->termCount,
                                 answer->quotes, BN_ANSWER_QUOTES );

   for( int i = 0; i < answer->termCount; ++i )
   {
      if( answer->terms[ i ].skipped )
         continue;
      ++answer->content;
      if( answer->terms[ i ].fragments == 0 )
         ++answer->unknown;
   }
   answer->cover = IIF( answer->content > 0 && answer->got > 0, ( double ) answer->quotes[ 0 ].words / answer->content, 0 );

   if( answer->got < 1 || answer->content == 0 )
      answer->kind = BN_ANSWER_NOTHING;
   else if( answer->unknown >= BN_REFUSE_UNKNOWN )
      answer->kind = BN_ANSWER_UNKNOWN;
   else if( answer->cover < BN_REFUSE_COVER )
      answer->kind = BN_ANSWER_COVER;
   else
      answer->kind = BN_ANSWER_QUOTE;

   if( answer->kind != BN_ANSWER_QUOTE )
      return;

   for( int q = 0; q < answer->got && q < BN_CITE_FROM; ++q )
   {
      long   at;
      long   length;
      double weight = bn_search_sentence( search, question, answer->terms, answer->termCount, &answer->quotes[ q ],
                                          &at, &length );

      if( weight > best )
      {
         best = weight;
         answer->pick = q;
         answer->start = at;
         answer->length = length;
      }
   }

   /* The line of the quote is the first line of the fragment plus the line ends
    * before the quote.
    */
   answer->line = answer->quotes[ answer->pick ].line;
   for( long f = 0; f < search->count; ++f )
   {
      const fragment *part = &search->list[ f ];

      if( part->text == answer->quotes[ answer->pick ].text && part->start == answer->quotes[ answer->pick ].start )
      {
         for( long i = part->start; i < answer->start; ++i )
            answer->line += part->body[ i ] == '\n';
         break;
      }
   }
}

char *bn_assist_prompt( const bn_search *search, const bn_answer *answer, const char *question, long *size )
{
   static const char dash[] = "\n\n\xE2\x80\x94 ";   /* an empty line, a dash and a space */
   const unsigned char *body = NULL;
   long                 length = 0;
   long                 asked = ( long ) strlen( question );
   long                 dashed = ( long ) strlen( dash );
   char                *prompt;

   if( answer->got > 0 )
   {
      for( long f = 0; f < search->count && body == NULL; ++f )
      {
         if( search->list[ f ].text == answer->quotes[ 0 ].text && search->list[ f ].start == answer->quotes[ 0 ].start )
            body = search->list[ f ].body;
      }
      if( body )
         length = answer->quotes[ 0 ].length;
   }

   *size = length + dashed + asked + dashed;
   prompt = bn_alloc( ( size_t ) *size + 1, 1 );
   if( body )
      memcpy( prompt, body + answer->quotes[ 0 ].start, ( size_t ) length );
   memcpy( prompt + length, dash, ( size_t ) dashed );
   memcpy( prompt + length + dashed, question, ( size_t ) asked );
   memcpy( prompt + length + dashed + asked, dash, ( size_t ) dashed );

   return prompt;
}
