/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Library...: Spatia
 * File......: tokenizer.c
 *
 */

/* The tokens 0 to 255 are bytes and the next ones, from 256 up, are rules in
 * the order in which they were made. The text is first divided into chunks,
 * which are words, and no pair crosses their borders.
 */
#include "spatia.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FILE_HEADER        "SPATIA-BPE 1"
#define MAX_RULES          ( BN_TOK_MAX_VOCAB - BN_TOK_BYTES )

/* The key of a pair is a * 65536 + b, because both tokens are smaller than
 * 65536.
 */
#define PAIR_KEY( a, b )   ( ( ( uint32_t ) ( a ) << 16 ) | ( uint32_t ) ( b ) )
#define PAIR_LEFT( key )   ( ( int ) ( ( key ) >> 16 ) )
#define PAIR_RIGHT( key )  ( ( int ) ( ( key ) & 0xFFFF ) )

enum { CLASS_SPACE = 1, CLASS_LETTER, CLASS_DIGIT, CLASS_OTHER };

/* ---------------------------------------------------------------------------------------------
   Numbers stored under the keys of pairs
   --------------------------------------------------------------------------------------------- */

typedef struct
{
   uint32_t  key;
   int       used;
   long long value;
} pair_slot;

typedef struct
{
   pair_slot *slots;
   size_t     size;     /* a power of two */
   size_t     count;
} pair_map;

static size_t s_hash( uint32_t key )
{
   key ^= key >> 16;
   key *= 0x7feb352dU;
   key ^= key >> 15;
   key *= 0x846ca68bU;
   key ^= key >> 16;

   return key;
}

static int s_map_init( pair_map *map, size_t size )
{
   map->slots = calloc( size, sizeof( pair_slot ) );
   map->size  = IIF( map->slots, size, 0 );
   map->count = 0;

   return map->slots != NULL;
}

static void s_map_free( pair_map *map )
{
   free( map->slots );
   map->slots = NULL;
   map->size  = 0;
   map->count = 0;
}

/* The slot of a key, which is the one it already has or the first free one. */
static pair_slot *s_map_slot( const pair_map *map, uint32_t key )
{
   size_t i = s_hash( key ) & ( map->size - 1 );

   while( map->slots[ i ].used && map->slots[ i ].key != key )
      i = ( i + 1 ) & ( map->size - 1 );

   return &map->slots[ i ];
}

/* The value of a key for reading, or NULL when there is no such key. */
static const long long *s_map_find( const pair_map *map, uint32_t key )
{
   const pair_slot *slot = s_map_slot( map, key );

   return IIF( slot->used, &slot->value, NULL );
}

/* The value of a key for changing. A new key starts from zero. NULL is returned
 * when there is not enough memory.
 */
static long long *s_map_at( pair_map *map, uint32_t key )
{
   pair_slot *slot = s_map_slot( map, key );

   if( slot->used )
      return &slot->value;

   /* The table is at most half full, so a free slot is always found. */
   if( ( map->count + 1 ) * 2 > map->size )
   {
      pair_map bigger;

      if( ! s_map_init( &bigger, map->size * 2 ) )
         return NULL;

      for( size_t i = 0; i < map->size; ++i )
         if( map->slots[ i ].used )
            *s_map_slot( &bigger, map->slots[ i ].key ) = map->slots[ i ];

      bigger.count = map->count;
      free( map->slots );
      *map = bigger;
      slot = s_map_slot( map, key );
   }

   slot->key   = key;
   slot->used  = 1;
   slot->value = 0;
   map->count++;

   return &slot->value;
}

/* ---------------------------------------------------------------------------------------------
   The dictionary of tokens
   --------------------------------------------------------------------------------------------- */

struct bn_tok
{
   int       rules;     /* number of rules */
   int       room;      /* the arrays have room for this many rules */
   int      *left;      /* rule i joins the tokens left[ i ] and right[ i ] */
   int      *right;
   size_t   *bytes;     /* length of the token 256 + i in bytes */
   pair_map  ranks;     /* the token made from a pair, under the key of this pair */
};

bn_tok *bn_tok_new( void )
{
   bn_tok *tok = calloc( 1, sizeof( bn_tok ) );

   if( tok && ! s_map_init( &tok->ranks, 64 ) )
   {
      free( tok );
      tok = NULL;
   }

   return tok;
}

void bn_tok_free( bn_tok *tok )
{
   if( tok )
   {
      free( tok->left );
      free( tok->right );
      free( tok->bytes );
      s_map_free( &tok->ranks );
      free( tok );
   }
}

void bn_tok_reset( bn_tok *tok )
{
   tok->rules = 0;
   memset( tok->ranks.slots, 0, tok->ranks.size * sizeof( pair_slot ) );
   tok->ranks.count = 0;
}

int bn_tok_vocab( const bn_tok *tok )
{
   return BN_TOK_BYTES + tok->rules;
}

int bn_tok_rules( const bn_tok *tok )
{
   return tok->rules;
}

int bn_tok_rule( const bn_tok *tok, int i, int *a, int *b )
{
   if( i < 0 || i >= tok->rules )
      return 0;

   *a = tok->left[ i ];
   *b = tok->right[ i ];

   return 1;
}

/* The length of a token in bytes. */
static size_t s_bytes( const bn_tok *tok, int id )
{
   return IIF( id < BN_TOK_BYTES, 1, tok->bytes[ id - BN_TOK_BYTES ] );
}

/* A sum of lengths that cannot overflow and stops at SIZE_MAX. */
static size_t s_add_bytes( size_t a, size_t b )
{
   return IIF( a > SIZE_MAX - b, SIZE_MAX, a + b );
}

/* Doubles the room for rules. When there is not enough memory, 0 is returned.
 */
static int s_grow( bn_tok *tok )
{
   int     room  = IIF( tok->room, tok->room * 2, 256 );
   int    *left  = realloc( tok->left, ( size_t ) room * sizeof( int ) );
   int    *right;
   size_t *bytes;

   if( left )
      tok->left = left;
   right = realloc( tok->right, ( size_t ) room * sizeof( int ) );
   if( right )
      tok->right = right;
   bytes = realloc( tok->bytes, ( size_t ) room * sizeof( size_t ) );
   if( bytes )
      tok->bytes = bytes;

   if( ! left || ! right || ! bytes )
      return 0;

   tok->room = room;

   return 1;
}

int bn_tok_add_rule( bn_tok *tok, int a, int b )
{
   int        id = bn_tok_vocab( tok );
   long long *rank;

   if( a < 0 || b < 0 || a >= id || b >= id || id >= BN_TOK_MAX_VOCAB )
      return -1;
   if( s_map_find( &tok->ranks, PAIR_KEY( a, b ) ) )
      return -1;
   if( tok->rules == tok->room && ! s_grow( tok ) )
      return -1;

   rank = s_map_at( &tok->ranks, PAIR_KEY( a, b ) );
   if( ! rank )
      return -1;
   *rank = id;

   tok->left[ tok->rules ]  = a;
   tok->right[ tok->rules ] = b;
   tok->bytes[ tok->rules ] = s_add_bytes( s_bytes( tok, a ), s_bytes( tok, b ) );
   tok->rules++;

   return id;
}

/* ---------------------------------------------------------------------------------------------
   Chunks
   --------------------------------------------------------------------------------------------- */

static int s_class( int byte )
{
   if( byte == 32 || ( byte >= 9 && byte <= 13 ) )
      return CLASS_SPACE;
   if( byte >= 128 || ( byte >= 'a' && byte <= 'z' ) || ( byte >= 'A' && byte <= 'Z' ) )
      return CLASS_LETTER;
   if( byte >= '0' && byte <= '9' )
      return CLASS_DIGIT;

   return CLASS_OTHER;
}

size_t bn_tok_chunk( const void *text, size_t pos, size_t size )
{
   const unsigned char *bytes = text;
   size_t i = pos;
   size_t end = pos + BN_TOK_MAX_CHUNK;   /* the first byte that no longer fits */
   int    cls;

   if( pos >= size )
      return 0;
   if( end > size )
      end = size;

   if( bytes[ i ] == 32 && i + 1 < end && s_class( bytes[ i + 1 ] ) != CLASS_SPACE )
      i++;

   cls = s_class( bytes[ i ] );
   i++;
   while( i < end && s_class( bytes[ i ] ) == cls )
   {
      /* The last space before a word belongs to the word. */
      if( cls == CLASS_SPACE && bytes[ i ] == 32 && i + 1 < size && s_class( bytes[ i + 1 ] ) != CLASS_SPACE )
         break;
      i++;
   }

   return i - pos;
}

/* ---------------------------------------------------------------------------------------------
   Training
   --------------------------------------------------------------------------------------------- */

/* Replaces every pair ( a, b ) with id, from left to right. The new number of
 * tokens is returned.
 */
static int s_merge( int *toks, int count, int a, int b, int id )
{
   int out = 0;

   for( int i = 0; i < count; )
   {
      if( i + 1 < count && toks[ i ] == a && toks[ i + 1 ] == b )
      {
         toks[ out++ ] = id;
         i += 2;
      }
      else
         toks[ out++ ] = toks[ i++ ];
   }

   return out;
}

/* A chunk in the text. */
typedef struct
{
   const unsigned char *start;
   int                  size;
} chunk_ref;

/* A distinct chunk as tokens. */
typedef struct
{
   int      *toks;      /* the bytes of the chunk at the start */
   int       count;     /* number of tokens */
   long long times;     /* how many times the chunk occurs in the text */
} word;

static int s_chunk_cmp( const void *pa, const void *pb )
{
   const chunk_ref *a = pa;
   const chunk_ref *b = pb;
   int              diff = memcmp( a->start, b->start, ( size_t ) IIF( a->size < b->size, a->size, b->size ) );

   return IIF( diff, diff, a->size - b->size );
}

/* Adds the pairs of one word when sign is 1 and subtracts them when it is -1.
 * When there is not enough memory, 0 is returned.
 */
static int s_count_pairs( pair_map *pairs, const word *w, int sign )
{
   for( int i = 0; i + 1 < w->count; ++i )
   {
      long long *value = s_map_at( pairs, PAIR_KEY( w->toks[ i ], w->toks[ i + 1 ] ) );

      if( ! value )
         return 0;
      *value += sign * w->times;
   }

   return 1;
}

static int s_has_pair( const word *w, int a, int b )
{
   for( int i = 0; i + 1 < w->count; ++i )
      if( w->toks[ i ] == a && w->toks[ i + 1 ] == b )
         return 1;

   return 0;
}

int bn_tok_train( bn_tok *tok, const void *text, size_t size, int vocab )
{
   const unsigned char *bytes = text;
   chunk_ref *refs;
   word      *words;
   int       *toks;
   pair_map   pairs = { NULL, 0, 0 };
   size_t     chunks = 0, unique = 0, total = 0, pos, i;
   int        ok;

   bn_tok_reset( tok );
   if( vocab > BN_TOK_MAX_VOCAB )
      vocab = BN_TOK_MAX_VOCAB;

   for( pos = 0; pos < size; pos += bn_tok_chunk( bytes, pos, size ) )
      chunks++;
   if( chunks == 0 )
      return 0;

   /* The chunks are sorted by content, so the same ones stand next to each
    * other.
    */
   refs = malloc( chunks * sizeof( chunk_ref ) );
   if( ! refs )
      return -1;
   for( pos = 0, i = 0; pos < size; ++i )
   {
      refs[ i ].start = bytes + pos;
      refs[ i ].size  = ( int ) bn_tok_chunk( bytes, pos, size );
      pos += ( size_t ) refs[ i ].size;
   }
   qsort( refs, chunks, sizeof( chunk_ref ), s_chunk_cmp );

   for( i = 0; i < chunks; ++i )
      if( i == 0 || s_chunk_cmp( &refs[ i - 1 ], &refs[ i ] ) != 0 )
      {
         unique++;
         total += ( size_t ) refs[ i ].size;
      }

   /* Every distinct chunk is kept once, with the number of its occurrences. */
   words = malloc( unique * sizeof( word ) );
   toks  = malloc( total * sizeof( int ) );
   ok    = words && toks && s_map_init( &pairs, 1024 );

   if( ok )
   {
      size_t w = 0, used = 0;

      for( i = 0; i < chunks; ++i )
      {
         if( i == 0 || s_chunk_cmp( &refs[ i - 1 ], &refs[ i ] ) != 0 )
         {
            words[ w ].toks  = toks + used;
            words[ w ].count = refs[ i ].size;
            words[ w ].times = 0;
            for( int k = 0; k < refs[ i ].size; ++k )
               toks[ used + ( size_t ) k ] = refs[ i ].start[ k ];
            used += ( size_t ) refs[ i ].size;
            w++;
         }
         words[ w - 1 ].times++;
      }

      for( w = 0; ok && w < unique; ++w )
         ok = s_count_pairs( &pairs, &words[ w ], 1 );
   }

   while( ok && bn_tok_vocab( tok ) < vocab )
   {
      long long best = 0;
      uint32_t  best_key = 0;
      int       a, b, id;

      for( i = 0; i < pairs.size; ++i )
      {
         const pair_slot *slot = &pairs.slots[ i ];

         if( slot->used && ( slot->value > best || ( slot->value == best && slot->key < best_key ) ) )
         {
            best     = slot->value;
            best_key = slot->key;
         }
      }
      if( best < 2 )
         break;

      a  = PAIR_LEFT( best_key );
      b  = PAIR_RIGHT( best_key );
      id = bn_tok_add_rule( tok, a, b );
      if( id < 0 )
      {
         ok = 0;
         break;
      }

      /* Only the words with this pair change the counts. */
      for( size_t w = 0; ok && w < unique; ++w )
         if( s_has_pair( &words[ w ], a, b ) )
         {
            s_count_pairs( &pairs, &words[ w ], -1 );
            words[ w ].count = s_merge( words[ w ].toks, words[ w ].count, a, b, id );
            ok = s_count_pairs( &pairs, &words[ w ], 1 );
         }
   }

   s_map_free( &pairs );
   free( toks );
   free( words );
   free( refs );

   return IIF( ok, tok->rules, -1 );
}

/* ---------------------------------------------------------------------------------------------
   From text to tokens
   --------------------------------------------------------------------------------------------- */

/* Uses the rules in the order in which they were made, so the oldest one that
 * fits always comes first. The new number of tokens is returned.
 */
static int s_encode_chunk( const bn_tok *tok, int *toks, int count )
{
   while( count > 1 )
   {
      long long best = BN_TOK_MAX_VOCAB;
      uint32_t  best_key = 0;

      for( int i = 0; i + 1 < count; ++i )
      {
         uint32_t         key = PAIR_KEY( toks[ i ], toks[ i + 1 ] );
         const long long *rank = s_map_find( &tok->ranks, key );

         if( rank && *rank < best )
         {
            best     = *rank;
            best_key = key;
         }
      }
      if( best == BN_TOK_MAX_VOCAB )
         break;

      count = s_merge( toks, count, PAIR_LEFT( best_key ), PAIR_RIGHT( best_key ), ( int ) best );
   }

   return count;
}

int *bn_tok_encode( const bn_tok *tok, const void *text, size_t size, size_t *count )
{
   const unsigned char *bytes = text;
   int   *ids = malloc( ( size + 1 ) * sizeof( int ) );   /* there are at most as many tokens as bytes */
   size_t used = 0;

   *count = 0;
   if( ! ids )
      return NULL;

   for( size_t pos = 0; pos < size; )
   {
      size_t len = bn_tok_chunk( bytes, pos, size );

      /* The chunk is joined directly in the array of the result. */
      for( size_t k = 0; k < len; ++k )
         ids[ used + k ] = bytes[ pos + k ];
      used += ( size_t ) s_encode_chunk( tok, ids + used, ( int ) len );
      pos  += len;
   }
   *count = used;

   return ids;
}

/* ---------------------------------------------------------------------------------------------
   From tokens to text
   --------------------------------------------------------------------------------------------- */

void *bn_tok_decode( const bn_tok *tok, const int *ids, size_t count, size_t *size )
{
   unsigned char *text, *out;
   int           *stack;
   size_t         total = 0;

   *size = 0;
   for( size_t i = 0; i < count; ++i )
   {
      if( ids[ i ] < 0 || ids[ i ] >= bn_tok_vocab( tok ) )
         return NULL;
      total = s_add_bytes( total, s_bytes( tok, ids[ i ] ) );
   }
   if( total == SIZE_MAX )
      return NULL;

   /* A rule uses only older tokens, so there are at most rules + 1 tokens on
    * the stack.
    */
   text  = malloc( total + 1 );
   stack = malloc( ( ( size_t ) tok->rules + 2 ) * sizeof( int ) );
   if( ! text || ! stack )
   {
      free( text );
      free( stack );
      return NULL;
   }

   out = text;
   for( size_t i = 0; i < count; ++i )
   {
      int top = 0;

      stack[ top++ ] = ids[ i ];
      while( top > 0 )
      {
         int id = stack[ --top ];

         if( id < BN_TOK_BYTES )
            *out++ = ( unsigned char ) id;
         else
         {
            stack[ top++ ] = tok->right[ id - BN_TOK_BYTES ];
            stack[ top++ ] = tok->left[ id - BN_TOK_BYTES ];
         }
      }
   }
   *out = 0;
   free( stack );
   *size = total;

   return text;
}

/* ---------------------------------------------------------------------------------------------
   The file of the dictionary
   --------------------------------------------------------------------------------------------- */

int bn_tok_save( const bn_tok *tok, const char *file )
{
   char *temp;
   FILE *stream = bn_temp_open( file, &temp );
   int   ok;

   if( ! stream )
      return 0;

   ok = fprintf( stream, "%s\n%d\n", FILE_HEADER, tok->rules ) > 0;
   for( int i = 0; ok && i < tok->rules; ++i )
      ok = fprintf( stream, "%d %d\n", tok->left[ i ], tok->right[ i ] ) > 0;

   return bn_temp_close( stream, file, temp, ok );
}

/* Finds the next line without its end, which is LF or CRLF. When there is no
 * more data, 0 is returned.
 */
static int s_line( const unsigned char *data, size_t size, size_t *pos, const unsigned char **line, size_t *len )
{
   size_t start = *pos;
   size_t end = start;

   if( start >= size )
      return 0;

   while( end < size && data[ end ] != 10 )
      end++;
   *pos = IIF( end < size, end + 1, size );
   if( end < size && end > start && data[ end - 1 ] == 13 )
      end--;

   *line = data + start;
   *len  = end - start;

   return 1;
}

/* A number written with 1 to 6 digits, or -1 when it is not a number. */
static int s_number( const unsigned char *text, size_t len )
{
   int value = 0;

   if( len < 1 || len > 6 )
      return -1;

   for( size_t i = 0; i < len; ++i )
   {
      if( s_class( text[ i ] ) != CLASS_DIGIT )
         return -1;
      value = value * 10 + ( text[ i ] - '0' );
   }

   return value;
}

int bn_tok_load( bn_tok *tok, const char *file )
{
   const unsigned char *line;
   long           bytes;
   size_t         size, len, pos = 0;
   unsigned char *data = bn_text_load( file, &bytes );
   bn_tok        *loaded = IIF( data, bn_tok_new(), NULL );
   int            count = 0;
   int            ok = loaded != NULL;

   size = ( size_t ) bytes;

   ok = ok && s_line( data, size, &pos, &line, &len ) &&
        len == strlen( FILE_HEADER ) && memcmp( line, FILE_HEADER, len ) == 0;
   ok = ok && s_line( data, size, &pos, &line, &len );
   if( ok )
   {
      count = s_number( line, len );
      ok    = count >= 0 && count <= MAX_RULES;
   }

   /* The rules go to a new dictionary, so a wrong file does not damage the
    * current one. A rule can use only tokens made before it and it cannot occur
    * twice.
    */
   for( int i = 0; ok && i < count; ++i )
   {
      size_t space = 0;

      ok = s_line( data, size, &pos, &line, &len );
      if( ok )
      {
         while( space < len && line[ space ] != ' ' )
            space++;
         ok = space < len &&
              bn_tok_add_rule( loaded, s_number( line, space ),
                               s_number( line + space + 1, len - space - 1 ) ) >= 0;
      }
   }

   /* The file cannot have more lines than its second line says. */
   ok = ok && pos >= size;

   if( ok )
   {
      bn_tok old = *tok;

      *tok    = *loaded;
      *loaded = old;
   }
   bn_tok_free( loaded );
   free( data );

   return ok;
}

uint64_t bn_tok_checksum( const bn_tok *tok )
{
   uint64_t sum = 0xcbf29ce484222325ULL;

   for( int i = 0; i < tok->rules; ++i )
   {
      uint32_t key = PAIR_KEY( tok->left[ i ], tok->right[ i ] );

      for( int shift = 0; shift < 32; shift += 8 )
      {
         sum ^= ( key >> shift ) & 0xFF;
         sum *= 0x100000001b3ULL;
      }
   }

   return sum;
}

/* ---------------------------------------------------------------------------------------------
   Text as tokens of the model
   --------------------------------------------------------------------------------------------- */

bn_token *bn_text_tokens( const char *file, const char *dictionary, long *count, long *predicted, int *vocab )
{
   long           size;
   unsigned char *text = bn_text_load( file, &size );
   bn_token      *tokens = NULL;

   *count = 0;
   *predicted = 0;
   *vocab = 0;
   if( text == NULL )
      return NULL;

   if( dictionary == NULL || strcmp( dictionary, "-" ) == 0 )
   {
      tokens = malloc( ( size_t ) size * sizeof( bn_token ) );
      if( tokens )
      {
         for( long i = 0; i < size; ++i )
            tokens[ i ] = text[ i ];
         *count = size;
         *predicted = size - 1;
         *vocab = BN_TOK_BYTES;
      }
   }
   else
   {
      bn_tok *tok = bn_tok_new();
      size_t  used = 0;
      int    *ids = IIF( tok && bn_tok_load( tok, dictionary ), bn_tok_encode( tok, text, ( size_t ) size, &used ), NULL );

      tokens = IIF( ids && used > 0, malloc( used * sizeof( bn_token ) ), NULL );
      if( tokens )
      {
         for( size_t i = 0; i < used; ++i )
            tokens[ i ] = ( bn_token ) ids[ i ];
         *count = ( long ) used;
         *predicted = size - ( long ) s_bytes( tok, ids[ 0 ] );
         *vocab = bn_tok_vocab( tok );
      }
      free( ids );
      bn_tok_free( tok );
   }
   free( text );

   return tokens;
}
