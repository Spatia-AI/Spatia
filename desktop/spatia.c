/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: spatia.c
 *
 */

#include "spatia.h"

#undef IIF
#include "spatia-desktop.h"

#include <dirent.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <utime.h>

#if defined( _WIN32 )
   #include <windows.h>
   #include <direct.h>
   #define MAKE_FOLDER( path ) _mkdir( path )
   #define SLASH               '\\'
#else
   #define MAKE_FOLDER( path ) mkdir( path, 0755 )
   #define SLASH               '/'
#endif

#define TITLE_BYTES  100

#define SURE         50

#define CACHE_SIZE   2000
#define CACHE_THETA  0.1
#define CACHE_LAMBDA 0.1

#define ID_BYTES     32
#define USER_BYTES   64
#define PATH_BYTES   1100
#define HEADER       "SPATIA-CHAT 1\n"

typedef struct
{
   xBool user;
   int   sure;
   char *text;
} Message;

typedef struct
{
   char    *title;
   Message *items;
   int      count;
   int      room;
} Chat;

typedef struct
{
   char  *data;
   size_t length;
   size_t room;
} Text;

typedef struct
{
   char   id[ ID_BYTES ];
   char   title[ TITLE_BYTES + 1 ];
   time_t time;
} Entry;

static WebWindow *window = NULL;
static char       folder[ 1024 ];
static char       settingsFile[ 1024 ];

#define SECTIONS 5

static WebControl *list;
static WebControl *chatView;
static WebControl *againButton;
static WebControl *account;
static WebControl *settings;
static WebControl *sections;
static WebControl *pages[ SECTIONS ];

static const char *sectionIds[ SECTIONS ] = { "general", "writing", "profile", "data", "about" };

static WebControl *newButton;
static WebControl *themeChoice;
static WebControl *languageCombo;
static WebControl *styleChoice;
static WebControl *lengthCombo;
static WebControl *temperatureCombo;
static WebControl *penaltyCombo;
static WebControl *continuityCheck;
static WebControl *writingLabel;
static WebControl *nameEdit;
static WebControl *dataLabel;
static WebControl *aboutLabel;

#define LEVELS 6

static const int temperatures[ LEVELS ] = { 0, 30, 50, 70, 100, 130 };
static const int penalties[ LEVELS ]    = { 0, 20, 50, 100, 150, 200 };

#define STYLES 3

static const struct
{
   int temperature;
   int penalty;
} styles[ STYLES ] = { { 50, 150 }, { 70, 100 }, { 100, 100 } };

#define LENGTHS 3

static const int lengths[ LENGTHS ] = { 60, 120, 240 };

static char     userName[ USER_BYTES ] = "";
static WebTheme theme                  = WEB_THEME_LIGHT;
static int      language               = 0;
static int      temperature            = 3;
static int      penalty                = 3;
static int      textLength             = 0;
static xBool    continuity             = F;
static xBool    changed                = F;

#define LANGUAGES 2

static const char *languageCodes[ LANGUAGES ] = { "en", "pl" };
static const char *languageNames[ LANGUAGES ] = { "English", "Polski" };

typedef enum
{
   SAY_NEW_CHAT,
   SAY_CHAT,
   SAY_SETTINGS,
   SAY_ABOUT,
   SAY_QUIT,
   SAY_GENERAL,
   SAY_WRITING,
   SAY_PROFILE,
   SAY_DATA,
   SAY_THEME,
   SAY_LIGHT,
   SAY_DARK,
   SAY_SYSTEM,
   SAY_LANGUAGE,
   SAY_STYLE,
   SAY_PRECISE,
   SAY_NORMAL,
   SAY_FREE,
   SAY_LENGTH,
   SAY_SHORT,
   SAY_MEDIUM,
   SAY_LONG,
   SAY_TEMPERATURE,
   SAY_MOST_PROBABLE,
   SAY_PENALTY,
   SAY_NO_PENALTY,
   SAY_POINT,
   SAY_CONTINUITY,
   SAY_LEVELS,
   SAY_NAME,
   SAY_USER,
   SAY_FOLDER,
   SAY_CODE,
   SAY_BUILT,
   SAY_MODEL,
   SAY_NOT_LOADED,
   SAY_NOT_READY,
   SAY_CHAT_SAVE,
   SAY_CHAT_LOAD,
   SAY_CHAT_DELETE,
   SAY_CHAT_RENAME,
   SAY_SETTINGS_SAVE,
   SAY_MODEL_LOAD,
   SAY_DICTIONARY_LOAD,
   SAY_TOKENS,
   SAY_NO_MODEL,
   SAY_NO_DICTIONARY,
   SAY_RUN,
   SAY_SEND,
   SAY_STOP,
   SAY_AGAIN,
   SAY_MORE,
   SAY_RENAME,
   SAY_DELETE,
   SAY_SURE,
   SAY_CLOSE,
   SAYINGS
} Saying;

static const char *sayings[ SAYINGS ][ LANGUAGES ] = {
   [SAY_NEW_CHAT]        = { "New chat", "Nowa rozmowa" },
   [SAY_CHAT]            = { "Chat", "Rozmowa" },
   [SAY_SETTINGS]        = { "Settings", "Ustawienia" },
   [SAY_ABOUT]           = { "About", "Informacje" },
   [SAY_QUIT]            = { "Quit", "Zakończ" },
   [SAY_GENERAL]         = { "General", "Ogólne" },
   [SAY_WRITING]         = { "Writing", "Pisanie" },
   [SAY_PROFILE]         = { "Profile", "Profil" },
   [SAY_DATA]            = { "Data", "Dane" },
   [SAY_THEME]           = { "Theme", "Motyw" },
   [SAY_LIGHT]           = { "☼\nLight", "☼\nJasny" },
   [SAY_DARK]            = { "☾\nDark", "☾\nCiemny" },
   [SAY_SYSTEM]          = { "◐\nSystem", "◐\nSystem" },
   [SAY_LANGUAGE]        = { "Language", "Język" },
   [SAY_STYLE]           = { "Style", "Styl" },
   [SAY_PRECISE]         = { "Precise", "Dokładny" },
   [SAY_NORMAL]          = { "Normal", "Zwykły" },
   [SAY_FREE]            = { "Free", "Swobodny" },
   [SAY_LENGTH]          = { "Length", "Długość" },
   [SAY_SHORT]           = { "Short, up to %d tokens", "Krótka, do %d tokenów" },
   [SAY_MEDIUM]          = { "Medium, up to %d tokens", "Średnia, do %d tokenów" },
   [SAY_LONG]            = { "Long, up to %d tokens", "Długa, do %d tokenów" },
   [SAY_TEMPERATURE]     = { "Temperature", "Temperatura" },
   [SAY_MOST_PROBABLE]   = { "0, always the most probable word", "0, zawsze najbardziej prawdopodobne słowo" },
   [SAY_PENALTY]         = { "Penalty for repeating", "Kara za powtórzenia" },
   [SAY_NO_PENALTY]      = { "0, none", "0, bez kary" },
   [SAY_POINT]           = { ".", "," },
   [SAY_CONTINUITY]      = { "Continuity of the chat", "Ciągłość rozmowy" },
   [SAY_LEVELS]          = { "A style sets the temperature and the penalty, and both can also be changed separately.\n"
                             "The higher the temperature, the more varied and the less certain the text.\n"
                             "The penalty makes a word written a moment ago less probable, so the model "
                             "less often repeats the same thing over and over.\n"
                             "The model can end the text before the chosen length.\n"
                             "With continuity the model reads the chat as one text, and without it every "
                             "beginning is read anew.\n"
                             "A change works from the next answer on.",
                             "Styl ustawia temperaturę i karę, a obie można też zmienić osobno.\n"
                             "Im wyższa temperatura, tym tekst bardziej różnorodny, ale mniej pewny.\n"
                             "Kara sprawia, że słowo napisane przed chwilą staje się mniej prawdopodobne, "
                             "więc model rzadziej powtarza w kółko to samo.\n"
                             "Model może skończyć tekst przed wybraną długością.\n"
                             "Z ciągłością model czyta rozmowę jak jeden tekst, a bez niej każdy początek "
                             "czyta od nowa.\n"
                             "Zmiana działa od następnej odpowiedzi." },
   [SAY_NAME]            = { "Name", "Nazwa" },
   [SAY_USER]            = { "User", "Użytkownik" },
   [SAY_FOLDER]          = { "The chats are text files on this computer, in the folder:", "Rozmowy to pliki tekstowe na tym komputerze, w folderze:" },
   [SAY_CODE]            = { "code", "kod" },
   [SAY_BUILT]           = { "built", "zbudowana" },
   [SAY_MODEL]           = { "Model:", "Model:" },
   [SAY_NOT_LOADED]      = { "not loaded", "nie wczytany" },
   [SAY_NOT_READY]       = { "Spatia - not ready", "Spatia - nie gotowa" },
   [SAY_CHAT_SAVE]       = { "The chat was not saved", "Nie zapisano rozmowy" },
   [SAY_CHAT_LOAD]       = { "The chat was not loaded", "Nie wczytano rozmowy" },
   [SAY_CHAT_DELETE]     = { "The chat was not deleted", "Nie usunięto rozmowy" },
   [SAY_CHAT_RENAME]     = { "The chat was not renamed", "Nie zmieniono nazwy rozmowy" },
   [SAY_SETTINGS_SAVE]   = { "The settings were not saved", "Nie zapisano ustawień" },
   [SAY_MODEL_LOAD]      = { "The model was not loaded: %s", "Nie wczytano modelu: %s" },
   [SAY_DICTIONARY_LOAD] = { "The dictionary was not loaded: %s", "Nie wczytano słownika: %s" },
   [SAY_TOKENS]          = { "The model has %d tokens, the dictionary %d", "Model ma %d tokenów, a słownik %d" },
   [SAY_NO_MODEL]        = { "There is no model in the folder %s", "Nie ma żadnego modelu w folderze %s" },
   [SAY_NO_DICTIONARY]   = { "No dictionary for this model (%d tokens) was found in the folders data and models in %s",
                             "Nie znaleziono słownika do tego modelu (tokenów: %d) w folderach data i models w %s" },
   [SAY_RUN]             = { "Run: spatia [model [dictionary]]", "Uruchom: spatia [model [słownik]]" },
   [SAY_SEND]            = { "Send", "Wyślij" },
   [SAY_STOP]            = { "Stop", "Zatrzymaj" },
   [SAY_AGAIN]           = { "Write again", "Napisz jeszcze raz" },
   [SAY_MORE]            = { "More", "Więcej" },
   [SAY_RENAME]          = { "Rename", "Zmień nazwę" },
   [SAY_DELETE]          = { "Delete", "Usuń" },
   [SAY_SURE]            = { "Delete?", "Usunąć?" },
   [SAY_CLOSE]           = { "Close", "Zamknij" },
};

// Return a text in the language chosen by the user
static const char *say( Saying saying )
{
   return sayings[ saying ][ language ];
}

static Chat chat = { NULL, NULL, 0, 0 };
static char current[ ID_BYTES ] = "";

static bn_lm       lm;
static bn_lm_run  *run  = NULL;
static real       *p    = NULL;
static real       *prob = NULL;

static bn_lm_small *packed = NULL;

static bn_tok *tok = NULL;

static Text        answer     = { NULL, 0, 0 };
static pthread_t   writer;
static xBool       writing    = F;
static atomic_bool stopped;
static int         number     = 0;
static int         message    = 0;
static char       *prompt     = NULL;
static long        promptSize = 0;
static int         most       = 0;
static bn_lm_style style;

static char       *replaced     = NULL;
static int         replacedSure = -1;

static double      sureSum    = 0;
static int         sureCount  = 0;

static bn_lm_cache *cache       = NULL;
static xBool        cacheReady  = F;
static char        *earlier     = NULL;
static long         earlierSize = 0;
static xBool        follows     = F;

static char problem[ PATH_BYTES + 96 ] = "";

static char modelName[ PATH_BYTES + 40 ] = "";

static char top[ PATH_BYTES + 4 ];

static void *grow( void *data, size_t size )
{
   data = realloc( data, size );
   if( data == NULL )
      exit( 1 );

   return data;
}

static void chatAdd( Chat *to, xBool user, int sure, const char *bytes, size_t length )
{
   char *text = grow( NULL, length + 1 );

   memcpy( text, bytes, length );
   text[ length ] = 0;

   if( to->count == to->room )
   {
      to->room  = to->room * 2 + 8;
      to->items = grow( to->items, ( size_t )to->room * sizeof( Message ) );
   }

   to->items[ to->count ].user   = user;
   to->items[ to->count ].sure   = sure;
   to->items[ to->count++ ].text = text;
}

// Give a chat a title, and with an empty one that of its first question
static void setTitle( Chat *to, const char *bytes, size_t length )
{
   free( to->title );
   to->title = NULL;
   if( length == 0 )
      return;

   to->title = grow( NULL, length + 1 );
   memcpy( to->title, bytes, length );
   to->title[ length ] = 0;
}

static void chatClear( Chat *to )
{
   for( int i = 0; i < to->count; ++i )
      free( to->items[ i ].text );

   free( to->items );
   free( to->title );
   to->title = NULL;
   to->items = NULL;
   to->count = to->room = 0;
}

static void put( Text *text, const char *bytes, size_t count )
{
   if( text->length + count + 1 > text->room )
   {
      text->room = ( text->length + count + 1 ) * 2;
      text->data = grow( text->data, text->room );
   }

   memcpy( text->data + text->length, bytes, count );
   text->length += count;
   text->data[ text->length ] = 0;
}

static void putText( Text *text, const char *bytes )
{
   put( text, bytes, strlen( bytes ) );
}

// Copy as much text as fits into the buffer
static void cutText( char *to, size_t size, const char *text, size_t length )
{
   if( length >= size )
   {
      length = size - 1;
      while( length > 0 && ( ( unsigned char )text[ length ] & 0xC0 ) == 0x80 )
         --length;
   }

   memcpy( to, text, length );
   to[ length ] = 0;
}

static void showError( const char *error )
{
   WebChatAdd( chatView, WEB_ROLE_ERROR, error );
}

// Put the frame around an answer that shows how sure the model was
static void showSure( int answerNumber, int sure )
{
   if( sure >= 0 )
      WebChatSetMark( chatView, answerNumber, IIF( sure >= SURE, WEB_MARK_SURE, WEB_MARK_GUESS ) );
}

// Tell whether the last answer can be written again
static xBool canWriteAgain( void )
{
   return IIF( *problem == 0 && !writing && chat.count >= 2 && !chat.items[ chat.count - 1 ].user && chat.items[ chat.count - 2 ].user,
               T, F );
}

static void showAgain( void )
{
   WebControlSetEnabled( againButton, canWriteAgain() );
}

static void showChat( void )
{
   WebChatClear( chatView );
   for( int i = 0; i < chat.count; ++i )
   {
      const Message *item = &chat.items[ i ];

      showSure( WebChatAdd( chatView, IIF( item->user, WEB_ROLE_USER, WEB_ROLE_ASSISTANT ), item->text ), item->sure );
   }
   showAgain();
}

// Make the folder .spatia in the home folder of the user
static void makeFolder( void )
{
#if defined( _WIN32 )
   const char *home = getenv( "USERPROFILE" );
#else
   const char *home = getenv( "HOME" );
#endif

   if( home == NULL )
      home = ".";

   snprintf( folder, sizeof( folder ), "%s/.spatia", home );
   MAKE_FOLDER( folder );
   snprintf( settingsFile, sizeof( settingsFile ), "%s/.spatia/settings.txt", home );
   snprintf( folder, sizeof( folder ), "%s/.spatia/chats", home );
   MAKE_FOLDER( folder );
}

// Read the whole file and add a zero at the end
static char *readFile( const char *path, long *size )
{
   FILE *file = fopen( path, "rb" );
   char *data;

   if( file == NULL )
      return NULL;

   fseek( file, 0, SEEK_END );
   *size = ftell( file );
   rewind( file );
   if( *size < 0 )
   {
      fclose( file );
      return NULL;
   }

   data = grow( NULL, ( size_t )*size + 1 );
   if( fread( data, 1, ( size_t )*size, file ) != ( size_t )*size )
      *size = 0;
   data[ *size ] = 0;
   fclose( file );

   return data;
}

// Tell whether the file name of a chat has only digits and minuses
static xBool validId( const char *id )
{
   size_t length = strlen( id );

   if( length == 0 || length >= ID_BYTES )
      return F;

   for( size_t i = 0; i < length; ++i )
      if( !( ( id[ i ] >= '0' && id[ i ] <= '9' ) || id[ i ] == '-' ) )
         return F;

   return T;
}

static void pathOf( const char *id, char *path )
{
   snprintf( path, PATH_BYTES, "%s/%s.txt", folder, id );
}

// Read a chat from its file
static xBool readChat( const char *id, Chat *to )
{
   char  path[ PATH_BYTES ];
   char *data;
   long  size, at;

   if( !validId( id ) )
      return F;

   pathOf( id, path );
   data = readFile( path, &size );
   if( data == NULL )
      return F;

   at = ( long )strlen( HEADER );
   if( size < at || strncmp( data, HEADER, strlen( HEADER ) ) != 0 )
   {
      free( data );
      return F;
   }

   while( at < size )
   {
      char          kind = data[ at ];
      char         *end;
      unsigned long length;
      long          start;
      int           sure = -1;

      if( ( kind != 'U' && kind != 'A' && kind != 'T' ) || data[ at + 1 ] != ' ' )
         break;

      length = strtoul( data + at + 2, &end, 10 );
      if( kind == 'A' && *end == ' ' && end[ 1 ] >= '0' && end[ 1 ] <= '9' )
      {
         unsigned long percent = strtoul( end + 1, &end, 10 );

         sure = ( int )IIF( percent < 100, percent, 100 );
      }
      if( *end != '\n' )
         break;

      start = ( long )( end + 1 - data );
      if( length >= ( unsigned long )( size - start ) || data[ start + ( long )length ] != '\n' )
         break;

      if( kind == 'T' )
         setTitle( to, data + start, length );
      else
         chatAdd( to, kind == 'U', sure, data + start, length );
      at = start + ( long )length + 1;
   }

   free( data );

   if( at < size )
   {
      chatClear( to );
      return F;
   }

   return T;
}

// Name a new chat after the time of its first save
static void newId( void )
{
   char   base[ 16 ];
   char   path[ PATH_BYTES ];
   time_t now = time( NULL );
   FILE  *file;

   strftime( base, sizeof( base ), "%Y%m%d-%H%M%S", localtime( &now ) );
   for( int n = 0;; ++n )
   {
      if( n == 0 )
         snprintf( current, sizeof( current ), "%s", base );
      else
         snprintf( current, sizeof( current ), "%s-%d", base, n );

      pathOf( current, path );
      file = fopen( path, "rb" );
      if( file == NULL )
         return;
      fclose( file );
   }
}

// Save a chat through a temporary file
static xBool writeChat( const char *id, const Chat *from )
{
   char  path[ PATH_BYTES ];
   char *temporary;
   FILE *file;

   pathOf( id, path );
   file = bn_temp_open( path, &temporary );
   if( file == NULL )
      return F;

   fputs( HEADER, file );
   if( from->title != NULL )
      fprintf( file, "T %lu\n%s\n", ( unsigned long )strlen( from->title ), from->title );

   for( int i = 0; i < from->count; ++i )
   {
      fprintf( file, "%c %lu", IIF( from->items[ i ].user, 'U', 'A' ), ( unsigned long )strlen( from->items[ i ].text ) );
      if( from->items[ i ].sure >= 0 )
         fprintf( file, " %d", from->items[ i ].sure );
      fputc( '\n', file );
      fputs( from->items[ i ].text, file );
      fputc( '\n', file );
   }

   return IIF( bn_temp_close( file, path, temporary, ferror( file ) == 0 ), T, F );
}

static xBool save( void )
{
   if( *current == 0 )
      newId();

   return writeChat( current, &chat );
}

static int newer( const void *a, const void *b )
{
   const Entry *x = a;
   const Entry *y = b;

   if( x->time != y->time )
      return IIF( x->time < y->time, 1, -1 );

   return -strcmp( x->id, y->id );
}

// Show the list of chats with the newest at the top
static void showList( void )
{
   DIR           *dir     = opendir( folder );
   Entry         *entries = NULL;
   int            count   = 0;
   int            space   = 0;
   struct dirent *found;
   const char   **ids, **titles;

   while( dir != NULL && ( found = readdir( dir ) ) != NULL )
   {
      size_t      length = strlen( found->d_name );
      Chat        read   = { NULL, NULL, 0, 0 };
      Entry       entry;
      char        path[ PATH_BYTES ];
      struct stat info;

      if( length < 5 || length - 4 >= ID_BYTES || strcmp( found->d_name + length - 4, ".txt" ) != 0 )
         continue;

      memcpy( entry.id, found->d_name, length - 4 );
      entry.id[ length - 4 ] = 0;
      if( !readChat( entry.id, &read ) )
         continue;

      snprintf( entry.title, sizeof( entry.title ), "%s", say( SAY_CHAT ) );
      if( read.title != NULL )
         cutText( entry.title, sizeof( entry.title ), read.title, strlen( read.title ) );
      else if( read.count > 0 && read.items[ 0 ].text[ 0 ] != 0 )
         cutText( entry.title, sizeof( entry.title ), read.items[ 0 ].text, strcspn( read.items[ 0 ].text, "\n" ) );
      chatClear( &read );

      pathOf( entry.id, path );
      entry.time = IIF( stat( path, &info ) == 0, info.st_mtime, 0 );

      if( count == space )
      {
         space   = space * 2 + 16;
         entries = grow( entries, ( size_t )space * sizeof( Entry ) );
      }
      entries[ count++ ] = entry;
   }

   if( dir != NULL )
      closedir( dir );

   if( count > 0 )
      qsort( entries, ( size_t )count, sizeof( Entry ), newer );

   ids    = grow( NULL, ( size_t )( count + 1 ) * sizeof( char * ) );
   titles = grow( NULL, ( size_t )( count + 1 ) * sizeof( char * ) );
   for( int i = 0; i < count; ++i )
   {
      ids[ i ]    = entries[ i ].id;
      titles[ i ] = entries[ i ].title;
   }

   WebListSet( list, ids, titles, count );
   WebControlSetValue( list, current );
   free( ids );
   free( titles );
   free( entries );
}

typedef struct
{
   int   number;
   xBool last;
   long  size;
   char  text[];
} Piece;

// Add the answer to the chat and save it
static void completeAnswer( xBool show )
{
   int   sure = IIF( sureCount > 0, ( int )( 100 * sureSum / IIF( sureCount > 0, sureCount, 1 ) + 0.5 ), -1 );
   xBool saved;

   for( size_t back = 1; back <= 3 && back <= answer.length; ++back )
   {
      unsigned char c = ( unsigned char )answer.data[ answer.length - back ];

      if( ( c & 0xC0 ) == 0x80 )
         continue;

      if( back < ( size_t )IIF( c >= 0xF0, 4, IIF( c >= 0xE0, 3, IIF( c >= 0xC0, 2, 1 ) ) ) )
         answer.length -= back;
      break;
   }

   if( replaced != NULL && answer.length == 0 )
   {
      putText( &answer, replaced );
      sure       = replacedSure;
      cacheReady = F;
      if( show )
         WebChatAppend( chatView, message, replaced );
   }
   free( replaced );
   replaced = NULL;

   chatAdd( &chat, F, sure, IIF( answer.data != NULL, answer.data, "" ), answer.length );
   free( answer.data );
   answer = ( Text ){ NULL, 0, 0 };
   saved  = save();
   if( !show )
      return;

   WebChatSetBusy( chatView, F );
   showSure( message, sure );
   showAgain();
   if( !saved )
      showError( say( SAY_CHAT_SAVE ) );
   showList();
}

// Add text to the answer and show it on the screen at once
static void addAnswer( const char *text )
{
   putText( &answer, text );
   WebChatAppend( chatView, message, text );
}

// End the answer that is being written
static void endAnswer( xBool show )
{
   if( !writing )
      return;

   atomic_store( &stopped, T );
   pthread_join( writer, NULL );
   writing = F;
   ++number;
   free( prompt );
   prompt = NULL;
   free( earlier );
   earlier     = NULL;
   earlierSize = 0;
   completeAnswer( show );
}

// Show the next piece of the text, in the thread of the window
static void written( WebWindow *open, void *cargo )
{
   Piece *piece = cargo;

   if( open != NULL && writing && piece->number == number )
   {
      if( piece->size > 0 )
         addAnswer( piece->text );
      if( piece->last )
         endAnswer( T );
   }

   free( piece );
}

// Pass a piece of the text from the writer to the window
static xBool handOver( const char *text, long size, xBool last )
{
   Piece *piece = grow( NULL, sizeof( Piece ) + ( size_t )size + 1 );

   piece->number = number;
   piece->last   = last;
   piece->size   = size;
   memcpy( piece->text, text, ( size_t )size );
   piece->text[ size ] = 0;
   if( WebWindowCall( window, written, piece ) )
      return T;

   free( piece );

   return F;
}

// Take every token written by the model, return 0 to stop it
static int wrote( void *cargo, const char *text, long size )
{
   UNUSED( cargo );
   if( atomic_load( &stopped ) )
      return 0;

   if( size > 0 )
   {
      sureSum += prob[ style.token ];
      ++sureCount;
   }

   return IIF( size == 0 || handOver( text, size, F ), 1, 0 );
}

// Read an earlier message into the cache, in the thread of the writer
static void readEarlier( const char *text )
{
   bn_lm_style reading = { 0 };
   long        length  = ( long )strlen( text );
   long        size;

   reading.carry = style.carry;
   if( packed )
      free( bn_lm_small_reply_style( packed, prob, tok, text, length, 0, wrote, NULL, cache, &reading, &size ) );
   else
      free( bn_lm_reply_style( &lm, p, run, prob, tok, text, length, 0, wrote, NULL, cache, &reading, &size ) );
}

// Keep the thread of the writer on the fastest processors
static void fastProcessors( void )
{
#if defined( _WIN32 )
   typedef BOOL ( WINAPI *ListSets )( PSYSTEM_CPU_SET_INFORMATION, ULONG, PULONG, HANDLE, ULONG );
   typedef BOOL ( WINAPI *TakeSets )( HANDLE, const ULONG *, ULONG );

   HMODULE                     kernel = GetModuleHandleA( "kernel32.dll" );
   ListSets                    list;
   TakeSets                    take;
   ULONG                       size  = 0;
   SYSTEM_CPU_SET_INFORMATION *sets;
   ULONG                       ids[ 64 ];
   ULONG                       count = 0;
   int                         most  = -1;
   int                         least = 256;

   if( kernel == NULL )
      return;

   list = ( ListSets )( void ( * )( void ) )GetProcAddress( kernel, "GetSystemCpuSetInformation" );
   take = ( TakeSets )( void ( * )( void ) )GetProcAddress( kernel, "SetThreadSelectedCpuSets" );
   if( list == NULL || take == NULL )
      return;

   list( NULL, 0, &size, GetCurrentProcess(), 0 );
   if( size == 0 || ( sets = malloc( size ) ) == NULL )
      return;
   if( !list( sets, size, &size, GetCurrentProcess(), 0 ) )
      size = 0;

   for( int turn = 0; turn < 2; ++turn )
   {
      for( ULONG at = 0; at < size; )
      {
         const SYSTEM_CPU_SET_INFORMATION *one = ( const void * )( ( const char * )sets + at );
         int                               class;

         if( one->Size == 0 )
            break;
         at   += one->Size;
         class = one->CpuSet.EfficiencyClass;
         if( one->Type != CpuSetInformation || one->CpuSet.Group != 0 )
            continue;

         if( turn == 0 )
         {
            most  = IIF( class > most, class, most );
            least = IIF( class < least, class, least );
         }
         else if( class == most && count < 64 )
            ids[ count++ ] = one->CpuSet.Id;
      }
   }
   free( sets );

   if( count > 0 && most > least )
      take( GetCurrentThread(), ids, count );
#endif
}

// Run the thread of the writer, where the model goes on with the beginning
static void *writeText( void *cargo )
{
   long size;

   UNUSED( cargo );
   fastProcessors();

   if( !cacheReady && ( cache != NULL || style.carry ) )
   {
      bn_lm_cache_clear( cache );
      if( packed )
         bn_lm_small_reset( packed );
      else
         bn_lm_reset( run );

      for( long at = 0; at < earlierSize && !atomic_load( &stopped ); at += ( long )strlen( earlier + at ) + 1 )
      {
         if( style.carry && at > 0 )
            readEarlier( "\n" );
         readEarlier( earlier + at );
      }
      cacheReady = !atomic_load( &stopped );
   }

   if( style.carry && follows )
      readEarlier( "\n" );

   if( packed )
      free( bn_lm_small_reply_style( packed, prob, tok, prompt, promptSize, most, wrote, NULL, cache, &style, &size ) );
   else
      free( bn_lm_reply_style( &lm, p, run, prob, tok, prompt, promptSize, most, wrote, NULL, cache, &style, &size ) );

   if( style.carry && atomic_load( &stopped ) )
      cacheReady = F;
   handOver( "", 0, T );

   return NULL;
}

// Return the number of tokens of a text
static long tokensOf( const char *text, size_t length )
{
   size_t count = length;

   if( tok != NULL && length > 0 )
   {
      count = 0;
      free( bn_tok_encode( tok, text, length, &count ) );
   }

   return ( long )count;
}

// Put in to the message at the place i, with its answer when it has one
static int exchange( int i, Text *to )
{
   const Message *item = &chat.items[ i++ ];

   to->length = 0;
   putText( to, item->text );
   if( item->user && i < chat.count && !chat.items[ i ].user )
   {
      const char *more = chat.items[ i++ ].text;
      char        last = IIF( to->length > 0, to->data[ to->length - 1 ], ' ' );

      if( *more != 0 && last != ' ' && last != '\n' && last != '\r' && last != '\t' )
         put( to, " ", 1 );
      putText( to, more );
   }

   return i;
}

// Copy the first messages of the open chat for the writer
static void copyEarlier( int messages )
{
   Text  one    = { NULL, 0, 0 };
   Text  all    = { NULL, 0, 0 };
   int  *starts = grow( NULL, ( size_t )( messages + 1 ) * sizeof( int ) );
   int   count  = 0;
   int   from;
   long  tokens = 0;

   for( int i = 0; i < messages; i = exchange( i, &one ) )
      starts[ count++ ] = i;

   for( from = count; from > 0 && tokens < CACHE_SIZE; --from )
   {
      exchange( starts[ from - 1 ], &one );
      tokens += tokensOf( one.data, one.length );
   }

   for( int k = from; k < count; ++k )
   {
      exchange( starts[ k ], &one );
      if( one.length > 0 )
         put( &all, one.data, one.length + 1 );
   }

   free( starts );
   free( one.data );
   earlier     = all.data;
   earlierSize = ( long )all.length;
}

// Give the writer the earlier messages when the cache does not hold them
static void giveEarlier( int messages )
{
   int carry = IIF( continuity, 1, 0 );

   if( style.carry != carry )
      cacheReady = F;

   style.carry = carry;
   follows     = IIF( messages > 0, T, F );
   if( !cacheReady && ( cache != NULL || carry ) )
      copyEarlier( messages );
}

// Start the writer, which goes on with the beginning
static void startAnswer( const char *begin )
{
   message = WebChatAdd( chatView, WEB_ROLE_ASSISTANT, "" );

   promptSize = ( long )strlen( begin );
   prompt     = grow( NULL, ( size_t )promptSize + 1 );
   memcpy( prompt, begin, ( size_t )promptSize + 1 );
   style.temperature = temperatures[ temperature ] / 100.0;
   style.repeat      = penalties[ penalty ] / 100.0;
   most              = lengths[ textLength ];
   sureSum           = 0;
   sureCount         = 0;
   atomic_store( &stopped, F );
   if( pthread_create( &writer, NULL, writeText, NULL ) == 0 )
   {
      writing = T;
      WebChatSetBusy( chatView, T );
      showAgain();
      return;
   }

   free( prompt );
   prompt = NULL;
   free( earlier );
   earlier     = NULL;
   earlierSize = 0;
   completeAnswer( T );
}

// Start an answer when the beginning of a text is sent
static void asked( WebControl *control, void *cargo )
{
   const char *begin = WebControlGetValue( control );

   UNUSED( cargo );
   endAnswer( T );
   WebChatAdd( chatView, WEB_ROLE_USER, begin );
   if( *problem != 0 )
   {
      showError( problem );
      return;
   }

   giveEarlier( chat.count );
   chatAdd( &chat, T, -1, begin, strlen( begin ) );
   startAnswer( begin );
}

// Write the last answer again, with the settings chosen now
static void writeAgain( WebControl *control, void *cargo )
{
   UNUSED( control );
   UNUSED( cargo );
   if( !canWriteAgain() )
      return;

   replaced     = chat.items[ --chat.count ].text;
   replacedSure = chat.items[ chat.count ].sure;
   cacheReady   = F;
   giveEarlier( chat.count - 1 );
   showChat();
   startAnswer( chat.items[ chat.count - 1 ].text );
   WebControlFocus( chatView );
}

// Return the name of a file without its folder
static const char *fileName( const char *path )
{
   const char *name = path;

   for( const char *c = path; *c; ++c )
      if( *c == '/' || *c == '\\' )
         name = c + 1;

   return name;
}

// Return the number of the first bytes in which two names agree
static size_t agreeing( const char *a, const char *b )
{
   size_t n = 0;

   while( a[ n ] != 0 && a[ n ] == b[ n ] )
      ++n;

   return n;
}

// Look for a dictionary with vocab tokens and put its path in path
static xBool findDictionary( const char *model, int vocab, char *path, size_t size )
{
   static const char *places[] = { "data", "models" };
   const char        *name     = fileName( model );
   size_t             best     = 0;
   time_t             newest   = 0;
   xBool              found    = F;

   for( int i = 0; i < 2; ++i )
   {
      char           place[ PATH_BYTES + 16 ];
      DIR           *dir;
      struct dirent *entry;

      snprintf( place, sizeof( place ), "%s%c%s", top, SLASH, places[ i ] );
      dir = opendir( place );
      while( dir != NULL && ( entry = readdir( dir ) ) != NULL )
      {
         size_t      length = strlen( entry->d_name );
         size_t      agree  = agreeing( entry->d_name, name );
         char        file[ 2 * PATH_BYTES ];
         struct stat info;
         bn_tok     *read;
         int         tokens = 0;

         if( length <= 4 || strcmp( entry->d_name + length - 4, ".bpe" ) != 0 )
            continue;

         snprintf( file, sizeof( file ), "%s%c%s", place, SLASH, entry->d_name );
         if( stat( file, &info ) != 0 )
            continue;

         if( found && ( agree < best || ( agree == best && info.st_mtime <= newest ) ) )
            continue;

         read = bn_tok_new();
         if( read != NULL && bn_tok_load( read, file ) )
            tokens = bn_tok_vocab( read );
         bn_tok_free( read );
         if( tokens != vocab )
            continue;

         snprintf( path, size, "%s", file );
         best   = agree;
         newest = info.st_mtime;
         found  = T;
      }

      if( dir != NULL )
         closedir( dir );
   }

   return found;
}

static void unload( void )
{
   bn_lm_run_free( run );
   bn_lm_small_free( packed );
   bn_lm_cache_free( cache );
   free( prob );
   free( p );
   bn_tok_free( tok );

   cache = NULL;
   run   = NULL;
   packed = NULL;
   prob  = NULL;
   p     = NULL;
   tok   = NULL;
}

// Load the model and the dictionary
static xBool load( const char *model, const char *dictionary )
{
   char found[ 2 * PATH_BYTES ];
   int  vocab = BN_TOKENS;

   cutText( modelName, sizeof( modelName ), fileName( model ), strlen( fileName( model ) ) );

   packed = bn_lm_small_load( model, &lm );
   if( packed == NULL )
      p = bn_lm_load( &lm, model );
   if( packed == NULL && p == NULL )
   {
      snprintf( problem, sizeof( problem ), say( SAY_MODEL_LOAD ), model );
      return F;
   }

   if( dictionary == NULL && lm.V == BN_TOKENS )
      dictionary = "-";
   else if( dictionary == NULL )
   {
      if( !findDictionary( model, lm.V, found, sizeof( found ) ) )
      {
         snprintf( problem, sizeof( problem ), say( SAY_NO_DICTIONARY ), lm.V, top );
         return F;
      }
      dictionary = found;
   }

   if( strcmp( dictionary, "-" ) != 0 )
   {
      tok = bn_tok_new();
      if( tok == NULL || !bn_tok_load( tok, dictionary ) )
      {
         snprintf( problem, sizeof( problem ), say( SAY_DICTIONARY_LOAD ), dictionary );
         return F;
      }
      vocab = bn_tok_vocab( tok );
   }
   if( vocab != lm.V )
   {
      snprintf( problem, sizeof( problem ), say( SAY_TOKENS ), lm.V, vocab );
      return F;
   }

   if( packed == NULL )
   {
      run = bn_lm_run_new( &lm, 1 );
      if( run == NULL )
      {
         snprintf( problem, sizeof( problem ), say( SAY_MODEL_LOAD ), model );
         return F;
      }
   }
   prob = bn_alloc( ( size_t )lm.V, sizeof( real ) );

   cache      = bn_lm_cache_new( &lm, CACHE_SIZE, CACHE_THETA, CACHE_LAMBDA );
   cacheReady = F;

   return T;
}

// Find the newest model of the folder models and put its path in path
static xBool newestModel( char *path, size_t size )
{
   char           place[ PATH_BYTES + 16 ];
   DIR           *dir;
   struct dirent *entry;
   time_t         newest = 0;
   xBool          found  = F;

   snprintf( place, sizeof( place ), "%s%cmodels", top, SLASH );
   dir = opendir( place );
   while( dir != NULL && ( entry = readdir( dir ) ) != NULL )
   {
      size_t      length = strlen( entry->d_name );
      char        file[ 2 * PATH_BYTES ];
      struct stat info;

      if( length <= 6 || strcmp( entry->d_name + length - 6, ".model" ) != 0 )
         continue;

      snprintf( file, sizeof( file ), "%s%c%s", place, SLASH, entry->d_name );
      if( stat( file, &info ) != 0 || ( found && info.st_mtime <= newest ) )
         continue;

      snprintf( path, size, "%s", file );
      newest = info.st_mtime;
      found  = T;
   }

   if( dir != NULL )
      closedir( dir );

   return found;
}

static void stop( WebControl *control, void *cargo )
{
   UNUSED( control );
   UNUSED( cargo );
   endAnswer( T );
}

static void newChat( WebControl *control, void *cargo )
{
   UNUSED( control );
   UNUSED( cargo );
   endAnswer( T );
   chatClear( &chat );
   *current = 0;
   cacheReady = F;
   showChat();
   WebControlSetValue( list, current );
   WebControlFocus( chatView );
}

static void openChat( WebControl *control, void *cargo )
{
   char id[ ID_BYTES ];
   Chat read = { NULL, NULL, 0, 0 };

   UNUSED( cargo );
   snprintf( id, sizeof( id ), "%s", WebControlGetValue( control ) );
   endAnswer( T );
   if( readChat( id, &read ) )
   {
      chatClear( &chat );
      chat = read;
      snprintf( current, sizeof( current ), "%s", id );
      cacheReady = F;
      showChat();
   }
   else
      showError( say( SAY_CHAT_LOAD ) );

   WebControlSetValue( list, current );
}

static void deleteChat( WebControl *control, const char *id, void *cargo )
{
   char path[ PATH_BYTES ];
   char temporary[ PATH_BYTES + 4 ];

   if( !validId( id ) )
      return;

   if( strcmp( id, current ) == 0 )
      endAnswer( T );

   pathOf( id, path );
   if( remove( path ) != 0 )
      showError( say( SAY_CHAT_DELETE ) );
   else
   {
      snprintf( temporary, sizeof( temporary ), "%s.tmp", path );
      remove( temporary );

      if( strcmp( id, current ) == 0 )
         newChat( control, cargo );
   }

   showList();
}

// Give a chat a new name
static void renameChat( WebControl *control, const char *id, const char *text, void *cargo )
{
   char           title[ TITLE_BYTES + 1 ];
   char           path[ PATH_BYTES ];
   Chat           read = { NULL, NULL, 0, 0 };
   struct stat    info;
   struct utimbuf times;
   xBool          known, done;

   UNUSED( control );
   UNUSED( cargo );
   if( !validId( id ) )
      return;

   cutText( title, sizeof( title ), text, strlen( text ) );
   pathOf( id, path );
   known = IIF( stat( path, &info ) == 0, T, F );
   done  = readChat( id, &read );
   if( done )
   {
      setTitle( &read, title, strlen( title ) );
      done = writeChat( id, &read );
   }

   chatClear( &read );
   if( done && known )
   {
      times.actime  = info.st_atime;
      times.modtime = info.st_mtime;
      utime( path, &times );
   }

   if( done && strcmp( id, current ) == 0 )
      setTitle( &chat, title, strlen( title ) );

   if( !done )
      showError( say( SAY_CHAT_RENAME ) );

   showList();
}

// Take the name of the user from the system
static void systemName( void )
{
#if defined( _WIN32 )
   wchar_t name[ USER_BYTES ];
   DWORD   length = GetEnvironmentVariableW( L"USERNAME", name, USER_BYTES );

   if( length == 0 || length >= USER_BYTES || WideCharToMultiByte( CP_UTF8, 0, name, -1, userName, USER_BYTES, NULL, NULL ) == 0 )
      *userName = 0;
#else
   const char *name = getenv( "USER" );

   if( name != NULL )
      cutText( userName, sizeof( userName ), name, strlen( name ) );
#endif
}

// Put in place where the level lies in its list of count numbers
static void findLevel( const int *levels, int count, int level, int *place )
{
   for( int i = 0; i < count; ++i )
      if( levels[ i ] == level )
         *place = i;
}

static void loadSettings( void )
{
   long  size;
   char *data = readFile( settingsFile, &size );

   systemName();
   if( data == NULL )
      return;

   for( char *line = strtok( data, "\r\n" ); line != NULL; line = strtok( NULL, "\r\n" ) )
   {
      if( strncmp( line, "theme ", 6 ) == 0 )
         theme = ( WebTheme )atoi( line + 6 );
      else if( strncmp( line, "language ", 9 ) == 0 )
      {
         for( int i = 0; i < LANGUAGES; ++i )
            if( strcmp( line + 9, languageCodes[ i ] ) == 0 )
               language = i;
      }
      else if( strncmp( line, "temperature ", 12 ) == 0 )
         findLevel( temperatures, LEVELS, atoi( line + 12 ), &temperature );
      else if( strncmp( line, "penalty ", 8 ) == 0 )
         findLevel( penalties, LEVELS, atoi( line + 8 ), &penalty );
      else if( strncmp( line, "length ", 7 ) == 0 )
         findLevel( lengths, LENGTHS, atoi( line + 7 ), &textLength );
      else if( strncmp( line, "continuity ", 11 ) == 0 )
         continuity = IIF( atoi( line + 11 ) == 1, T, F );
      else if( strncmp( line, "name ", 5 ) == 0 )
         cutText( userName, sizeof( userName ), line + 5, strlen( line + 5 ) );
   }

   if( theme != WEB_THEME_DARK && theme != WEB_THEME_SYSTEM )
      theme = WEB_THEME_LIGHT;

   free( data );
}

// Save the settings, return F when the file cannot be written
static xBool saveSettings( void )
{
   FILE *file;
   char *temporary;

   if( !changed )
      return T;

   file = bn_temp_open( settingsFile, &temporary );
   if( file == NULL )
      return F;

   fprintf( file, "theme %d\nlanguage %s\n", ( int )theme, languageCodes[ language ] );
   fprintf( file, "temperature %d\npenalty %d\n", temperatures[ temperature ], penalties[ penalty ] );
   fprintf( file, "length %d\ncontinuity %d\n", lengths[ textLength ], IIF( continuity, 1, 0 ) );
   fprintf( file, "name %s\n", userName );
   if( !bn_temp_close( file, settingsFile, temporary, ferror( file ) == 0 ) )
      return F;

   changed = F;

   return T;
}

static void themeChosen( WebControl *control, void *cargo )
{
   UNUSED( cargo );
   theme   = ( WebTheme )( WebControlGetNumber( control ) - 1 );
   changed = T;
   WebWindowSetTheme( window, theme );
}

static void showName( void )
{
   WebControlSetText( account, IIF( *userName != 0, userName, say( SAY_USER ) ) );
}

// Fill a list of the settings with its levels
static void showLevels( WebControl *combo, const int *levels, const char *zero )
{
   char        texts[ LEVELS ][ 32 ];
   const char *items[ LEVELS ];

   for( int i = 0; i < LEVELS; ++i )
   {
      snprintf( texts[ i ], sizeof( texts[ i ] ), "%d%s%d", levels[ i ] / 100, say( SAY_POINT ), levels[ i ] / 10 % 10 );
      items[ i ] = IIF( i == 0, zero, texts[ i ] );
   }

   WebControlSetItems( combo, items, LEVELS );
}

// Fill the list of the lengths
static void showLengths( void )
{
   static const Saying names[ LENGTHS ] = { SAY_SHORT, SAY_MEDIUM, SAY_LONG };
   char                texts[ LENGTHS ][ 64 ];
   const char         *items[ LENGTHS ];

   for( int i = 0; i < LENGTHS; ++i )
   {
      snprintf( texts[ i ], sizeof( texts[ i ] ), say( names[ i ] ), lengths[ i ] );
      items[ i ] = texts[ i ];
   }

   WebControlSetItems( lengthCombo, items, LENGTHS );
}

// Mark the style of the chosen levels, or none when no style has them
static void showStyle( void )
{
   int chosen = 0;

   for( int i = 0; i < STYLES; ++i )
      if( styles[ i ].temperature == temperatures[ temperature ] && styles[ i ].penalty == penalties[ penalty ] )
         chosen = i + 1;

   WebControlSetNumber( styleChoice, chosen );
}

// Show all texts of the window in the language of the user
static void showTexts( void )
{
   static const Saying library[ WEB_TEXTS ] = { SAY_SEND, SAY_STOP, SAY_MORE, SAY_RENAME, SAY_DELETE, SAY_SURE, SAY_CLOSE };
   const char         *sectionNames[ SECTIONS ] = { say( SAY_GENERAL ), say( SAY_WRITING ), say( SAY_PROFILE ), say( SAY_DATA ),
                                                    say( SAY_ABOUT ) };
   const char         *themes[] = { say( SAY_LIGHT ), say( SAY_DARK ), say( SAY_SYSTEM ) };
   const char         *styleNames[ STYLES ] = { say( SAY_PRECISE ), say( SAY_NORMAL ), say( SAY_FREE ) };
   char                title[ PATH_BYTES + 64 ];
   Text                text = { NULL, 0, 0 };

   for( int i = 0; i < WEB_TEXTS; ++i )
      WebWindowSetText( window, ( WebText )i, say( library[ i ] ) );

   if( *problem == 0 )
      snprintf( title, sizeof( title ), "Spatia - %s", modelName );
   else
      snprintf( title, sizeof( title ), "%s", say( SAY_NOT_READY ) );

   WebWindowSetTitle( window, title );
   WebControlSetText( newButton, say( SAY_NEW_CHAT ) );
   WebControlSetText( againButton, say( SAY_AGAIN ) );
   WebMenuSetText( account, 1, say( SAY_SETTINGS ) );
   WebMenuSetText( account, 2, say( SAY_ABOUT ) );
   WebMenuSetText( account, 4, say( SAY_QUIT ) );
   showName();

   WebControlSetText( settings, say( SAY_SETTINGS ) );
   WebListSet( sections, sectionIds, sectionNames, SECTIONS );
   WebControlSetText( themeChoice, say( SAY_THEME ) );
   WebControlSetItems( themeChoice, themes, 3 );
   WebControlSetText( languageCombo, say( SAY_LANGUAGE ) );
   WebControlSetText( styleChoice, say( SAY_STYLE ) );
   WebControlSetItems( styleChoice, styleNames, STYLES );
   WebControlSetText( lengthCombo, say( SAY_LENGTH ) );
   showLengths();
   WebControlSetText( temperatureCombo, say( SAY_TEMPERATURE ) );
   showLevels( temperatureCombo, temperatures, say( SAY_MOST_PROBABLE ) );
   WebControlSetText( penaltyCombo, say( SAY_PENALTY ) );
   showLevels( penaltyCombo, penalties, say( SAY_NO_PENALTY ) );
   WebControlSetText( continuityCheck, say( SAY_CONTINUITY ) );
   WebControlSetText( writingLabel, say( SAY_LEVELS ) );
   WebControlSetText( nameEdit, say( SAY_NAME ) );

   putText( &text, folder );
#if defined( _WIN32 )
   for( char *c = text.data; *c; ++c )
      if( *c == '/' )
         *c = '\\';
#endif
   snprintf( title, sizeof( title ), "%s\n%s", say( SAY_FOLDER ), text.data );
   WebControlSetText( dataLabel, title );

   text.length = 0;
   putText( &text, "Spatia " SPATIA_VERSION ", " );
   putText( &text, say( SAY_CODE ) );
   putText( &text, " " );
   putText( &text, bn_code() );
   putText( &text, ", " );
   putText( &text, say( SAY_BUILT ) );
   putText( &text, " " );
   putText( &text, bn_built() );
   putText( &text, "\n" );
   putText( &text, say( SAY_MODEL ) );
   putText( &text, " " );
   putText( &text, IIF( *problem == 0, modelName, say( SAY_NOT_LOADED ) ) );
   WebControlSetText( aboutLabel, text.data );
   free( text.data );

   showList();
}

static void languageChosen( WebControl *control, void *cargo )
{
   int chosen = WebControlGetNumber( control ) - 1;

   UNUSED( cargo );
   if( chosen < 0 || chosen >= LANGUAGES )
      return;

   language = chosen;
   changed  = T;
   showTexts();
}

// Change the temperature or the penalty, which of them is given in cargo
static void levelChosen( WebControl *control, void *cargo )
{
   int *place  = cargo;
   int  chosen = WebControlGetNumber( control ) - 1;

   if( chosen < 0 || chosen >= LEVELS )
      return;

   *place  = chosen;
   changed = T;
   showStyle();
}

// Set both levels of the chosen style
static void styleChosen( WebControl *control, void *cargo )
{
   int chosen = WebControlGetNumber( control ) - 1;

   UNUSED( cargo );
   if( chosen < 0 || chosen >= STYLES )
      return;

   findLevel( temperatures, LEVELS, styles[ chosen ].temperature, &temperature );
   findLevel( penalties, LEVELS, styles[ chosen ].penalty, &penalty );
   changed = T;
   WebControlSetNumber( temperatureCombo, temperature + 1 );
   WebControlSetNumber( penaltyCombo, penalty + 1 );
}

static void lengthChosen( WebControl *control, void *cargo )
{
   int chosen = WebControlGetNumber( control ) - 1;

   UNUSED( cargo );
   if( chosen < 0 || chosen >= LENGTHS )
      return;

   textLength = chosen;
   changed    = T;
}

static void continuityChosen( WebControl *control, void *cargo )
{
   UNUSED( cargo );
   continuity = WebControlGetChecked( control );
   changed    = T;
}

static void nameWritten( WebControl *control, void *cargo )
{
   const char *name = WebControlGetValue( control );

   UNUSED( cargo );
   cutText( userName, sizeof( userName ), name, strlen( name ) );
   changed = T;
   showName();
}

static void settingsClosed( WebControl *control, void *cargo )
{
   UNUSED( control );
   UNUSED( cargo );
   if( !saveSettings() )
      showError( say( SAY_SETTINGS_SAVE ) );
}

static void showSection( WebControl *control, void *cargo )
{
   const char *id = WebControlGetValue( control );

   UNUSED( cargo );
   for( int i = 0; i < SECTIONS; ++i )
      WebControlSetVisible( pages[ i ], IIF( strcmp( id, sectionIds[ i ] ) == 0, T, F ) );
}

// Open the settings on the section given in cargo
static void openSettings( WebControl *control, void *cargo )
{
   UNUSED( control );
   WebControlSetValue( sections, ( const char * )cargo );
   showSection( sections, NULL );
   WebControlSetVisible( settings, T );
}

static void quit( WebControl *control, void *cargo )
{
   UNUSED( cargo );
   WebWindowClose( WebControlGetWindow( control ) );
}

// Make the controls of the settings, without their texts
static void makeSettings( void )
{
   WebControl *row;

   settings = WebDialogNew( window, "" );
   WebControlSetSize( settings, 720, 650 );
   WebControlOnChange( settings, settingsClosed, NULL );
   row = WebRowNew( settings );
   WebControlSetGrow( row, T );
   sections = WebListNew( row );
   WebControlSetGrow( sections, F );
   WebControlSetSize( sections, 160, NIL );
   WebControlOnChange( sections, showSection, NULL );
   for( int i = 0; i < SECTIONS; ++i )
   {
      pages[ i ] = WebColumnNew( row );
      WebControlSetGrow( pages[ i ], T );
   }

   themeChoice = WebChoiceNew( pages[ 0 ], NULL, 0, "", ( int )theme + 1 );
   WebControlOnChange( themeChoice, themeChosen, NULL );
   languageCombo = WebComboNew( pages[ 0 ], languageNames, LANGUAGES, "", language + 1 );
   WebControlOnChange( languageCombo, languageChosen, NULL );
   styleChoice = WebChoiceNew( pages[ 1 ], NULL, 0, "", 0 );
   WebControlOnChange( styleChoice, styleChosen, NULL );
   showStyle();
   lengthCombo = WebComboNew( pages[ 1 ], NULL, 0, "", textLength + 1 );
   WebControlOnChange( lengthCombo, lengthChosen, NULL );
   temperatureCombo = WebComboNew( pages[ 1 ], NULL, 0, "", temperature + 1 );
   WebControlOnChange( temperatureCombo, levelChosen, &temperature );
   penaltyCombo = WebComboNew( pages[ 1 ], NULL, 0, "", penalty + 1 );
   WebControlOnChange( penaltyCombo, levelChosen, &penalty );
   continuityCheck = WebCheckNew( pages[ 1 ], "", continuity );
   WebControlOnChange( continuityCheck, continuityChosen, NULL );
   writingLabel = WebLabelNew( pages[ 1 ], "" );
   nameEdit     = WebEditNew( pages[ 2 ], userName, "" );
   WebControlOnChange( nameEdit, nameWritten, NULL );
   dataLabel  = WebLabelNew( pages[ 3 ], "" );
   aboutLabel = WebLabelNew( pages[ 4 ], "" );
}

static void makeWindow( void )
{
   WebControl *split = WebSplitNew( window, 260 );
   WebControl *side  = WebSplitPart( split, 1 );
   WebControl *part  = WebSplitPart( split, 2 );

   newButton = WebButtonNew( side, "" );
   WebControlOnClick( newButton, newChat, NULL );
   list = WebListNew( side );
   WebControlOnChange( list, openChat, NULL );
   WebListOnRename( list, renameChat, NULL );
   WebListOnDelete( list, deleteChat, NULL );

   account = WebAccountNew( side, "" );
   WebMenuAdd( account, "", "Ctrl+,", openSettings, "general" );
   WebMenuAdd( account, "", NULL, openSettings, "about" );
   WebMenuAddSeparator( account );
   WebMenuAdd( account, "", "Ctrl+Q", quit, NULL );

   chatView = WebChatNew( part, "" );
   WebControlOnEnter( chatView, asked, NULL );
   WebControlOnClick( chatView, stop, NULL );

   againButton = WebButtonNew( part, "" );
   WebControlOnClick( againButton, writeAgain, NULL );
   showAgain();
}

// Find the folder above the folder of the program
static void topFolder( const char *self )
{
   char *slash = NULL;

   snprintf( top, sizeof( top ), "%s", self );
   for( char *c = top; *c; ++c )
      if( *c == '/' || *c == '\\' )
         slash = c;

   if( slash == NULL || slash == top || slash[ -1 ] == ':' || strcmp( slash + 1, "." ) == 0 || strcmp( slash + 1, ".." ) == 0 )
      snprintf( top, sizeof( top ), "%s%c..", self, SLASH );
   else
      *slash = 0;
}

// Find the folder of the program
static void ownFolder( const char *argv0, char *self, size_t size )
{
   char *slash = NULL;

#if defined( _WIN32 )
   DWORD length = GetModuleFileNameA( NULL, self, ( DWORD )size );

   if( length == 0 || length >= size )
      snprintf( self, size, "%s", argv0 );
#else
   snprintf( self, size, "%s", argv0 );
#endif

   for( char *c = self; *c; ++c )
      if( *c == '/' || *c == '\\' )
         slash = c;
   if( slash != NULL )
      *slash = 0;
   else
      snprintf( self, size, "." );
}

int main( int argc, char **argv )
{
   char self[ PATH_BYTES ];
   char model[ 2 * PATH_BYTES ];

   makeFolder();
   loadSettings();

   bn_rng_seed( &style.rng, ( uint64_t )time( NULL ) );

   window = WebWindowNew( "Spatia", 1000, 700 );
   if( window == NULL )
   {
      printf( "WebView2 is missing\n" );
      return 1;
   }

   ownFolder( argv[ 0 ], self, sizeof( self ) );
   topFolder( self );
   if( argc > 3 )
      snprintf( problem, sizeof( problem ), "%s", say( SAY_RUN ) );
   else if( argc > 1 )
      load( argv[ 1 ], IIF( argc == 3, argv[ 2 ], NULL ) );
   else if( newestModel( model, sizeof( model ) ) )
      load( model, NULL );
   else
   {
      snprintf( model, sizeof( model ), "%s%cmodels", top, SLASH );
      snprintf( problem, sizeof( problem ), say( SAY_NO_MODEL ), model );
   }

   WebWindowSetTheme( window, theme );
   makeWindow();
   makeSettings();
   showTexts();
   if( *problem != 0 )
      showError( problem );

   WebControlFocus( chatView );
   WebWindowRun( window );

   endAnswer( F );

   saveSettings();
   chatClear( &chat );
   unload();

   return 0;
}
