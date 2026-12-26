/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: spatia.c
 *
 */

/* The program uses the library Spatia-desktop, which has to be built first.
 * The Makefile looks for it in the folder next to Spatia, and another place can
 * be given with make DESKTOP=path.
 *
 *    https://github.com/Spatia-AI/Spatia-desktop
 */

/* The chats are kept in the folder .spatia/chats in the home folder of the user,
 * and the settings are kept next to it in .spatia/settings.txt.
 *
 * The model, the dictionary and up to sixteen texts can be given on the command
 * line in this order. When nothing is given, the model r1-512-s1, its
 * dictionary and both parts of Lalka are taken from the folders next to the
 * program. A minus in place of the dictionary means a model that works on
 * single bytes.
 *
 * A question is answered with a quote from the texts and the place where it
 * stands. When nothing fitting is found, the answer is refused. Under the quote
 * some text is added by the model, but the answer itself is never changed by
 * it. This text is written in a separate thread, so the window keeps working
 * and the writing can be stopped at any time. Every question is treated on its
 * own and the earlier chat is not read.
 */

#include "spatia.h"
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
#else
   #define MAKE_FOLDER( path ) mkdir( path, 0755 )
#endif

/* At most this many tokens are written by the model under a quote. */
#define MORE         60
#define MAX_TEXTS    16
#define NAME_BYTES   64
#define TITLE_BYTES  100
#define ID_BYTES     32
#define USER_BYTES   64
#define PATH_BYTES   1100
#define HEADER       "SPATIA-CHAT 1\n"

typedef struct
{
   xBool user;
   char *text;
} Message;

/* A chat is a row of questions and answers in turn. The title is set only when
 * the chat was renamed, otherwise it is NULL and the first question is shown in
 * its place.
 */
typedef struct
{
   char    *title;
   Message *items;
   int      count;
   int      room;
} Chat;

/* A text that is built piece by piece. */
typedef struct
{
   char  *data;
   size_t length;
   size_t room;
} Text;

/* One chat as it is shown in the list. */
typedef struct
{
   char   id[ ID_BYTES ];
   char   title[ TITLE_BYTES + 1 ];
   time_t time;
} Entry;

static WebWindow *window = NULL;
static char       folder[ 1024 ];
static char       settingsFile[ 1024 ];

/* The list of chats and the account are placed in the side bar. The settings
 * are shown in a dialog with one page for every section.
 */
#define SECTIONS 4

static WebControl *list;
static WebControl *chatView;
static WebControl *account;
static WebControl *settings;
static WebControl *sections;
static WebControl *pages[ SECTIONS ];

static const char *sectionIds[ SECTIONS ] = { "general", "profile", "data", "about" };

/* The text of these controls is changed together with the language. */
static WebControl *newButton;
static WebControl *themeChoice;
static WebControl *languageCombo;
static WebControl *nameEdit;
static WebControl *dataLabel;
static WebControl *aboutLabel;

/* The settings of the user. It is noted in changed that something has not been
 * saved yet.
 */
static char     userName[ USER_BYTES ] = "";
static WebTheme theme                  = WEB_THEME_LIGHT;
static int      language               = 0;
static xBool    changed                = F;

/* The codes of the languages are written to the settings file and the names are
 * shown to the user.
 */
#define LANGUAGES 2

static const char *languageCodes[ LANGUAGES ] = { "en", "pl" };
static const char *languageNames[ LANGUAGES ] = { "English", "Polski" };

/* Everything shown by the program is collected here. To add a language, one
 * more column is added.
 */
typedef enum
{
   SAY_NEW_CHAT,
   SAY_CHAT,
   SAY_ASK,
   SAY_SETTINGS,
   SAY_ABOUT,
   SAY_QUIT,
   SAY_GENERAL,
   SAY_PROFILE,
   SAY_DATA,
   SAY_THEME,
   SAY_LIGHT,
   SAY_DARK,
   SAY_SYSTEM,
   SAY_LANGUAGE,
   SAY_NAME,
   SAY_USER,
   SAY_FOLDER,
   SAY_CODE,
   SAY_BUILT,
   SAY_MODEL,
   SAY_NOT_LOADED,
   SAY_TEXTS,
   SAY_TITLE,
   SAY_NOT_READY,
   SAY_QUOTE,
   SAY_PLACE,
   SAY_WRITTEN,
   SAY_REFUSAL,
   SAY_CHAT_SAVE,
   SAY_CHAT_LOAD,
   SAY_CHAT_DELETE,
   SAY_CHAT_RENAME,
   SAY_SETTINGS_SAVE,
   SAY_MODEL_LOAD,
   SAY_DICTIONARY_LOAD,
   SAY_TOKENS,
   SAY_TEXT_LOAD,
   SAY_RUN,
   SAY_SEND,
   SAY_STOP,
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
   [SAY_ASK]             = { "Ask Spatia", "Zapytaj Spatię" },
   [SAY_SETTINGS]        = { "Settings", "Ustawienia" },
   [SAY_ABOUT]           = { "About", "Informacje" },
   [SAY_QUIT]            = { "Quit", "Zakończ" },
   [SAY_GENERAL]         = { "General", "Ogólne" },
   [SAY_PROFILE]         = { "Profile", "Profil" },
   [SAY_DATA]            = { "Data", "Dane" },
   [SAY_THEME]           = { "Theme", "Motyw" },
   [SAY_LIGHT]           = { "☼\nLight", "☼\nJasny" },
   [SAY_DARK]            = { "☾\nDark", "☾\nCiemny" },
   [SAY_SYSTEM]          = { "◐\nSystem", "◐\nSystem" },
   [SAY_LANGUAGE]        = { "Language", "Język" },
   [SAY_NAME]            = { "Name", "Nazwa" },
   [SAY_USER]            = { "User", "Użytkownik" },
   [SAY_FOLDER]          = { "The chats are text files on this computer, in the folder:", "Rozmowy to pliki tekstowe na tym komputerze, w folderze:" },
   [SAY_CODE]            = { "code", "kod" },
   [SAY_BUILT]           = { "built", "zbudowana" },
   [SAY_MODEL]           = { "Model:", "Model:" },
   [SAY_NOT_LOADED]      = { "not loaded", "nie wczytany" },
   [SAY_TEXTS]           = { "Texts it quotes:", "Teksty, z których cytuje:" },
   [SAY_TITLE]           = { "Spatia - %s (code %s)", "Spatia - %s (kod %s)" },
   [SAY_NOT_READY]       = { "Spatia - not ready", "Spatia - nie gotowa" },
   [SAY_QUOTE]           = { "“", "„" },
   [SAY_PLACE]           = { "”\n(%s, line %ld)", "”\n(%s, wiersz %ld)" },
   [SAY_WRITTEN]         = { "Text by Spatia (the model; it does not affect the answer): ", "Tekst Spatii (model; na odpowiedź nie ma wpływu): " },
   [SAY_REFUSAL]         = { "I cannot find this in the texts.", BN_REFUSAL },
   [SAY_CHAT_SAVE]       = { "The chat was not saved", "Nie zapisano rozmowy" },
   [SAY_CHAT_LOAD]       = { "The chat was not loaded", "Nie wczytano rozmowy" },
   [SAY_CHAT_DELETE]     = { "The chat was not deleted", "Nie usunięto rozmowy" },
   [SAY_CHAT_RENAME]     = { "The chat was not renamed", "Nie zmieniono nazwy rozmowy" },
   [SAY_SETTINGS_SAVE]   = { "The settings were not saved", "Nie zapisano ustawień" },
   [SAY_MODEL_LOAD]      = { "The model was not loaded: %s", "Nie wczytano modelu: %s" },
   [SAY_DICTIONARY_LOAD] = { "The dictionary was not loaded: %s", "Nie wczytano słownika: %s" },
   [SAY_TOKENS]          = { "The model has %d tokens, the dictionary %d", "Model ma %d tokenów, a słownik %d" },
   [SAY_TEXT_LOAD]       = { "The text was not loaded: %s", "Nie wczytano tekstu: %s" },
   [SAY_RUN]             = { "Run: spatia [model dictionary text [text ...]], at most %d texts",
                             "Uruchom: spatia [model słownik tekst [tekst ...]], najwyżej %d tekstów" },
   [SAY_SEND]            = { "Send", "Wyślij" },
   [SAY_STOP]            = { "Stop", "Zatrzymaj" },
   [SAY_MORE]            = { "More", "Więcej" },
   [SAY_RENAME]          = { "Rename", "Zmień nazwę" },
   [SAY_DELETE]          = { "Delete", "Usuń" },
   [SAY_SURE]            = { "Delete?", "Usunąć?" },
   [SAY_CLOSE]           = { "Close", "Zamknij" },
};

/* Gives a text in the language chosen by the user. */
static const char *say( Saying saying )
{
   return sayings[ saying ][ language ];
}

/* The chat that is open now. Its file name without the extension is kept in
 * current, which stays empty until the first save.
 */
static Chat chat = { NULL, NULL, 0, 0 };
static char current[ ID_BYTES ] = "";

static bn_lm       lm;
static bn_lm_run  *run  = NULL;
static real       *p    = NULL;
static real       *prob = NULL;

/* The texts used for quotes and the dictionary of the model. There is no
 * dictionary when the model works on single bytes.
 */
static bn_tok        *tok    = NULL;
static bn_search     *search = NULL;
static unsigned char *bodies[ MAX_TEXTS ];
static char           names[ MAX_TEXTS ][ NAME_BYTES ];   /* file names without folder and extension */
static int            texts  = 0;

/* The answer that is being written. The writer is the thread of the model. As
 * long as it works, lm, run, p, prob, tok and prompt are used only by it and
 * number is not changed by anyone. Everything else belongs to the thread of the
 * window.
 */
static Text        answer     = { NULL, 0, 0 };
static pthread_t   writer;
static xBool       writing    = F;
static atomic_bool stopped;
static int         number     = 0;
static int         message    = 0;   /* the place of the answer in the chat */
static char       *prompt     = NULL;
static long        promptSize = 0;
static xBool       titled     = F;   /* set when the line above the text of the model has been added */

/* When something could not be loaded, the reason is kept here and shown instead
 * of an answer. It is empty when everything works.
 */
static char problem[ PATH_BYTES + 96 ] = "";

/* The file name of the model without its folder. */
static char modelName[ PATH_BYTES + 40 ] = "";

/* ---------------------------------------------------------------------------------------------
   Memory
   --------------------------------------------------------------------------------------------- */

static void *grow( void *data, size_t size )
{
   data = realloc( data, size );
   if( data == NULL )
      exit( 1 );

   return data;
}

static void chatAdd( Chat *to, xBool user, const char *bytes, size_t length )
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
   to->items[ to->count++ ].text = text;
}

/* When an empty title is given, the chat is named after its first question
 * again.
 */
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

/* ---------------------------------------------------------------------------------------------
   Text
   --------------------------------------------------------------------------------------------- */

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

/* Copies as much text as fits into the buffer. A UTF-8 character is never cut
 * in half at the end.
 */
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

static void showChat( void )
{
   WebChatClear( chatView );
   for( int i = 0; i < chat.count; ++i )
      WebChatAdd( chatView, IIF( chat.items[ i ].user, WEB_ROLE_USER, WEB_ROLE_ASSISTANT ), chat.items[ i ].text );
}

/* ---------------------------------------------------------------------------------------------
   The files of the chats
   --------------------------------------------------------------------------------------------- */

/* The folder .spatia is made in the home folder of the user. On Windows it is
 * found through USERPROFILE, because HOME set by MSYS2 can be a path that is
 * not understood by Windows programs.
 */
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

/* Reads the whole file and adds a zero at the end. The memory has to be
 * released with free. NULL is returned when the file cannot be read.
 */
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

/* Only digits and minuses are allowed in the file name of a chat, so nothing
 * outside the folder can be reached.
 */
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

/* The file begins with the header. Then come the title of a renamed chat and all
 * the messages. Each of them starts with a letter and the number of bytes, and
 * the text follows in the next line. T stands for the title, U for the user and
 * A for the answer.
 */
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

      if( ( kind != 'U' && kind != 'A' && kind != 'T' ) || data[ at + 1 ] != ' ' )
         break;

      length = strtoul( data + at + 2, &end, 10 );
      if( *end != '\n' )
         break;

      /* The text and the line end after it have to fit in the rest of the
       * file. Nothing is added to length, which can be the largest number.
       */
      start = ( long )( end + 1 - data );
      if( length >= ( unsigned long )( size - start ) || data[ start + ( long )length ] != '\n' )
         break;

      if( kind == 'T' )
         setTitle( to, data + start, length );
      else
         chatAdd( to, kind == 'U', data + start, length );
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

/* A new chat is named after the time of its first save, for example
 * 20261222-131500. A number is added when the name is already taken.
 */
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

/* The chat is first written to a temporary file, so the previous version is not
 * destroyed when the writing fails.
 */
static xBool writeChat( const char *id, const Chat *from )
{
   char  path[ PATH_BYTES ];
   char  temporary[ PATH_BYTES + 4 ];
   FILE *file;
   xBool done;

   pathOf( id, path );
   snprintf( temporary, sizeof( temporary ), "%s.tmp", path );
   file = fopen( temporary, "wb" );
   if( file == NULL )
      return F;

   fputs( HEADER, file );
   if( from->title != NULL )
      fprintf( file, "T %lu\n%s\n", ( unsigned long )strlen( from->title ), from->title );

   for( int i = 0; i < from->count; ++i )
   {
      fprintf( file, "%c %lu\n", IIF( from->items[ i ].user, 'U', 'A' ), ( unsigned long )strlen( from->items[ i ].text ) );
      fputs( from->items[ i ].text, file );
      fputc( '\n', file );
   }

   done = IIF( ferror( file ) == 0, T, F );
   if( fclose( file ) != 0 )
      done = F;
   if( done )
   {
      remove( path );
      done = IIF( rename( temporary, path ) == 0, T, F );
   }
   if( !done )
      remove( temporary );

   return done;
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

/* Shows the list of chats with the newest at the top. The title given by the
 * user is shown, or the beginning of the first question when there is none.
 */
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

/* ---------------------------------------------------------------------------------------------
   The answer is put together
   --------------------------------------------------------------------------------------------- */

/* A piece of work passed from the writer to the thread of the window. It
 * carries the next bytes of the text or the news that the text has ended.
 */
typedef struct
{
   int   number;
   xBool last;
   long  size;
   char  text[];
} Piece;

/* Called when the answer is ready or was stopped. The answer is added to the
 * chat and saved. Nothing is shown when the window is already closed.
 */
static void completeAnswer( xBool show )
{
   xBool saved;

   chatAdd( &chat, F, answer.data, answer.length );
   free( answer.data );
   answer = ( Text ){ NULL, 0, 0 };
   saved  = save();
   if( !show )
      return;

   WebChatSetBusy( chatView, F );
   if( !saved )
      showError( say( SAY_CHAT_SAVE ) );
   showList();
}

/* Adds text to the answer and shows it on the screen at once. */
static void addAnswer( const char *text )
{
   putText( &answer, text );
   WebChatAppend( chatView, message, text );
}

/* Ends the answer that is being written. The writer is stopped after its
 * current token and everything written so far is kept. Pieces that are still on
 * their way carry an old number, so they are ignored.
 */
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
   completeAnswer( show );
}

/* Called in the thread of the window with the next piece of the text written by
 * the model.
 */
static void written( WebWindow *open, void *cargo )
{
   Piece *piece = cargo;

   if( open != NULL && writing && piece->number == number )
   {
      if( piece->size > 0 )
      {
         if( !titled )
         {
            addAnswer( "\n\n" );
            addAnswer( say( SAY_WRITTEN ) );
         }
         titled = T;
         addAnswer( piece->text );
      }
      if( piece->last )
         endAnswer( T );
   }

   free( piece );
}

/* Called in the thread of the writer to pass a piece to the window. F is
 * returned when the window is closed.
 */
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

/* Called in the thread of the writer after every token. The model is stopped
 * when 0 is returned.
 */
static int wrote( void *cargo, const char *text, long size )
{
   UNUSED( cargo );
   if( atomic_load( &stopped ) )
      return 0;

   return IIF( size == 0 || handOver( text, size, F ), 1, 0 );
}

/* This is the thread of the writer, where the text under a quote is written by
 * the model.
 */
static void *writeText( void *cargo )
{
   long size;

   UNUSED( cargo );
   free( bn_lm_reply_pieces( &lm, p, run, prob, tok, prompt, promptSize, MORE, wrote, NULL, &size ) );
   handOver( "", 0, T );

   return NULL;
}

/* Called when a question is asked. The quote and its place are shown at once,
 * and the text of the model is added under them later from its own thread. When
 * no quote is found, a refusal is shown.
 */
static void asked( WebControl *control, void *cargo )
{
   const char     *question = WebControlGetValue( control );
   bn_answer       found;
   const bn_quote *quote;
   char            place[ NAME_BYTES + 48 ];

   UNUSED( cargo );
   endAnswer( T );
   WebChatAdd( chatView, WEB_ROLE_USER, question );
   if( *problem != 0 )
   {
      showError( problem );
      return;
   }

   chatAdd( &chat, T, question, strlen( question ) );
   message = WebChatAdd( chatView, WEB_ROLE_ASSISTANT, "" );
   bn_assist( search, question, &found );
   if( found.kind != BN_ANSWER_QUOTE )
   {
      addAnswer( say( SAY_REFUSAL ) );
      completeAnswer( T );
      return;
   }

   quote = &found.quotes[ found.pick ];
   snprintf( place, sizeof( place ), say( SAY_PLACE ), names[ quote->text ], found.line );
   putText( &answer, say( SAY_QUOTE ) );
   put( &answer, ( const char * )bodies[ quote->text ] + found.start, ( size_t )found.length );
   putText( &answer, place );
   WebChatAppend( chatView, message, answer.data );

   prompt = bn_assist_prompt( search, &found, question, &promptSize );
   titled = F;
   atomic_store( &stopped, F );
   if( pthread_create( &writer, NULL, writeText, NULL ) == 0 )
   {
      writing = T;
      WebChatSetBusy( chatView, T );
      return;
   }

   free( prompt );
   prompt = NULL;
   completeAnswer( T );
}

/* ---------------------------------------------------------------------------------------------
   The model, the dictionary and the texts are loaded from files
   --------------------------------------------------------------------------------------------- */

static void unload( void )
{
   bn_lm_run_free( run );
   free( prob );
   free( p );
   bn_search_free( search );
   bn_tok_free( tok );
   for( int i = 0; i < texts; ++i )
      free( bodies[ i ] );

   run    = NULL;
   prob   = NULL;
   p      = NULL;
   search = NULL;
   tok    = NULL;
   texts  = 0;
}

/* In an answer a text is called by its file name without folder and extension,
 * for example lalka-1.
 */
static void nameOf( const char *file, char *name )
{
   const char *base = file;
   const char *dot;
   size_t      length;

   for( const char *c = file; *c; ++c )
      if( *c == '/' || *c == '\\' )
         base = c + 1;

   dot    = strrchr( base, '.' );
   length = IIF( dot != NULL, ( size_t )( dot - base ), strlen( base ) );
   if( length >= NAME_BYTES )
      length = NAME_BYTES - 1;

   memcpy( name, base, length );
   name[ length ] = 0;
}

/* Loads the model, the dictionary and the texts. A minus in place of the
 * dictionary means a model that works on single bytes. When F is returned, the
 * reason can be found in problem.
 */
static xBool load( const char *model, const char *dictionary, char **files, int count )
{
   int vocab = BN_TOKENS;

   p = bn_lm_load( &lm, model );
   if( p == NULL )
   {
      snprintf( problem, sizeof( problem ), say( SAY_MODEL_LOAD ), model );
      return F;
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

   search = bn_search_new();
   for( int i = 0; i < count; ++i )
   {
      long size;

      bodies[ texts ] = bn_text_load( files[ i ], &size );
      if( bodies[ texts ] == NULL )
      {
         snprintf( problem, sizeof( problem ), say( SAY_TEXT_LOAD ), files[ i ] );
         return F;
      }
      bn_search_add( search, bodies[ texts ], size );
      nameOf( files[ i ], names[ texts ] );
      ++texts;
   }

   run = bn_lm_run_new( &lm, 1 );
   if( run == NULL )
   {
      snprintf( problem, sizeof( problem ), say( SAY_MODEL_LOAD ), model );
      return F;
   }
   prob = bn_alloc( ( size_t )lm.V, sizeof( real ) );

   return T;
}

/* ---------------------------------------------------------------------------------------------
   The chats are managed from the side bar. Before the open chat is changed, the answer being written is ended
   --------------------------------------------------------------------------------------------- */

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
   showChat();
   WebControlSetValue( list, current );
   WebControlFocus( chatView );
}

static void openChat( WebControl *control, void *cargo )
{
   char id[ ID_BYTES ];
   Chat read = { NULL, NULL, 0, 0 };

   UNUSED( cargo );
   /* The name is copied first, because the list is shown again when an answer
    * ends and the chat that was open is then marked in it.
    */
   snprintf( id, sizeof( id ), "%s", WebControlGetValue( control ) );
   endAnswer( T );
   if( readChat( id, &read ) )
   {
      chatClear( &chat );
      chat = read;
      snprintf( current, sizeof( current ), "%s", id );
      showChat();
   }
   else
      showError( say( SAY_CHAT_LOAD ) );

   WebControlSetValue( list, current );
}

static void deleteChat( WebControl *control, const char *id, void *cargo )
{
   char path[ PATH_BYTES ];

   if( !validId( id ) )
      return;

   if( strcmp( id, current ) == 0 )
      endAnswer( T );

   pathOf( id, path );
   if( remove( path ) != 0 )
      showError( say( SAY_CHAT_DELETE ) );
   else if( strcmp( id, current ) == 0 )
      newChat( control, cargo );

   showList();
}

/* Gives a chat a new name. The time of the file is kept, so the chat stays in
 * its place in the list.
 */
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

   /* The open chat will be saved again with its next answer, so the new name is
    * needed here too.
    */
   if( done && strcmp( id, current ) == 0 )
      setTitle( &chat, title, strlen( title ) );

   if( !done )
      showError( say( SAY_CHAT_RENAME ) );

   showList();
}

/* ---------------------------------------------------------------------------------------------
   The settings are kept in a file with the theme, the language and the name, each in its own line
   --------------------------------------------------------------------------------------------- */

/* The name known to the system is used until another one is given by the user.
 */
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
      else if( strncmp( line, "name ", 5 ) == 0 )
         cutText( userName, sizeof( userName ), line + 5, strlen( line + 5 ) );
   }

   if( theme != WEB_THEME_DARK && theme != WEB_THEME_SYSTEM )
      theme = WEB_THEME_LIGHT;

   free( data );
}

/* F is returned when the file cannot be written. */
static xBool saveSettings( void )
{
   FILE *file;

   if( !changed )
      return T;

   file = fopen( settingsFile, "wb" );
   if( file == NULL )
      return F;

   fprintf( file, "theme %d\nlanguage %s\nname %s\n", ( int )theme, languageCodes[ language ], userName );
   changed = F;

   return IIF( fclose( file ) == 0, T, F );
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

/* Shows all texts of the window in the language of the user. The chats are left
 * as they were written.
 */
static void showTexts( void )
{
   static const Saying library[ WEB_TEXTS ] = { SAY_SEND, SAY_STOP, SAY_MORE, SAY_RENAME, SAY_DELETE, SAY_SURE, SAY_CLOSE };
   const char         *sectionNames[ SECTIONS ] = { say( SAY_GENERAL ), say( SAY_PROFILE ), say( SAY_DATA ), say( SAY_ABOUT ) };
   const char         *themes[] = { say( SAY_LIGHT ), say( SAY_DARK ), say( SAY_SYSTEM ) };
   char                title[ PATH_BYTES + 64 ];
   Text                text = { NULL, 0, 0 };

   for( int i = 0; i < WEB_TEXTS; ++i )
      WebWindowSetText( window, ( WebText )i, say( library[ i ] ) );

   if( *problem == 0 )
      snprintf( title, sizeof( title ), say( SAY_TITLE ), modelName, bn_code() );
   else
      snprintf( title, sizeof( title ), "%s", say( SAY_NOT_READY ) );

   WebWindowSetTitle( window, title );
   WebControlSetText( newButton, say( SAY_NEW_CHAT ) );
   WebControlSetText( chatView, say( SAY_ASK ) );
   WebMenuSetText( account, 1, say( SAY_SETTINGS ) );
   WebMenuSetText( account, 2, say( SAY_ABOUT ) );
   WebMenuSetText( account, 4, say( SAY_QUIT ) );
   showName();

   WebControlSetText( settings, say( SAY_SETTINGS ) );
   WebListSet( sections, sectionIds, sectionNames, SECTIONS );
   WebControlSetText( themeChoice, say( SAY_THEME ) );
   WebControlSetItems( themeChoice, themes, 3 );
   WebControlSetText( languageCombo, say( SAY_LANGUAGE ) );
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
   putText( &text, "\n" );
   putText( &text, say( SAY_TEXTS ) );
   for( int i = 0; i < texts; ++i )
   {
      putText( &text, IIF( i > 0, ", ", " " ) );
      putText( &text, names[ i ] );
   }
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

/* The section to show is given in cargo. */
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

/* The controls are made without texts, which are filled in later by showTexts.
 */
static void makeSettings( void )
{
   WebControl *row;

   settings = WebDialogNew( window, "" );
   WebControlSetSize( settings, 720, 420 );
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
   nameEdit = WebEditNew( pages[ 1 ], userName, "" );
   WebControlOnChange( nameEdit, nameWritten, NULL );
   dataLabel  = WebLabelNew( pages[ 2 ], "" );
   aboutLabel = WebLabelNew( pages[ 3 ], "" );
}

static void makeWindow( void )
{
   WebControl *split = WebSplitNew( window, 260 );
   WebControl *side  = WebSplitPart( split, 1 );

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

   chatView = WebChatNew( WebSplitPart( split, 2 ), "" );
   WebControlOnEnter( chatView, asked, NULL );
   WebControlOnClick( chatView, stop, NULL );
}

/* Finds the folder of the program, no matter where the program was started
 * from.
 */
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
   char        self[ PATH_BYTES ];
   char        model[ PATH_BYTES + 40 ];
   char        dictionary[ PATH_BYTES + 40 ];
   char        first[ PATH_BYTES + 40 ];
   char        second[ PATH_BYTES + 40 ];
   char       *ours[ 2 ] = { first, second };
   const char *name = model;

   makeFolder();
   loadSettings();

   window = WebWindowNew( "Spatia", 1000, 700 );
   if( window == NULL )
   {
      printf( "WebView2 is missing\n" );
      return 1;
   }

   /* The files given on the command line are used. When there are none, the
    * model r1-512-s1 and both parts of Lalka are taken from the folders next
    * to the program.
    */
   *model = 0;
   if( argc == 1 )
   {
      ownFolder( argv[ 0 ], self, sizeof( self ) );
      snprintf( model, sizeof( model ), "%s/../models/r1-512-s1.model", self );
      snprintf( dictionary, sizeof( dictionary ), "%s/../data/lalka-512.bpe", self );
      snprintf( first, sizeof( first ), "%s/../data/lalka-1.txt", self );
      snprintf( second, sizeof( second ), "%s/../data/lalka-2.txt", self );
      load( model, dictionary, ours, 2 );
   }
   else if( argc >= 4 && argc <= 3 + MAX_TEXTS )
   {
      snprintf( model, sizeof( model ), "%s", argv[ 1 ] );
      load( argv[ 1 ], argv[ 2 ], argv + 3, argc - 3 );
   }
   else
      snprintf( problem, sizeof( problem ), say( SAY_RUN ),
                MAX_TEXTS );

   for( const char *c = model; *c; ++c )
      if( *c == '/' || *c == '\\' )
         name = c + 1;
   snprintf( modelName, sizeof( modelName ), "%s", name );

   WebWindowSetTheme( window, theme );
   makeWindow();
   makeSettings();
   showTexts();
   /* There is no console in a program with a window, so a problem is shown in
    * the chat at once.
    */
   if( *problem != 0 )
      showError( problem );

   WebControlFocus( chatView );
   WebWindowRun( window );

   /* If the window was closed during an answer, the part written so far is
    * saved.
    */
   endAnswer( F );

   saveSettings();
   chatClear( &chat );
   unload();

   return 0;
}
