/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-train.c
 *
 */

#include "spatia.h"
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined( _WIN32 )
   #define WIN32_LEAN_AND_MEAN
   #define NOMINMAX
   #include <windows.h>
#else
   #include <unistd.h>
#endif

#ifdef BN_CUDA
void  *bn_cuda_new( const bn_lm *lm, int L, int batch, double drop, int warm );
double bn_cuda_batch( void *cargo, const real *p, const bn_token *ids, const long *at, int batch, int L,
                      real *grad );
int    bn_cuda_check( void *cargo, const bn_lm *lm, const bn_lm_setup *setup, const real *p, const bn_token *ids,
                      long count );
void   bn_cuda_steps( void *cargo, long done );
void   bn_cuda_own( void *cargo, const bn_lm_setup *setup );
void   bn_cuda_update( void *cargo, real *p, bn_adam *adam, double rate, int last );
void   bn_cuda_fetch( void *cargo, real *p );
void   bn_cuda_free( void *cargo );
#endif

#define LENGTH       64
#define BATCH        16
#define RATE         0.002
#define CLIP         1.0
#define LIMIT        0.9
#define MEMORY       8
#define GROUP_H      8
#define REPORT       100
#define SAVE         1000
#define SAVE_SECONDS 60
#define STATE_END    ".state"
#define MOST_SIDE    1048576
#define MOST_GROUPS  ( MOST_SIDE / GROUP_H )
#define MOST_LAYERS  64
#define MOST_NUMBER  2.0e9
#define RISE         100

static volatile sig_atomic_t stop = 0;

static void stopped( int number )
{
   ( void ) number;
   stop = 1;
}

// Return the argument with the number index, or NULL when it means the default
static const char *given( int argc, char **argv, int index )
{
   if( index >= argc || strcmp( argv[ index ], "-" ) == 0 )
      return NULL;

   return argv[ index ];
}

// Return the time of the clock in seconds
static double seconds( void )
{
   struct timespec now;

   timespec_get( &now, TIME_UTC );

   return ( double ) now.tv_sec + now.tv_nsec / 1e9;
}

// Return the FNV-1a checksum of count parameters, as in bn_tok_checksum
static uint64_t checksum( const real *p, size_t count )
{
   const unsigned char *bytes = ( const unsigned char * ) p;
   uint64_t             sum = 0xcbf29ce484222325ULL;

   for( size_t i = 0; i < count * sizeof( real ); ++i )
   {
      sum ^= bytes[ i ];
      sum *= 0x100000001b3ULL;
   }

   return sum;
}

// Return the memory of the computer in bytes
static double computerMemory( void )
{
#if defined( _WIN32 )
   MEMORYSTATUSEX status;

   status.dwLength = sizeof( status );

   return IIF( GlobalMemoryStatusEx( &status ), ( double ) status.ullTotalPhys, 0 );
#elif defined( _SC_PHYS_PAGES ) && defined( _SC_PAGESIZE )
   long pages = sysconf( _SC_PHYS_PAGES );
   long size = sysconf( _SC_PAGESIZE );

   return IIF( pages > 0 && size > 0, ( double ) pages * ( double ) size, 0 );
#else
   return 0;
#endif
}

int main( int argc, char **argv )
{
   bn_lm          lm;
   bn_lm_setup    setup = { LENGTH, BATCH, 0, RATE, CLIP, 0, 0, 0, 0, 0 };
   bn_lm_trainer *trainer;
   bn_rng         start;
   bn_rng         data;
   bn_token      *ids;
   real          *p;
   char          *state;
   const char    *dictionary = given( argc, argv, 7 );
   const char    *from = given( argc, argv, 15 );
   long           count;
   long           predicted;
   int            vocab;
   long           seed = 1;
   long           id;
   long           done;
   long           step;
   int            failed = 0;
   int            loaded;
   int            groups;
   int            D;
   int            head;
   int            reach = 0;
   int            lnorm = 0;
   int            layers = 1;
   int            tied = 0;
   const char    *sizes = NULL;
   char           rest;
   double         limit = LIMIT;
   double         before = LIMIT;
   double         memory;
   double         sum = 0;
   int            summed = 0;
   time_t         saved = time( NULL );
   double         begin = seconds();
#ifdef BN_CUDA
   void          *cuda;
   int            checked;
#endif

   if( argc < 5 || argc > 16 )
   {
      printf( "lm-train text model size steps [seed [rate [dictionary [window [batch [dropout [decay [limit [decayed [warm [from]]]]]]]]]]]\n"
              "   size: r1:GROUPS:D:HEAD with GROUPS x 8 neurons, D numbers for a token and HEAD neurons\n"
              "         in the readout, for example r1:31:32:64, and r1n:GROUPS:D:HEAD adds LayerNorm\n"
              "         r1:GROUPS:D:HEAD:REACH: a group reads only the REACH groups right before it\n"
              "         r1:GROUPS:D:HEAD:REACH:LAYERS: so many layers of GROUPS x 8 neurons, one above another,\n"
              "         with REACH 0 for all earlier groups, for example r1:39:64:256:16:6\n"
              "         r1t:... and r1nt:...: the table of tokens is also the matrix of the scores, which\n"
              "         needs HEAD = D, for example r1nt:33:128:128:16:6\n"
              "   dictionary: a file made by bin/lm-tok, without it a token is a byte\n"
              "   a minus gives the default: seed 1, rate 0.002, no dictionary, window 64, batch 16, dropout 0,\n"
              "             decay 0, limit 0.9, decayed all, warm 0, a start from random weights\n"
              "   dropout: from 0 to 0.9\n"
              "   decay: weight decay of AdamW, from 0 up, for example 0.1\n"
              "   limit: largest L2 norm of every block W_j, 0 means no limit\n"
              "   decayed: all, or matrices when the biases and the norm are not to decay\n"
              "   warm: tokens read before every window without a gradient, 0 means none\n"
              "   from: a finished model of the same size and dictionary, training starts from its weights\n"
              "         with a new Adam, a short rise and a new fall of the rate, and the model to save is\n"
              "         another file\n" );
      return 1;
   }
   if( from && strcmp( from, argv[ 2 ] ) == 0 )
   {
      printf( "The model to save has to be another file than the model to start from: %s\n", from );
      return 1;
   }

   if( strncmp( argv[ 3 ], "r1", 2 ) == 0 )
   {
      sizes = argv[ 3 ] + 2;
      if( *sizes == 'n' )
      {
         lnorm = 1;
         ++sizes;
      }
      if( *sizes == 't' )
      {
         tied = 1;
         ++sizes;
      }
   }
   if( sizes == NULL ||
       ( sscanf( sizes, ":%d:%d:%d%c", &groups, &D, &head, &rest ) != 3 &&
         sscanf( sizes, ":%d:%d:%d:%d%c", &groups, &D, &head, &reach, &rest ) != 4 &&
         sscanf( sizes, ":%d:%d:%d:%d:%d%c", &groups, &D, &head, &reach, &layers, &rest ) != 5 ) )
   {
      printf( "Unknown size: %s\n", argv[ 3 ] );
      return 1;
   }
   if( groups < 1 || groups > MOST_GROUPS || D < 1 || D > MOST_SIDE || head < 1 || head > MOST_SIDE || reach < 0 ||
       layers < 1 || layers > MOST_LAYERS )
   {
      printf( "r1:GROUPS:D:HEAD needs from 1 to %d groups, D and HEAD from 1 to %d, REACH not below 0\n"
              "and from 1 to %d LAYERS\n",
              MOST_GROUPS, MOST_SIDE, MOST_LAYERS );
      return 1;
   }
   if( tied && head != D )
   {
      printf( "With t the table of tokens is also the matrix of the scores, so HEAD has to be the same as D\n" );
      return 1;
   }
   if( reach >= groups - 1 )
      reach = 0;

   for( int i = 4; i < argc && i <= 14; ++i )
   {
      int    whole = i != 6 && ( i < 10 || i == 14 );
      char  *end;
      double value;

      if( i == 7 || i == 13 || ( i > 4 && given( argc, argv, i ) == NULL ) )
         continue;

      value = IIF( whole, ( double ) strtol( argv[ i ], &end, 10 ), strtod( argv[ i ], &end ) );
      if( end == argv[ i ] || *end != 0 || !( value >= -MOST_NUMBER && value <= MOST_NUMBER ) )
      {
         printf( "Not a %s or too large: %s\n", IIF( whole, "whole number", "number" ), argv[ i ] );
         return 1;
      }
   }

   setup.steps = atol( argv[ 4 ] );
   if( given( argc, argv, 5 ) )
      seed = atol( argv[ 5 ] );
   if( given( argc, argv, 6 ) )
      setup.lr = atof( argv[ 6 ] );
   if( given( argc, argv, 8 ) )
      setup.L = atoi( argv[ 8 ] );
   if( given( argc, argv, 9 ) )
      setup.batch = atoi( argv[ 9 ] );
   if( given( argc, argv, 10 ) )
      setup.drop = atof( argv[ 10 ] );
   if( given( argc, argv, 11 ) )
      setup.decay = atof( argv[ 11 ] );
   if( given( argc, argv, 12 ) )
      limit = atof( argv[ 12 ] );
   if( given( argc, argv, 13 ) )
   {
      if( strcmp( argv[ 13 ], "matrices" ) == 0 )
         setup.matrices = 1;
      else if( strcmp( argv[ 13 ], "all" ) != 0 )
      {
         printf( "The decayed parameters are all or matrices: %s\n", argv[ 13 ] );
         return 1;
      }
   }
   if( given( argc, argv, 14 ) )
      setup.warm = atoi( argv[ 14 ] );
   if( setup.steps < 1 || setup.lr <= 0 || setup.L < 1 || setup.batch < 1 || setup.drop < 0 || setup.drop > 0.9 ||
       setup.decay < 0 || setup.lr * setup.decay >= 1 || limit < 0 || setup.warm < 0 )
   {
      printf( "The steps, the rate, the window and the batch have to be above 0, the dropout from 0 to 0.9,\n"
              "the decay from 0 up, with rate x decay below 1, and the limit and the warm-up from 0 up\n" );
      return 1;
   }

   ids = bn_text_tokens( argv[ 1 ], dictionary, &count, &predicted, &vocab );
   if( ids == NULL || count <= setup.L )
   {
      printf( "Cannot read the text or the dictionary, or the text is too short: %s\n", argv[ 1 ] );
      return 1;
   }

   lm.V      = vocab;
   lm.D      = D;
   lm.H      = groups * GROUP_H;
   lm.limit  = limit;
   lm.memory = MEMORY;
   lm.groups = groups;
   lm.head   = head;
   lm.lnorm  = lnorm;
   lm.reach  = reach;
   lm.layers = layers;
   lm.tied   = tied;

#ifdef _OPENMP
   memory = ( 4.0 + setup.batch ) * ( double ) bn_lm_size( &lm ) * sizeof( real );
#else
   memory = 4.0 * ( double ) bn_lm_size( &lm ) * sizeof( real );
#endif
   if( computerMemory() > 0 && memory > computerMemory() )
   {
      printf( "Training would take up to %.1f GB of memory, and this computer has %.1f GB\n", memory / 1e9,
              computerMemory() / 1e9 );
      return 1;
   }

   state = bn_alloc( strlen( argv[ 2 ] ) + sizeof( STATE_END ), 1 );
   strcpy( state, argv[ 2 ] );
   strcat( state, STATE_END );

   p = bn_alloc( ( size_t ) bn_lm_size( &lm ), sizeof( real ) );
   bn_rng_seed( &start, ( uint64_t )( 4000 + seed ) );
   bn_rng_seed( &data, ( uint64_t )( 1000 + seed ) );
   bn_lm_init( &lm, &start, p );
   id = seed;

   if( from )
   {
      bn_lm  first;
      size_t np = ( size_t ) bn_lm_size( &lm );
      real  *q = bn_lm_load( &first, from );

      if( q == NULL )
      {
         printf( "Cannot read the model to start from, or it was saved with another type real: %s\n", from );
         return 1;
      }
      if( first.V != lm.V || first.D != lm.D || first.H != lm.H || first.groups != lm.groups ||
          first.head != lm.head || first.lnorm != lm.lnorm || first.reach != lm.reach ||
          bn_lm_layers( &first ) != layers || IIF( first.tied, 1, 0 ) != tied )
      {
         printf( "The model %s has another size or another number of tokens than given here.\n"
                 "It is r1%s%s:%d:%d:%d:%d:%d with %d tokens, and here the dictionary has %d tokens\n",
                 from, IIF( first.lnorm, "n", "" ), IIF( first.tied, "t", "" ), first.groups, first.D, first.head,
                 first.reach, bn_lm_layers( &first ), first.V, lm.V );
         return 1;
      }
      memcpy( p, q, sizeof( real ) * np );
      lm.memory = first.memory;
      before = first.limit;
      setup.rise = IIF( setup.steps / 10 < RISE, setup.steps / 10, RISE );
      id = ( long )( ( ( uint64_t ) seed * 0x9E3779B97F4A7C15ULL ^ checksum( q, np ) ) >> 33 );
      free( q );
   }

   trainer = bn_lm_trainer_new( &lm, &setup );
   if( trainer == NULL )
   {
      printf( "Cannot start training with these settings\n" );
      return 1;
   }

   loaded = bn_lm_trainer_load( trainer, p, &data, id, count, state );
   if( loaded < 0 )
   {
      printf( "The file %s is damaged or comes from training with other arguments\n"
              "or another model to start from. Remove it or give another name of the model\n", state );
      return 1;
   }
   done = bn_lm_trainer_done( trainer );

   bn_print_run();
   printf( "Model %s, %" PRId64 " parameters, up to %.0f MB of memory, text %ld tokens, dictionary %s, window %d, batch %d, rate %g, seed %ld, steps %ld\n",
           argv[ 3 ], bn_lm_size( &lm ), memory / 1e6, count, IIF( dictionary, dictionary, "none, a token is a byte" ),
           setup.L, setup.batch, setup.lr, seed, setup.steps );
   if( setup.drop > 0 )
      printf( "Dropout %g, the loss below is counted with it\n", setup.drop );
   if( setup.decay > 0 )
      printf( "Weight decay %g (AdamW)%s\n", setup.decay, IIF( setup.matrices, ", only on the matrices", "" ) );
   if( setup.warm > 0 )
      printf( "Warm-up of %d tokens before every window, read without a gradient\n", setup.warm );
   if( limit != LIMIT )
   {
      if( limit > 0 )
         printf( "Limit of the L2 norm of every W_j %g\n", limit );
      else
         printf( "No limit of the norm of W_j\n" );
   }
   if( from )
      printf( "Training started from the weights of %s, with a new Adam, the rate rising in the first %ld steps\n"
              "and then falling\n", from, setup.rise );
   if( from && before != limit )
      printf( "That model has the limit %g, and here the limit is %g\n", before, limit );
   if( loaded )
      printf( "Training goes on, %ld steps are already in the file %s\n", done, state );

   if( done >= setup.steps )
   {
      printf( "Training is finished and there is nothing to do\n" );
      bn_lm_trainer_free( trainer );
      free( state );
      free( p );
      free( ids );
      return 0;
   }

#ifdef BN_CUDA
   cuda = bn_cuda_new( &lm, setup.L, setup.batch, setup.drop, setup.warm );
   checked = IIF( cuda, bn_cuda_check( cuda, &lm, &setup, p, ids, count ), 0 );
   if( checked == 0 )
      return 1;
   bn_lm_trainer_batch( trainer, bn_cuda_batch, cuda );
   bn_cuda_steps( cuda, done );
   if( checked == 2 )
   {
      bn_cuda_own( cuda, &setup );
      bn_lm_trainer_update( trainer, bn_cuda_update, cuda );
   }
   else
      printf( "The step on the card differs from the library, so the clipping, the decay, Adam and the limit stay on the processor\n" );
   begin = seconds();
#endif

   printf( "   step   loss of the training windows [%s]   time of this run [s]\n", IIF( dictionary, "bit/token", "bit/byte" ) );

   signal( SIGINT, stopped );
#ifdef SIGTERM
   signal( SIGTERM, stopped );
#endif

   for( step = done + 1; step <= setup.steps; ++step )
   {
      if( stop )
         break;

      sum += bn_lm_trainer_step( trainer, p, ids, count, &data );
      ++summed;

      if( step % REPORT == 0 )
      {
         printf( "%7ld   %8.4f   %8.1f\n", step, sum / summed, seconds() - begin );
         fflush( stdout );
         sum = 0;
         summed = 0;
      }

      if( step % SAVE == 0 || step == setup.steps || difftime( time( NULL ), saved ) >= SAVE_SECONDS )
      {
#ifdef BN_CUDA
         bn_cuda_fetch( cuda, p );
#endif
         if( !bn_lm_save( &lm, p, argv[ 2 ] ) || !bn_lm_trainer_save( trainer, p, &data, id, count, state ) )
         {
            printf( "Cannot save the model or the state of training: %s\n", argv[ 2 ] );
            return 1;
         }
         saved = time( NULL );

         if( step == setup.steps )
            printf( "Saved %s\n", argv[ 2 ] );
      }
   }

   if( step <= setup.steps )
   {
#ifdef BN_CUDA
      bn_cuda_fetch( cuda, p );
#endif
      if( !bn_lm_save( &lm, p, argv[ 2 ] ) || !bn_lm_trainer_save( trainer, p, &data, id, count, state ) )
      {
         printf( "Interrupted, and cannot save the model or the state of training: %s\n", argv[ 2 ] );
         return 1;
      }
      printf( "Interrupted after step %ld, saved %s and %s\n", step - 1, argv[ 2 ], state );
      failed = 1;
   }

#ifdef BN_CUDA
   bn_cuda_free( cuda );
#endif
   bn_lm_trainer_free( trainer );
   free( state );
   free( p );
   free( ids );

   return failed;
}
