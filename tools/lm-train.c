/*
 * Copyright (c) 2024-2026 Spatia-AI
 * https://github.com/Spatia-AI/Spatia
 *
 * Program...: Spatia
 * File......: lm-train.c
 *
 */

/* Trains a language model on a text file and saves it.
 *
 *    bin/lm-train text model size steps [seed [rate [dictionary [window [batch [dropout [decay [limit [decayed [warm [from]]]]]]]]]]]
 *
 * The size is given as r1:GROUPS:D:HEAD. The state then has GROUPS groups of 8
 * neurons, a token is turned into D numbers and the readout goes through HEAD
 * tanh neurons. With r1n in place of r1 LayerNorm is added before O. The model
 * r1-512-s1 has the size r1:31:32:64 with a dictionary of 512 tokens. A model
 * whose training would take more than 4 GB of memory is refused.
 *
 * With a fifth number, r1:GROUPS:D:HEAD:REACH, a group reads only the REACH
 * groups right before it. Without it, or with 0, a group reads all earlier
 * groups.
 *
 * With a sixth number, r1:GROUPS:D:HEAD:REACH:LAYERS, the state has so many
 * layers of GROUPS x 8 neurons each. The first layer reads the token, every
 * layer above it reads the sum of the new states of all layers below it after
 * a norm of its own, and the readout reads the sum of all layers, see bn_lm.
 * REACH is then given too, and 0 means all earlier groups. For example
 * r1:39:64:256:16:6 has 6 layers of 39 groups and about as many parameters as
 * r1:235:64:256:16.
 *
 * With r1t in place of r1, or r1nt in place of r1n, the table of tokens is
 * also the matrix of the scores, as in GPT-2 and Gemma 3, which needs
 * HEAD = D, see bn_lm. For example r1nt:33:128:128:16:6.
 *
 * The number of tokens comes from the dictionary, which is a file made by
 * bin/lm-tok, and without it a token is one byte. A minus in place of any of
 * the last eleven arguments gives its default, which is seed 1, rate 0.002, no
 * dictionary, a window of 64 tokens, a batch of 16 windows, no dropout, no
 * weight decay, the limit 0.9, the decay of all parameters, no warm-up and a
 * start from random weights. The decay is that of AdamW, see bn_adam_step.
 *
 * With a warm-up of n tokens the model first reads the n tokens that stand
 * before a window in the text, without a gradient, and the window starts from
 * the state they leave and not from zeros, see bn_lm_loss_warm. The model then
 * learns to use a text longer than the window. The windows are drawn as
 * without the warm-up.
 *
 * The limit is the largest L2 norm of every block W_j, and 0 means no limit,
 * so the step of the state is then not kept a contraction. It is there to
 * measure what the limit costs or gives. With the word matrices in place of
 * decayed only the matrices decay and not the biases and the norm, see
 * bn_lm_setup, and the word all means all parameters.
 *
 * Next to the model the file model.state keeps the state of training. When
 * training is stopped, it goes on from the last save after the program is
 * started again with the same arguments, and the result is the same as without
 * the break. To start from scratch the file is removed or another name of the
 * model is given.
 *
 * With from, the file of a finished model, training starts from its weights
 * and not from random ones. Adam starts from zeros and the rate falls again
 * from rate to 0.1 rate in the given steps, so this is a new training and not
 * the old one resumed. It is how a model learns more when the text has grown,
 * and the text given is then the whole one, the earlier text together with
 * the new one. The size and the dictionary have to be those of the model. The
 * file of a model keeps only the number of its tokens, so another dictionary
 * with as many tokens is not noticed. The limit is the one given here. The
 * model to save has to be another file than from, so the earlier model stays
 * as it was. A stopped training goes on from model.state as before, and from
 * has to be the same file then.
 *
 * The program does not score the model. The loss it prints comes from the
 * windows it has just learned from.
 *
 * Built with BN_CUDA, which make cuda does, the program is bin/lm-train-cuda.
 * Every step is then computed on a graphics card by cuda/lm-train.cu, and the
 * parameters come back to the processor only to be saved. The windows are
 * drawn on the processor as before. Before training one batch and one step are
 * computed both on the card and on the processor. The program stops when the
 * gradients differ too much. When only the parameters after the step do, the
 * card computes the windows and the rest of the step stays on the processor.
 * With dropout the numbers to switch off are drawn on the processor, the same
 * ones as without the card, and the check is made with them.
 */

#include "spatia.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef BN_CUDA
/* In cuda/lm-train.cu. */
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

#define LENGTH       64      /* predictions in a window by default */
#define BATCH        16      /* windows in a step by default */
#define RATE         0.002
#define CLIP         1.0
#define LIMIT        0.9     /* limit of the L2 norm of every W_j */
#define MEMORY       8       /* a gate starts from g = 1 - 1/MEMORY, in a layer above the first from 1/MEMORY */
#define GROUP_H      8       /* neurons in a group */
#define REPORT       100     /* a line on the screen every so many steps */
#define SAVE         1000    /* the model and the state of training are saved every so many steps */
#define SAVE_SECONDS 60      /* and at least this often */
#define STATE_END    ".state"
#define MOST_SIDE    1048576 /* the largest D, HEAD and number of neurons that bn_lm_load reads from a file */
#define MOST_GROUPS  ( MOST_SIDE / GROUP_H )
#define MOST_LAYERS  64      /* the largest number of layers that bn_lm_load reads from a file */
#define MOST_MEMORY  4.0e9   /* bytes of memory for training */
#define MOST_NUMBER  2.0e9   /* a number given as an argument: int, and long on Windows, hold about 2 billion */

/* The argument with the number index, or NULL when it is missing or a minus,
 * which both mean the default.
 */
static const char *given( int argc, char **argv, int index )
{
   if( index >= argc || strcmp( argv[ index ], "-" ) == 0 )
      return NULL;

   return argv[ index ];
}

/* The time of the clock in seconds. The function clock is not used, because on
 * Linux it adds up the processor time of all threads.
 */
static double seconds( void )
{
   struct timespec now;

   timespec_get( &now, TIME_UTC );

   return ( double ) now.tv_sec + now.tv_nsec / 1e9;
}

/* The FNV-1a checksum of count parameters, as in bn_tok_checksum. */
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

int main( int argc, char **argv )
{
   bn_lm          lm;
   bn_lm_setup    setup = { LENGTH, BATCH, 0, RATE, CLIP, 0, 0, 0, 0 };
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
   int            loaded;
   int            groups;
   int            D;
   int            head;
   int            reach = 0;
   int            lnorm = 0;
   int            layers = 1;
   int            tied = 0;
   const char    *sizes = NULL;   /* the size after r1, n and t */
   char           rest;
   double         limit = LIMIT;
   double         before = LIMIT;   /* the limit of the model to start from */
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
              "         with a new Adam and a new fall of the rate, and the model to save is another file\n" );
      return 1;
   }
   if( from && strcmp( from, argv[ 2 ] ) == 0 )
   {
      printf( "The model to save has to be another file than the model to start from: %s\n", from );
      return 1;
   }

   /* The size starts with r1, then n for LayerNorm and t for the tied table, in
    * this order, and then the colon.
    */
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
   /* A reach that covers all earlier groups is the same model as without it. */
   if( reach >= groups - 1 )
      reach = 0;

   /* atol and atof give 0 for a text that is not a number and stop at the first
    * wrong character, so 0,1 would be read as 0 and 2e4 steps as 2. So every
    * number given is checked first. The steps, the seed, the window, the batch
    * and the warm-up are whole numbers. The dictionary and the word of the
    * decay are not numbers.
    */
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

   /* The library counts the parameters in int64_t, so their number is not
    * limited here. The memory is.
    *
    * Training keeps the weights, two buffers of Adam and the gradient, and with
    * OpenMP every window of a batch has its own gradient too. The text and the
    * buffers of the windows are not counted.
    */
#ifdef _OPENMP
   memory = ( 4.0 + setup.batch ) * ( double ) bn_lm_size( &lm ) * sizeof( real );
#else
   memory = 4.0 * ( double ) bn_lm_size( &lm ) * sizeof( real );
#endif
   if( memory > MOST_MEMORY )
   {
      printf( "Training would take up to %.1f GB of memory, and the limit is %.0f GB\n", memory / 1e9, MOST_MEMORY / 1e9 );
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

   /* With from the weights of a finished model take the place of the random
    * ones. Its sizes have to be the ones given. Its limit can differ, because
    * the limit of this training is the one given here, and every step applies
    * it. The number memory only tells from which gates the model once started,
    * so the one of the file is kept.
    *
    * The number kept in the state of training is then made of the seed and of
    * these weights, so a stopped training does not go on with another model to
    * start from. It has 31 bits, because a long has 32 on Windows.
    */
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
      id = ( long )( ( ( uint64_t ) seed * 0x9E3779B97F4A7C15ULL ^ checksum( q, np ) ) >> 33 );
      free( q );
   }

   trainer = bn_lm_trainer_new( &lm, &setup );
   if( trainer == NULL )
   {
      printf( "Cannot start training with these settings\n" );
      return 1;
   }

   /* The state from the file takes the place of a fresh start, which means the
    * weights, Adam, the number of steps and the drawing of windows.
    */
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
      printf( "Training started from the weights of %s, with a new Adam and a new fall of the rate\n", from );
   if( from && before != limit )
      printf( "That model has the limit %g, and here the limit is %g\n", before, limit );
   if( loaded )
      printf( "Training goes on, %ld steps are already in the file %s\n", done, state );

#ifdef BN_CUDA
   cuda = bn_cuda_new( &lm, setup.L, setup.batch, setup.drop, setup.warm );
   checked = IIF( cuda, bn_cuda_check( cuda, &lm, &setup, p, ids, count ), 0 );
   if( checked == 0 )
      return 1;
   bn_lm_trainer_batch( trainer, bn_cuda_batch, cuda );
   /* The dropout of a window is drawn from the number of its step, so after a
    * break the card has to count the steps from where the file ends.
    */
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

   if( done >= setup.steps )
      printf( "Training is finished and there is nothing to do\n" );
   else
      printf( "   step   loss of the training windows [%s]   time of this run [s]\n", IIF( dictionary, "bit/token", "bit/byte" ) );

   for( long step = done + 1; step <= setup.steps; ++step )
   {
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

#ifdef BN_CUDA
   bn_cuda_free( cuda );
#endif
   bn_lm_trainer_free( trainer );
   free( state );
   free( p );
   free( ids );

   return 0;
}
