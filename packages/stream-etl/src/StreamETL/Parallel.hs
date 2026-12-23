{-# LANGUAGE LambdaCase #-}

-- | Running work on several threads without changing the order of results.
module StreamETL.Parallel
  ( mapOrdered
  )
where

import Control.Concurrent.Async
import Control.Concurrent.STM
import Control.DeepSeq (NFData, force)
import Control.Exception (evaluate)
import Control.Monad (forM_)
import Control.Monad.IO.Class (liftIO)
import Data.Conduit
import Data.Conduit.List qualified as CL

-- | Apply a function to every element using a number of worker threads.
--
-- The consumer receives results in the order of the input. Workers evaluate
-- results fully, so the consumer isn't left with their work.
--
-- At most @2 * workers@ results wait for the consumer. When that many are
-- waiting, reading pauses until the consumer catches up.
--
-- All threads stop when the consumer returns, even if there is input left. An
-- exception in the source, the function or the consumer stops everything and
-- is thrown to the caller.
mapOrdered
  :: (NFData b)
  => Int
  -- ^ The number of workers. Values below 1 count as 1.
  -> (a -> b)
  -> ConduitT () a IO ()
  -- ^ The input.
  -> (ConduitT () b IO () -> IO r)
  -- ^ The consumer, given a stream of results.
  -> IO r
mapOrdered workers f source consume = do
  let count = max 1 workers
      capacity = fromIntegral (2 * count)
  jobs <- newTBQueueIO capacity
  -- One slot per element, in input order. Workers fill slots in any order.
  slots <- newTBQueueIO capacity
  inputDone <- newTVarIO False

  let reader = do
        runConduit $ source .| CL.mapM_ submit
        atomically (writeTVar inputDone True)

      submit a = do
        slot <- newEmptyTMVarIO
        -- Queuing the slot first limits the number of unfinished results.
        atomically (writeTBQueue slots slot)
        atomically (writeTBQueue jobs (a, slot))

      worker = do
        job <- atomically $ (Just <$> readTBQueue jobs) `orElse` (Nothing <$ whenDone)
        forM_ job $ \(a, slot) -> do
          b <- evaluate (force (f a))
          atomically (putTMVar slot b)
          worker

      whenDone = readTVar inputDone >>= check

      background = concurrently_ reader (replicateConcurrently_ count worker)

  withAsync background $ \running -> do
    -- Waiting on the background work as well means that its exceptions reach
    -- the consumer instead of leaving it blocked.
    let nextSlot = (Just <$> readTBQueue slots) `orElse` (Nothing <$ waitSTM running)
        result slot = takeTMVar slot `orElse` (waitSTM running >> retry)
        results =
          liftIO (atomically nextSlot) >>= \case
            Nothing -> pure ()
            Just slot -> liftIO (atomically (result slot)) >>= yield >> results
    consume results
