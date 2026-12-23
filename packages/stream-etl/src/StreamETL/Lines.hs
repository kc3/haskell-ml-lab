{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE LambdaCase #-}
{-# LANGUAGE OverloadedStrings #-}

-- | Splitting a stream of bytes into lines without trusting their length.
module StreamETL.Lines
  ( Line (..)
  , boundedLines
  )
where

import Data.ByteString (ByteString)
import Data.ByteString qualified as B
import Data.Conduit (ConduitT, await, yield)
import Data.Maybe (fromMaybe)

-- | One line of input, without its line ending.
data Line = Line
  { lineNumber :: !Int
  -- ^ The position in the input, starting from 1.
  , content :: !ByteString
  -- ^ The text, or the start of it if the line was too long.
  , tooLong :: !Bool
  -- ^ Whether the line was longer than the limit.
  }
  deriving stock (Eq, Show)

-- | Part of a line whose end hasn't been read yet, latest piece first.
data Pending = Pending ![ByteString] !Int !Bool

-- | Split input into lines, keeping at most the given number of bytes of each.
-- The rest of a longer line is read and discarded, so a missing line ending
-- can't use up memory.
--
-- Lines may end with @\\n@ or @\\r\\n@. How the input is divided into pieces
-- doesn't affect the result.
boundedLines :: (Monad m) => Int -> ConduitT ByteString Line m ()
boundedLines limit = go 1 (Pending [] 0 False)
  where
    go !n pending =
      await >>= \case
        Nothing -> case pending of
          Pending _ 0 False -> pure ()
          _ -> yield (finish n pending)
        Just bytes -> split n pending bytes

    split !n pending bytes = case B.elemIndex 10 bytes of
      Nothing -> go n (append pending bytes)
      Just i -> do
        yield (finish n (append pending (B.take i bytes)))
        split (n + 1) (Pending [] 0 False) (B.drop (i + 1) bytes)

    append pending@(Pending pieces size long) bytes
      | long || B.null bytes = pending
      | B.length bytes > room = Pending (B.take room bytes : pieces) limit True
      | otherwise = Pending (bytes : pieces) (size + B.length bytes) False
      where
        room = limit - size

    finish n (Pending pieces _ long) = Line n text long
      where
        whole = B.concat (reverse pieces)
        text = if long then whole else fromMaybe whole (B.stripSuffix "\r" whole)
