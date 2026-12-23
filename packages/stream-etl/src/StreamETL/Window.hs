{-# LANGUAGE DerivingStrategies #-}

-- | Summaries of the most recent values in a stream.
module StreamETL.Window
  ( -- * Sliding windows
    Window
  , emptyWindow
  , push
  , summary

    -- * Mean and variance
  , Moments
  , moments
  , average
  , deviation
  )
where

import Data.List (foldl')
import Data.Vector.Storable (Vector)
import Data.Vector.Storable qualified as S

-- | The combined summary of the last few values, for any way of combining
-- summaries.
--
-- Values are only ever added, never subtracted. That matters for numbers:
-- subtracting old values from a running total lets rounding errors build up.
--
-- This is a queue made of two lists. Each value moves from one to the other
-- once, so adding a value takes constant time on average.
data Window a = Window
  { capacity :: !Int
  , older :: ![a]
  -- ^ Oldest first. Each element also includes all the ones after it.
  , newer :: ![a]
  -- ^ Newest first.
  , newerTotal :: !(Maybe a)
  , used :: !Int
  }

-- | A window that keeps the given number of values. Sizes below 1 count as 1.
emptyWindow :: Int -> Window a
emptyWindow size = Window (max 1 size) [] [] Nothing 0

-- | Add a value, dropping the oldest if the window is full.
push :: (Semigroup a) => a -> Window a -> Window a
push !x window
  | used window == capacity window = add (dropOldest window)
  | otherwise = add window
  where
    add w =
      let !total = maybe x (<> x) (newerTotal w)
       in w{newer = x : newer w, newerTotal = Just total, used = used w + 1}

dropOldest :: (Semigroup a) => Window a -> Window a
dropOldest window = case older window of
  _ : rest -> window{older = rest, used = used window - 1}
  [] ->
    window
      { older = drop 1 (foldl' include [] (newer window))
      , newer = []
      , newerTotal = Nothing
      , used = max 0 (used window - 1)
      }
  where
    include [] x = [x]
    include totals@(total : _) x = let !total' = x <> total in total' : totals

-- | Everything in the window, combined from oldest to newest. 'Nothing' if it
-- is empty.
summary :: (Semigroup a) => Window a -> Maybe a
summary window = case older window of
  total : _ -> Just (maybe total (total <>) (newerTotal window))
  [] -> newerTotal window

-- | The count, means and variation of a set of measurement vectors, which must
-- all have the same length.
data Moments = Moments !Int !(Vector Double) !(Vector Double)
  deriving stock (Eq, Show)

-- | Combines two sets without needing their original values. See Chan, Golub
-- and LeVeque, "Updating Formulae and a Pairwise Algorithm for Computing Sample
-- Variances".
instance Semigroup Moments where
  Moments n means squares <> Moments n' means' squares' =
    Moments (n + n') combinedMeans combinedSquares
    where
      total = fromIntegral (n + n')
      share = fromIntegral n' / total
      weight = fromIntegral n * share
      combinedMeans = S.zipWith (\m m' -> m + (m' - m) * share) means means'
      combinedSquares =
        S.zipWith4
          (\s s' m m' -> let d = m' - m in s + s' + d * d * weight)
          squares
          squares'
          means
          means'

-- | A single vector of measurements.
moments :: Vector Double -> Moments
moments xs = Moments 1 xs (S.map (const 0) xs)

-- | The mean of each measurement.
average :: Moments -> Vector Double
average (Moments _ means _) = means

-- | The sample standard deviation of each measurement, or 0 for a single
-- vector.
deviation :: Moments -> Vector Double
deviation (Moments n _ squares)
  | n < 2 = squares
  | otherwise = S.map (\s -> sqrt (s / fromIntegral (n - 1))) squares
