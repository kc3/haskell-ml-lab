{-# LANGUAGE DataKinds #-}

-- | Small classification problems for examples and tests.
module TypedNN.Datasets
  ( xor
  , spiral
  , recall
  )
where

import Data.Maybe (fromMaybe)
import Data.Vector (Vector)
import Data.Vector qualified as V
import Data.Vector.Storable qualified as S
import GHC.TypeLits (KnownNat)
import ML.Core.RNG (Rand, normal, shuffle, uniformInt)
import TypedNN.Tensor

-- | The four cases of exclusive or. A network without a hidden layer can't
-- learn this.
xor :: Vector (Vec 2, Label 2)
xor =
  V.fromList [point a b (if a == b then 0 else 1) | a <- [0, 1], b <- [0, 1]]

-- | Three interleaved spiral arms, one per class, with the given number of
-- points on each arm.
spiral :: Int -> Rand (Vector (Vec 2, Label 3))
spiral perArm =
  V.fromList <$> sequence [onArm arm i | arm <- [0, 1, 2], i <- [1 .. perArm]]
  where
    onArm arm i = do
      noise <- normal
      let radius = fromIntegral i / fromIntegral perArm
          angle = 4 * radius + fromIntegral arm * 2 * pi / 3 + 0.2 * noise
      pure (point (radius * sin angle) (radius * cos angle) arm)

point :: (KnownNat n) => Double -> Double -> Int -> (Vec 2, Label n)
point x y c =
  fromMaybe
    (error ("point: class out of range: " <> show c))
    ((,) <$> vec (S.fromList [x, y]) <*> label c)

-- | Sequences of five key-value pairs followed by one key. The class is the
-- value stored under that key.
--
-- There are 8 keys, 4 values and no repeated keys. Each position has 8 inputs
-- that mark its key, then 4 that mark its value, which are 0 at the last
-- position.
recall :: Int -> Rand (Vector (Mat 6 12, Label 4))
recall count = V.replicateM count $ do
  keys <- S.toList . S.take 5 <$> shuffle (S.fromList [0 .. 7 :: Int])
  values <- traverse (const (uniformInt 4)) keys
  asked <- uniformInt 5
  let stored = [mark 8 k <> mark 4 v | (k, v) <- zip keys values]
      question = mark 8 (keys !! asked) <> replicate 4 0
  pure $
    fromMaybe
      (error "recall: impossible, sizes and labels are in range")
      ((,) <$> mat (S.fromList (concat stored <> question)) <*> label (values !! asked))
  where
    mark :: Int -> Int -> [Double]
    mark size i = [if i == j then 1 else 0 | j <- [0 .. size - 1]]
