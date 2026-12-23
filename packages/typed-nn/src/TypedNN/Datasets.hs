{-# LANGUAGE DataKinds #-}

-- | Small classification problems for examples and tests.
module TypedNN.Datasets
  ( xor
  , spiral
  )
where

import Data.Maybe (fromMaybe)
import Data.Vector (Vector)
import Data.Vector qualified as V
import Data.Vector.Storable qualified as S
import GHC.TypeLits (KnownNat)
import ML.Core.RNG (Rand, normal)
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
