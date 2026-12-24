-- | What training needs to know about a set of parameters.
module TypedNN.Parameters
  ( Parameters (..)
  , flatten
  , unflatten
  , randomMat
  )
where

import Control.Monad.Trans.Class (lift)
import Control.Monad.Trans.State.Strict (StateT (..))
import Data.Vector.Storable (Vector)
import Data.Vector.Storable qualified as S
import GHC.TypeLits (KnownNat)
import ML.Core.RNG (Rand, normal)
import OpticAD (Additive)
import TypedNN.Tensor

-- | Collections of numbers that training can change. The shape is part of the
-- type, so parameters and gradients of different shapes can't be mixed.
class (Additive p) => Parameters p where
  -- | Apply a function to every number.
  mapParams :: (Double -> Double) -> p -> p

  -- | Combine two collections number by number.
  zipParamsWith :: (Double -> Double -> Double) -> p -> p -> p

  -- | The numbers, as a list of arrays in a fixed order.
  arrays :: p -> [Vector Double]

  -- | Take the numbers from the front of an array, in the order of 'arrays'.
  takeArrays :: StateT (Vector Double) Maybe p

instance (KnownNat n) => Parameters (Vec n) where
  mapParams = mapVec
  zipParamsWith = zipVecWith
  arrays v = [toVector v]
  takeArrays = takeNumbers (dimension @n) >>= lift . vec

instance (KnownNat r, KnownNat c) => Parameters (Mat r c) where
  mapParams = mapMat
  zipParamsWith = zipMatWith
  arrays m = [matElements m]
  takeArrays = takeNumbers (dimension @r * dimension @c) >>= lift . mat

takeNumbers :: Int -> StateT (Vector Double) Maybe (Vector Double)
takeNumbers n = StateT (Just . S.splitAt n)

-- | All parameters in one array.
flatten :: (Parameters p) => p -> Vector Double
flatten = S.concat . arrays

-- | The inverse of 'flatten'. 'Nothing' if the array has the wrong length.
unflatten :: (Parameters p) => Vector Double -> Maybe p
unflatten numbers = do
  (result, unused) <- runStateT takeArrays numbers
  if S.null unused then Just result else Nothing

-- | A matrix of random numbers with mean 0 and the given standard deviation.
randomMat :: forall r c. (KnownNat r, KnownNat c) => Double -> Rand (Mat r c)
randomMat spread = do
  numbers <- S.replicateM (dimension @r * dimension @c) ((* spread) <$> normal)
  case mat numbers of
    Just m -> pure m
    Nothing -> error "randomMat: impossible, the array has the size of the matrix"
