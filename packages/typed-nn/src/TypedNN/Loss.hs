-- | Differentiable measures of how wrong an output is.
module TypedNN.Loss
  ( softmaxCrossEntropy
  , squaredError
  )
where

import Data.Vector.Storable qualified as S
import GHC.TypeLits (KnownNat)
import ML.Core.Math (logSumExp)
import OpticAD (Diff (..))
import TypedNN.Tensor

-- | The negative log-probability of the true class, given a score for each
-- class. Combining softmax and cross-entropy avoids taking the logarithm of a
-- probability that has rounded to zero.
softmaxCrossEntropy :: (KnownNat n) => Label n -> Diff (Vec n) Double
softmaxCrossEntropy true = Diff $ \scores ->
  let total = logSumExp (toVector scores)
      probabilities = mapVec (\s -> exp (s - total)) scores
   in ( total - toVector scores S.! labelIndex true
      , \dy -> mapVec (* dy) (zipVecWith (-) probabilities (oneHot true))
      )

-- | The mean squared difference from a target.
squaredError :: Vec n -> Diff (Vec n) Double
squaredError target = Diff $ \output ->
  let difference = zipVecWith (-) output target
      count = fromIntegral (S.length (toVector target))
   in ( S.sum (S.map (\d -> d * d) (toVector difference)) / count
      , \dy -> mapVec (* (2 * dy / count)) difference
      )
