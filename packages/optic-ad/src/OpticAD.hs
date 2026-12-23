-- | Reverse-mode automatic differentiation built from pure functions.
--
-- The gradient of @x + x * y@ at @(3, 4)@:
--
-- > gradient (fanout exl mul >>> add) (3, 4) == (5, 3)
module OpticAD
  ( module OpticAD.Diff
  , module OpticAD.Scalar
  )
where

import OpticAD.Diff
import OpticAD.Scalar
