{-# LANGUAGE DataKinds #-}
{-# OPTIONS_GHC -fdefer-type-errors -Wno-deferred-type-errors #-}
{-# OPTIONS_GHC -fno-defer-typed-holes -fno-defer-out-of-scope-variables #-}

-- | Expressions GHC must reject, each beside a version it must accept.
module IllTyped
  ( sizesDiffer
  , sizesMatch
  , nominalCoercion
  , phantomCoercion
  )
where

import Data.Coerce (coerce)
import Sized

three :: Sized 3
three = sized 3

four :: Sized 4
four = sized 4

sizesDiffer :: Int
sizesDiffer = combine three four

sizesMatch :: Int
sizesMatch = combine three three

nominalCoercion :: Sized 4
nominalCoercion = coerce three

-- | Accepted, which is why sized types need a nominal role.
phantomCoercion :: Unprotected 4
phantomCoercion = coerce (unprotected 3 :: Unprotected 3)
