{-# LANGUAGE DataKinds #-}
{-# LANGUAGE RoleAnnotations #-}

-- | Two types with a size parameter and hidden constructors. Only one has a
-- nominal role.
--
-- They need their own module: where a newtype's constructor is in scope,
-- 'Data.Coerce.coerce' can unwrap it whatever its role.
module Sized
  ( Sized
  , sized
  , combine
  , Unprotected
  , unprotected
  )
where

import GHC.TypeLits (Nat)

type role Sized nominal

newtype Sized (n :: Nat) = Sized Int

sized :: Int -> Sized n
sized = Sized

combine :: Sized n -> Sized n -> Int
combine (Sized a) (Sized b) = a + b

newtype Unprotected (n :: Nat) = Unprotected Int

unprotected :: Int -> Unprotected n
unprotected = Unprotected
