{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE TypeFamilies #-}

-- | What a two-player game is.
module MCTSLab.Game
  ( Game (..)
  , Player (..)
  , opponent
  , Outcome (..)

    -- * Game trees
  , Tree (..)
  , gameTree
  )
where

-- | The player who moves first in the game, or the one who moves second.
data Player = First | Second
  deriving stock (Bounded, Enum, Eq, Show)

-- | The other player.
opponent :: Player -> Player
opponent First = Second
opponent Second = First

-- | How a finished game ended.
data Outcome = Win Player | Draw
  deriving stock (Eq, Show)

-- | A game with positions of type @s@, in which two players take turns, nothing
-- is hidden and nothing is random.
class Game s where
  -- | A way to change a position.
  type Move s

  -- | Whose turn it is.
  toMove :: s -> Player

  -- | The moves the rules allow. Finished games have none, and unfinished games
  -- have at least one. Searches are faster if strong moves come first.
  legalMoves :: s -> [Move s]

  -- | The position after a move, which must be legal.
  play :: Move s -> s -> s

  -- | How the game ended, or 'Nothing' if it hasn't.
  outcome :: s -> Maybe Outcome

-- | A position and everything that can follow it.
data Tree s = Tree
  { position :: s
  -- ^ The position at this point.
  , branches :: [(Move s, Tree s)]
  -- ^ Each legal move, and what can follow it.
  }

-- | The whole tree of a game from some position. It can be far too large to
-- store, but only the parts that are looked at are ever built.
gameTree :: (Game s) => s -> Tree s
gameTree s = Tree s [(move, gameTree (play move s)) | move <- legalMoves s]
