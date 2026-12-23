{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE TypeFamilies #-}

-- | Tic-tac-toe, which is small enough to search completely.
module MCTSLab.TicTacToe
  ( Board
  , emptyBoard
  )
where

import MCTSLab.Game

-- | The squares taken by each player, latest first.
data Board = Board ![Int] ![Int]
  deriving stock (Eq, Show)

-- | The start of the game.
emptyBoard :: Board
emptyBoard = Board [] []

instance Game Board where
  -- Squares are numbered from 0, row by row.
  type Move Board = Int

  toMove (Board first second)
    | length first == length second = First
    | otherwise = Second

  legalMoves board@(Board first second) = case outcome board of
    Just _ -> []
    Nothing -> [i | i <- [0 .. 8], i `notElem` first, i `notElem` second]

  play move board@(Board first second) = case toMove board of
    First -> Board (move : first) second
    Second -> Board first (move : second)

  outcome (Board first second)
    | hasLine first = Just (Win First)
    | hasLine second = Just (Win Second)
    | length first + length second == 9 = Just Draw
    | otherwise = Nothing

hasLine :: [Int] -> Bool
hasLine taken = any (all (`elem` taken)) winningLines
  where
    winningLines =
      [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
        <> [[0, 3, 6], [1, 4, 7], [2, 5, 8]]
        <> [[0, 4, 8], [2, 4, 6]]
