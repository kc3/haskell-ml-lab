# mcts-lab

Two ways to choose a move in a game, and a tournament to compare them on Connect 4.

## The idea

A game is described once, by a type class:

```haskell
class Game s where
  type Move s
  toMove     :: s -> Player
  legalMoves :: s -> [Move s]
  play       :: Move s -> s -> s
  outcome    :: s -> Maybe Outcome
```

Both searches work with any game that has these functions:

| Search | How it works | What it needs |
|---|---|---|
| **Alpha-beta** | Looks a fixed number of moves ahead, skipping moves that can't change the answer | A way to estimate how good an unfinished game is |
| **Monte Carlo tree search (MCTS)** | Plays many random games, spending more of them on promising moves | Only the rules |

Two properties of Haskell keep the code short:

- **Positions never change.** Trying a move makes a new position, so there is nothing to undo.
- **Trees are lazy.** `gameTree` describes every possible game, but only the parts that a search looks at are built. Alpha-beta skips branches just by not looking at them.

MCTS returns an endless list of improving answers. The caller decides when to stop, either after a number of random games or when time runs out.

## Example

The first player has three in a row, so both searches should finish it in column 3 (columns count from 0):

```haskell
import MCTSLab
import MCTSLab.Connect4
import ML.Core.RNG (seeded)

main :: IO ()
main = do
  let Just board = fromMoves [0, 0, 1, 1, 2, 2]
  print (fst <$> bestMove estimate 4 board)
  print (mostVisited (search defaultExploration board (seeded 1) !! 1000))
```

You can also play against it, or watch the two searches play each other:

```sh
cabal run connect4 -- play
cabal run connect4 -- watch
```

## Tournament results

Each pair of games starts from the same random two-move opening, with the players swapping sides. This gives variety, and cancels out any advantage the opening gives.

Both searches won all 400 of their games against random moves. Against each other, the result depends on how much work each one does:

| MCTS games per move | Alpha-beta depth | Games played | MCTS win rate | 95% interval |
|---|---|---|---|---|
| 1,000 | 2 | 400 | 60.6% | 55.8% to 65.3% |
| 1,000 | 4 | 400 | 36.6% | 32.1% to 41.5% |
| 1,000 | 6 | 400 | 31.1% | 26.8% to 35.8% |
| 3,000 | 6 | 400 | 36.9% | 32.3% to 41.7% |
| 10,000 | 6 | 400 | 50.5% | 45.6% to 55.4% |

Draws count as half a win. To reproduce a row, set its options:

```sh
cabal run connect4 -- tournament --pairs 200 --games 10000 --depth 6
```

**Alpha-beta is the better choice here.** From the opening position, it takes about 0.4 ms to look 6 moves ahead, while 1,000 random games take about 2.7 ms. MCTS needs about 10,000 games per move to draw level. Connect 4 suits alpha-beta: there are at most 7 moves to consider, and a simple estimate works well. MCTS is more useful when there are many moves or no good estimate.

**Short tournaments can mislead.** I repeated the 1,000-game, depth 6 match 40 times with different seeds and 100 games each. The win rate ranged from 19% to 42.5%, with an average of 27.4%. The 95% interval contained that average in 39 of the 40 runs.

## Performance

Measured from the opening position with `cabal bench mcts-lab`, on one thread:

| Task | Time |
|---|---|
| Minimax, 6 moves ahead | 63.5 ms |
| Alpha-beta, 6 moves ahead | 0.41 ms |
| MCTS, 1,000 random games | 2.7 ms |

Alpha-beta gives the same score as minimax about 150 times faster.

Each player's pieces fit in one 64-bit number, so checking for four in a row takes a few shifts. Tournament games run in parallel, and the results don't depend on the number of threads.

## Limitations

- MCTS can still choose a losing move if its budget is small. With 2,000 games per move, it lost 1 of 200 tic-tac-toe games when moving second against a perfect player. With 10,000, it lost none of 1,200.
- Each search runs on one thread. Only separate games run in parallel.
- Neither search remembers positions that can be reached in more than one way, or reuses work from the previous move.
- The Connect 4 estimate only counts open lines. Strong programs know much more.

## Testing

- The numbers of possible games and positions match published counts.
- Alpha-beta gives the same score as plain minimax, and never looks at more positions.
- Four in a row is found in the same positions as by a slow search of the grid.
- MCTS finds immediate wins and blocks immediate losses.
- MCTS doesn't lose at tic-tac-toe to a perfect player, over a fixed set of seeds.
- The same seed gives the same move.

## Related work

- Levente Kocsis and Csaba Szepesvári, *Bandit based Monte-Carlo Planning*, introduced the rule used here to choose which move to explore.
- John Hughes, *Why Functional Programming Matters*, uses alpha-beta on a lazy game tree as an example of modular programming.

## Would Python be better here?

Not for the search itself: it is millions of small steps that can't be done as array operations, which is slow in plain Python. For learning to play, as AlphaZero does, Python has the neural network libraries, usually with the search written in C++.
