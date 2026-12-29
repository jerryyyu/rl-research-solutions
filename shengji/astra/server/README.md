# Sheng Ji bot

The referee imports `mybot.make_bot`. The submitted `strategy.so` is built for
Linux x86-64-v3. Run `sh server/build.sh` from the repository root to rebuild it
with g++. Play uses a single thread. The model files contain raw float32 weights
for the small feed-forward networks in `evaluator.h`. They load at startup.

## Information available to a seat

The Python adapter packs the actor's hand, public trump information, public
plays, and cards shown on failed throws. Only the banker supplies the actual
burial. Each seat tracks its own notices and random number stream. The native
code replays tricks to reconstruct the remaining deck, score, incumbent,
suit voids and pair constraints. It samples unknown hands and the burial by
proposing card swaps between hidden locations, weighted by the public evidence.

## Search

* Two 64-bit sets encode a hand. The first contains every card present, and
  the second contains duplicates. Suits are contiguous and ordered by rank.
* The banker scores possible subsets within each suit and combines the best
  alternatives by number of cards discarded. The score was fitted on
  simulations comparing different burials of the same deal.
* The play generator considers singles, pairs, tractors, throws, and responses
  preserving the mandatory shape. For large choices of free discards it
  combines greedy fills with bounded enumeration.
* The bot compares actions on common samples of the hidden cards. Each
  trial plays out the round and includes the last-trick multiplier. The
  objective blends points and the referee's level utility, with more weight
  on levels late in the round. It periodically eliminates weaker actions.
* Rollouts mix fast rules and learned move evaluations. In the last four
  cards, some trials use alpha-beta search on the sampled deal. Actual play
  still averages over uncertainty in the hands.
* `MOVE_SECONDS` sets the time scale. Leads and burial receive larger budgets
  than most follows. Forced plays return immediately, and at very small
  budgets the learned ranking can select a move directly.

## Learning

All training examples came from local simulation. The lead and follow models
learned from differences in final scores after trying different actions from
the same position. The hidden-card model learned to distinguish a true
assignment of two unseen cards from one with their locations exchanged.
A separate logistic regression on public plays estimates how often to
simulate loose play. The evaluation deals were separate from training.
