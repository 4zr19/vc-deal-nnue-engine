I'm a beginner. Build a project that trains an NNUE-style neural network, like
the one in Stockfish, to estimate VC deal payouts. It's separate from my
vc-deal-engine project, so don't change that one.

HOW TO WORK WITH ME
- First, save this whole prompt as PLAN.md.
- Do one phase at a time. Explain your plan in plain English and wait for my OK
  before coding.
- After each phase, run the tests, show me the real output, and ask me 3
  questions to check my understanding. Then stop.
- Commit after each phase I approve. Ask me before creating a GitHub repository,
  and make it private.
- Never invent results or change an expected answer to make a test pass. If my
  plan has a flaw, tell me.

MY LAPTOP
- It has an RTX 5050 with 8 GB of memory. Use Python and PyTorch. Check the
  official install instructions for a version that supports my GPU, and confirm
  it works. If it doesn't, use the CPU.
- Before any long job, run a small test, estimate the full time, and tell me. If
  it's over 30 minutes, suggest a faster way first.
- Leave at least 2 CPU cores free so I can keep using my laptop.
- Show a progress bar with the time remaining.
- Save progress regularly, and let me stop and resume without starting over.
- If the GPU runs out of memory, use a smaller batch size and tell me.

PHASE 1: EXACT SIMULATOR
- Use 8 inputs with 10 settings each: investment, pre-money, liquidation
  preference, participation cap, yearly dividend, years to exit, later dilution,
  and money owed to later investors first.
- Show me the settings and payout rules before coding. Label every assumption.
- Output the average investor and founder payouts over 10,000 fixed exits.
- Test against examples worked out by hand. All payouts, including any share for
  later investors, must add up to the exit.

PHASE 2: DATA
- Score 500,000 random deals with the simulator.
- Split them 80/10/10 into training, validation, and test sets, with no
  duplicate deals across sets. Use a fixed seed.

PHASE 3: TRAINING
- First build two baselines: a linear model and a small normal network.
- Then build the NNUE-style network: 80 on/off inputs (one per setting), a wide
  first layer, and small layers after it.
- Save the best version by validation error. Don't use the test set yet.

PHASE 4: FAST UPDATES
- When one term changes, update the first layer by subtracting the old setting
  and adding the new one, instead of recalculating everything. This is the main
  NNUE idea.
- Test that fast updates match a full recalculation, within tiny rounding
  differences.

PHASE 5: HONEST RESULTS
- On the test set, report the average error in dollars, the average of the worst
  1% of errors, and how often the network picks the same best single-term change
  as the simulator.
- Compare its speed with a well-optimized simulator and with full recalculation,
  on the same hardware.

---

# DECISIONS (approved 2026-12-25)

Everything above this line is the original prompt, unchanged. Where the two
differ, these decisions win.

## Phase 1: settings

| Input | Settings |
|---|---|
| Investment ($M) | 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5 |
| Pre-money ($M) | 5, 6, 7, 8, 10, 12, 15, 20, 25, 30 |
| Liquidation preference (x investment) | 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4 |
| Extra participation cap (x investment) | 0 (none), 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, no limit |
| Yearly dividend | 0, 1, 2, 3, 4, 5, 6, 8, 10, 12% |
| Years to exit | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 |
| Later dilution | 0, 5, 10, 15, 20, 30, 40, 50, 60, 70% |
| Owed to later investors first ($M) | 0, 0.5, 1, 2, 3, 5, 10, 20, 30, 50 |

"Participation cap" is called "extra participation cap" everywhere, because it
limits only the money on top of the preference.

## Phase 1: payout rules

1. Later investors are paid what they are owed first, up to the whole exit.
2. The investor picks whichever pays more:
   - Keep the preference: investment x (preference + dividend x years), then
     their ownership share of what is left, up to the extra participation cap.
   - Convert: give up the preference and dividends, and take their ownership
     share of everything left after step 1.
3. Everyone else splits the rest in proportion to their shares.

Ownership is investment / (investment + pre-money), then reduced by later
dilution. Later investors own the diluted part.

## Assumptions

- A1: Dividends are simple (not compounded), paid only at exit, and lost if the
  investor converts.
- A2: The cap limits only the extra money on top of the preference.
  vc-deal-engine caps the total payout instead.
- A3: Money owed to later investors works like a loan. It is separate from their
  ownership and never converts.
- A4: "Founders" means every other shareholder, including employees and earlier
  investors.
- A5: Every deal uses the same exits, so deal terms and the amount raised never
  change how well the company does.
- A6: A dollar in year 10 counts the same as a dollar today.
- A7: Exits follow the "normal" scenario from vc-deal-engine. That data already
  includes some real dilution, so our dilution input partly double-counts it.
- A8: There are no taxes, fees or option pool.

A5, A6 and A7 are listed in the README as the main limitations.

## Phase 1: exits

Use 10,000 evenly spaced points from the exit distribution, not random ones.

## Phase 2: hidden twins

Two different deals are hidden twins if they always pay the same. That happens
when they match on all five of these:

- ownership before dilution
- dollars owed under the preference, including dividends
- extra participation cap in dollars
- later dilution
- money owed to later investors first

(The first version of this rule covered only deals with a 0% dividend. It was
too narrow and was replaced before any data was made.) Keep hidden twins in the
same set.

## Phase 2: random deals

500,000 different deals, every combination equally likely, with a fixed seed.
Split into exactly 400,000 training, 50,000 validation and 50,000 test deals.
The test set is saved in its own file and not used until Phase 5. Data files stay
out of Git, because the seed can recreate them.

## Phase 2: typical deals

- Also create 2,000 typical deals for validation and 2,000 for testing, using
  the same 10 settings per input. Phase 1 settings stay as they are.
- Call this mix "typical 2024-25 seed deals".
- Repeats are allowed inside a typical set, so common deals count more. Real
  seed deals are too alike for 4,000 different ones.
- No typical deal or its hidden twin may appear in the training set, the random
  validation and test sets, or the other typical set. If there is a clash,
  replace the random deal, not the typical one.
- After building, compare each typical set with the targets below. If any setting
  is off by more than 3 percentage points, stop and say so.
- Show how many truly different deals each typical set has (hidden twins count
  once), and what share the 10 most common ones make up.
- The typical test set is saved separately and not used until Phase 5.

### Target percentages

| Input | Percentages |
|---|---|
| Investment ($M) | 0.75: 0.1, 1: 0.9, 1.5: 7.7, 2: 14.3, 2.5: 16.6, 3: 16.0, 3.5: 11.8, 4: 12.7, 5: 19.9 (0.5 is almost 0) |
| Pre-money ($M) | 5: 0.4, 6: 1.0, 7: 2.1, 8: 4.4, 10: 11.3, 12: 19.0, 15: 26.6, 20: 20.0, 25: 8.7, 30: 6.4 |
| Preference | 1x: 98, 1.5x: 1, 2x: 1 |
| Extra participation cap | none: 95, 1x: 0.5, 2x: 1.5, no limit: 3 |
| Dividend | 0%: 96, 6%: 1, 8%: 3 |
| Years to exit | 1: 4.8, 2: 12.7, 3: 15.0, 4: 13.7, 5: 11.4, 6: 9.0, 7: 7.1, 8: 5.5, 9: 4.2, 10 or more: 16.5 |
| Later dilution | 0%: 52, 5%: 5, 10%: 10, 15%: 6, 20%: 15, 30%: 6, 40%: 4, 50%: 2 |
| Owed first | If there is a later round, 29% of deals owe an amount that depends on dilution: 5%: $1M, 10%: $2M, 15%: $3M, 20%: $10M, 30%: $30M, 40% and 50%: $50M. All other deals owe $0. |

Investment and pre-money are bell curves on a log scale, centered on $3M and
$15M. Only deals where the investor owns 8% to 30% are kept.

### What is data and what is our assumption

| Input | Data | Our assumption |
|---|---|---|
| Investment, pre-money | Median pre-money $13.0M (2024) and $15.5M (2025), median raise $2.0M and $2.3M [1]; 2024 seed medians $17.0M and $4.3M [2] | The spread around the medians; the 8-30% ownership rule |
| Preference | Above 1x: 0% of first rounds in 2021-25 [1]; 2.5% of deals at all stages were not 1x [3] | The split between 1.5x and 2x |
| Extra participation cap | Participation in 2-9% of first rounds [1] and 7% of all rounds, 3% capped and 4% not [2]; published 3x caps include the preference [5] | The split between 1x and 2x |
| Dividend | 0-14% of first rounds [1], 4% [2], 3.1% [3]; 8% is the most common rate (Canada) [4] | The split between 6% and 8% |
| Years to exit | Median time to acquisition 4.8 years since 2017 [1]; long tail [6] | The exact curve |
| Later dilution | About 27% of seed companies raise a Series A and 11.5% reach a Series B [7] | The 52% with no later round, and the dilution per round. These come from search excerpts of Carta and CB Insights pages that could not be opened. |
| Owed first | Later investors are paid first in 29% of Series B and later deals (2020-24 average) [2] | Using 29% for earlier rounds too; the dollar amounts |

### Sources

1. WilmerHale 2026 Venture Capital Report:
   https://www.wilmerhale.com/-/media/files/shared_content/editorial/publications/documents/2026-wilmerhale-vc-report.pdf
2. Wilson Sonsini Entrepreneurs Report, full-year 2024:
   https://www.wsgr.com/a/web/iZwvLxct3Zo9BCZPab7oru/entrepreneurs-report-q4-2024.pdf
3. Cooley, Q3 2026 data: https://www.cooleygo.com/data/
4. Osler 2024 Deal Points Report (Canada):
   https://www.osler.com/en/insights/reports/2024-deal-points-report-venture-capital-financings/financing-terms-intelligence/
5. Fenwick glossary of terms, 2012:
   https://www.fenwick.com/insights/publications/explanation-of-certain-terms-used-in-venture-financing-terms-survey
6. Hathaway, Time to Exit, 2019:
   https://ian-hathaway-77uz.squarespace.com/blog/2019/1/9/time-to-exit
7. Tunguz, 917 companies, 2014: https://www.tomtunguz.com/followon-patterns/index.md

## Phase 3: models and training (approved 2026-12-25)

- All models use the same 80 on/off inputs and predict the average investor and
  founder payouts. Later investors get the rest of the average exit.
- Linear: 80 -> 2, solved exactly instead of trained.
- Small normal network: 80 -> 64 -> 64 -> 2.
- NNUE-style network: 80 -> 256 -> 32 -> 32 -> 2, one first layer (Stockfish has
  one per player) and decimal weights (Stockfish uses whole numbers).
- 100 epochs, batches of 2,048, and three runs of each network from different
  random starts. Report all three runs.
- The best version has the lowest average error in dollars on random validation
  deals, averaged over investor and founders.
- "Clearly worse" means a typical error more than 1.5 times the random error.
  Check investor and founders separately, and both ways of counting typical
  deals. This limit was set before seeing any results.

## Phase 3: validation scores

Report validation error separately for random and typical deals. Report typical
deals two ways: counting repeats, and counting each truly different deal once. If
typical deals are clearly worse, stop and suggest adding more of them to the
training data. Don't add any without approval.

## Phase 4: fast updates (approved 2026-12-25)

- Keep the trained network as it is. The later layers do most of the work, so
  fast updates make a whole estimate only a little faster. Don't redesign the
  network to improve that number.
- Use NumPy, because it is faster than PyTorch for one deal at a time.
- When one term changes, subtract its old row from the first layer's running
  total and add its new row.
- Recalculate the total from scratch after every 1,000 changes, so rounding
  errors can't keep building up.
- "Tiny rounding differences" means within $10. This limit was picked after
  measuring the differences in a scratch check.

## Phase 5: test scores

Report random and typical test results separately. Never blend them into one
number. Report typical deals both ways, as in Phase 3.

## Phase 5: best single-term change

The change that raises the investor's average payout most. Only pre-money,
preference, extra participation cap and dividend can change, by one setting in
the investor's favor (pre-money down, the others up). Everything else stays
fixed. Ties count as correct.

## Phase 5: measuring rules (approved 2026-12-25, before opening the test sets)

1. The main results use the runs already chosen by validation: linear, small run 2
   and NNUE-style run 1. The other four runs go in a separate table to show luck.
   The choice does not change afterwards.
2. Average error is in dollars, for investor and founders separately.
3. The worst 1% is the average of the largest 1% of errors, for investor and
   founders separately.
4. For the best single-term change, ties within one cent count as correct. Deals
   with no possible move are left out and counted.
5. A one-line rule is the baseline for best changes: lower pre-money, or if that
   is not possible, raise the preference, then the cap, then the dividend. Also
   report the score on hard deals only (where the one-line rule is wrong), and how
   many dollars of average payout the investor gives up through wrong picks.
6. Random and typical results stay separate. Typical results are shown counting
   repeats, and counting each truly different deal once.
7. Report how many changed deals were in the training set.
8. Speed: every method runs on the same CPU core, taking turns. Report the middle
   of several runs, for one deal at a time, for many at once, and for scoring the
   possible changes to a deal.
9. Check everything on validation deals first. Then open the test sets once and
   report the results whatever they show.

## Website (approved 2026-12-25)

A one-page site in `docs/` that runs in the browser. People change a deal and
compare the network with the exact answer.

- It shows the average payouts, the network's error, the best single-term change
  (network and exact), one row being swapped in the running total, and the Phase 5
  results and limitations.
- It uses the network chosen in Phase 3. Nothing is retrained.
- The numbers on the page come from the saved results files.
- Checks: within $10 of the Python network and within one cent of the Python
  simulator on 1,000 random deals, plus the hand-worked examples.
- Build it on this laptop only. Putting it online is a separate decision.

### Site changes (approved 2026-12-25)

- The user's own sentence goes first under the title.
- A wrong pick shows the miss in dollars and as a percent of the investor's exact
  average payout before any change. The typical miss is the median of the wrong
  picks only, from the 50,000 random test deals, and has its own results file.
- Link to VC Deal Engine. Add this project's GitHub link only once the repository
  is public.
- On phones, setting buttons go in two rows of five and each model's results become
  a block, so nothing runs past the edge.

## Publishing (approved 2026-12-25)

Make the repository public, including this file, and host `docs/` on GitHub Pages.
Then link this site to its repository, and link to it from the VC Deal Engine site.
