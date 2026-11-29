# Reinforcement Learning for Competitive eSIM Pricing

Dynamic pricing experiments in a simulated two-provider market for 10 GB eSIM packages. The project compares Deep Q-learning and Soft Actor-Critic (SAC) against fixed and reactive competitors.

**Focus:** stochastic customer demand, sequential pricing decisions, reward design, and reproducible evaluation.

**Stack:** Python · TensorFlow/Keras · Stable Baselines · OpenAI Gym · NumPy/SciPy

## Experiment overview

| Component | Setup |
| --- | --- |
| Agents | Deep Q-learning with 91 price actions; continuous-action SAC |
| Competitors | Fixed, TwoBound, CartelTwoBound |
| Price range | 1,000–10,000 KZT |
| Default schedule | 50,000 training steps; 10,000 evaluation steps; 5 runs |

![Revenue comparison across pricing strategies](cool_comp_results/figures/revenue_comparison.png)

*Archived evaluation results. The displayed per-run plots contain run 00; the configured five-run study is not verified. Raw histories and experiment manifests are not included.*

## Quick start

Use **64-bit Python 3.7** with the pinned legacy dependencies.

```sh
python -m pip install -r requirements.txt
python test_market.py
python run_experiments.py --smoke-test --output-dir experiments/esim_smoke
```

Start with [run_experiments.py](run_experiments.py), [gym_esim.json](gym_esim.json), and [customer_model.py](customer_model.py). This is a simulation study without real-market validation.

<details>
<summary><strong>Technical details, full reproduction commands, and references</strong></summary>

## Research objectives

- Compare discrete Deep Q-learning with continuous-action SAC under the same market assumptions.
- Examine how competitor responses and reward design affect learned prices and revenue.
- Separate training behavior from frozen-policy evaluation and record reproducible experiment settings.

## Methodology and architecture

```mermaid
flowchart LR
    A[RL agent] --> B[Pricing decision]
    B --> C[Competitive market]
    P[Competing provider] -->|Opening price and response| C
    C --> D[Customer simulator]
    D --> E[Sales and revenue]
    E --> F[Reward and next state]
    F --> A
    B -->|Observed price| P
```

### Stochastic customer model

[customer_model.py](customer_model.py) draws Poisson customer arrivals at rate 100 per full period by default, with separate batches for the two half-periods. Customers are sampled from seven Kazakhstan income brackets, uniformly within each bracket. The hard-coded shares are normalized from 5.1 / 3.5 / 6.4 / 12.9 / 30.4 / 23.4 / 13.8, with boundaries 0, 40,000, 70,000, 100,000, 150,000, 300,000, 500,000, and 1,000,000 KZT by default.

Income determines price sensitivity and data valuation. Expected capped-data utility and price enter probabilistic provider choice, including a no-purchase option. Prices are supplied in KZT and converted internally using the configured KZT/EUR exchange rate. The source attributes the model to Elliott et al. (2024); its income shares refer to a supplied PDF that is absent from this repository and have not been independently verified.

### State, actions, and market sequence

The two-element observation is **[reference price, competitor price]**. Each provider's price update changes the reference price using `0.9 * old_reference + 0.1 * new_price`. It is an observation feature; the current customer choice calculation uses offered prices rather than the reference price directly.

Provider A selects a price before the first customer batch. B retains its previous price for that batch, then responds before the second batch. Revenue sums price × sales at the prices actually charged in each half-period. The environment is continuing (`done=False`); the runner defines finite training and evaluation horizons.

| Component | Implementation |
| --- | --- |
| Deep Q-learning (`ql`) | Keras/TensorFlow Q-network, epsilon-greedy training, Double Q-learning, dueling value/advantage heads, prioritized replay; 91 price actions. Configured hidden layer and each dueling branch have 128 units. |
| SAC (`sac`) | Stable Baselines 2 SAC with MLP policy, three 128-unit hidden layers and `random_exploration=0.2`; continuous action decoded as a price around the market midpoint, rounded to 0.01 KZT and clipped to bounds. |
| Scaling | Both learners normalize observations to [-0.5, 0.5]. Q-learning divides reward targets by 1,000; SAC's configured training reward scale is 1,000. Recorded revenues/rewards remain in KZT. |
| Evaluation | Greedy Q-learning and deterministic SAC predictions; no learning updates. Training/evaluation have separate customer seeds, matched across algorithms for corresponding runs. |

### Market configuration

Verified against [gym_esim.json](gym_esim.json), [gym_ql_nice.json](gym_ql_nice.json), and [gym_sac.json](gym_sac.json):

| Parameter | Default value |
| --- | --- |
| Providers | 2 |
| Data package | 10 GB |
| Minimum / maximum price | 1,000 / 10,000 KZT |
| Discrete price increment / actions | 100 KZT / 91 |
| Training / evaluation steps per run | 50,000 / 10,000 |
| Independent runs per matchup | 5 configured; not verified as completed |
| Opening prices A, B, and reference | 4,000 KZT each |
| Fixed competitor price | 4,000 KZT |
| Cartel price | 6,600 KZT |
| First-half duration / reference retention | 0.5 / 0.9 |
| Arrival rate / exchange rate | 100 per period / 501.45 KZT per EUR |
| Discount factor / base seed | 0.9 / 42 |

These are experimental assumptions, including package size, income distribution, exchange rate, and service speeds; they are not verified current market estimates.

### Competitor strategies and reward

| Strategy | Rule implemented in [strategies/](strategies/) |
| --- | --- |
| Fixed | Charges 4,000 KZT throughout both half-periods. |
| TwoBound | Undercuts A by 100 KZT; if that target is below 1,000 KZT, switches to 10,000 KZT. The environment clips the response to market bounds. |
| CartelTwoBound | Matches A when its rounded price equals the rounded 6,600 KZT cartel price; otherwise uses TwoBound. |

The default runner objective is:

```text
R = 0.7 × Revenue_A + 0.3 × (Revenue_A − Revenue_B)
  = Revenue_A − 0.3 × Revenue_B
```

It combines own revenue and the revenue lead over B. Revenue is not profit: no operating cost model is included. Use `--reward own_revenue` or `--reward revenue_lead` to isolate the component objectives, or `--revenue-weight 0.3 --competitive-weight 0.7` to emphasize competitive lead. Weights must be nonnegative and sum to one. Evaluation reports actual revenues separately from the training objective.

## Experimental evidence

[cool_comp_results/figures/](cool_comp_results/figures/) contains PNGs, but no associated configurations, raw histories, summary CSVs, or checkpoints are committed. The per-run plots show only **run 00**, and the training plot ends at **10,000 steps**, rather than the configured 50,000. Seeds, reward settings, and evaluation horizons for these images cannot be independently established from the available files. Treat them as a single displayed run per matchup, not evidence that the five-run default was completed.

![Testing revenue by algorithm and competitor](cool_comp_results/figures/revenue_comparison.png)

*Archived total testing revenue: left bar is the learner, right bar its competitor. SAC exceeds Fixed in the displayed experiment; Q-learning trails Fixed, and both learners trail the reactive competitors. Exact totals and uncertainty cannot be recovered reliably from the image alone.*

![Training revenue traces](cool_comp_results/figures/learning_convergence.png)

*Archived training revenue with a 1,000-step moving average. A rising or stable trace is not proof of convergence or generalization.*

![Evaluation price trajectories](cool_comp_results/figures/price_trajectories.png)

*Archived pricing trajectories for the six matchups. These figures have no accompanying experiment manifest and should not be assumed to match current defaults.*

Additional views: [revenue advantage](cool_comp_results/figures/revenue_advantage.png), [Q-learning versus Fixed, run 00](cool_comp_results/figures/ql_vs_fixed_revenue.png), and [SAC versus Fixed, run 00](cool_comp_results/figures/sac_vs_fixed_revenue.png). No precise performance claims or confidence intervals are asserted for this archive.

## Repository structure

| Path | Purpose |
| --- | --- |
| [customer_model.py](customer_model.py) | Income-dependent demand, purchase probabilities, and realized customer choices. |
| [environments/duopoly.py](environments/duopoly.py) | Gym market, action decoding, sequential sales, observations, and rewards. |
| [gymql/](gymql/) | Q-network, training wrapper, and prioritized replay store. |
| [strategies/](strategies/) | Fixed, TwoBound, and CartelTwoBound providers. |
| [gym_esim.json](gym_esim.json), [gym_ql_nice.json](gym_ql_nice.json), [gym_sac.json](gym_sac.json) | Market/experiment settings and algorithm presets. |
| [run_experiments.py](run_experiments.py) | Seeded training, checkpoint saving, and frozen evaluation. |
| [run_analysis.py](run_analysis.py), [plot_results.py](plot_results.py) | Evaluation summaries and publication-style figures. |
| [run_rl_duel.py](run_rl_duel.py) | Frozen Q-learning/SAC comparison in both provider positions. |
| [test_market.py](test_market.py), [simtools.py](simtools.py) | Regression tests and price/reference/configuration utilities. |
| [requirements.txt](requirements.txt) | Pinned legacy Python dependencies. |

## Installation and reproducibility

### Environment and smoke testing

Use **64-bit CPython 3.7**. The pinned stack includes TensorFlow **1.15.0**, Stable Baselines **2.10.2**, Keras **2.2.4**, Gym **0.17.3**, NumPy **1.18.5**, and SciPy **1.7.3**. It requires a separate legacy environment; modern Python/TensorFlow replacements are not drop-in compatible.

Run from the repository root:

```sh
python -m venv .venv
# Activate the environment, or use its Python executable directly.
python -m pip install -r requirements.txt
python test_market.py
python run_experiments.py --smoke-test --output-dir experiments/esim_smoke
python run_analysis.py --input-dir experiments/esim_smoke --output-dir results/esim_smoke
python plot_results.py --input-dir experiments/esim_smoke --output-dir results/esim_smoke/figures --smoothing-window 20
```

In PowerShell, replace `python` with `.\.venv\Scripts\python.exe`. The smoke test uses 160 training and 20 evaluation steps per matchup and checks that both learners update. Q-learning uses replay capacity 16 and sample size 33 to exercise a partial minibatch. TensorFlow 1.15 may emit deprecation and missing-CUDA notices on CPU machines.

### Training, evaluation, and analysis

`run_experiments.py` performs training followed by frozen evaluation and saves both histories. The commands below explicitly align its output with the analysis input:

```sh
python run_experiments.py --output-dir experiments/esim
python run_analysis.py --input-dir experiments/esim --output-dir results
python plot_results.py --input-dir experiments/esim --output-dir results/figures
```

Without `--output-dir`, the default mixed-reward runner writes to `experiments/esim_revenue_mix` (smoke: `experiments/esim_smoke_revenue_mix`), whereas analysis and plotting default to `experiments/esim`. Supply matching paths.

```sh
python run_experiments.py --algorithm ql --output-dir experiments/ql_only
python run_experiments.py --algorithm sac --competitor cartel --output-dir experiments/sac_cartel
python run_experiments.py --train-steps 5000 --eval-steps 1000 --runs 1 --output-dir experiments/esim_pilot
python run_analysis.py --input-dir experiments/esim_pilot --output-dir results/esim_pilot
python plot_results.py --input-dir experiments/esim_pilot --output-dir results/esim_pilot/figures
```

Choose `--competitor fixed`, `twobound`, or `cartel`; omitting it runs all configured competitors. Use `--config` for a different market configuration. The runner merges algorithm presets with shared model settings. Its configured Q-learning replay capacity is 16,384; shortened runs at or below that horizon use half the training horizon (minimum one). Effective settings are recorded.

Repeating a command with the same directory/settings skips completed runs and restarts incomplete ones from the beginning; it does not resume training from a partial checkpoint. Changed settings require a new output directory.

### Generated artifacts and checkpoint loading

Generated directories are excluded by `.gitignore`; a fresh clone must create them.

```text
experiments/esim/
  {ql,sac}_vs_{fixed,twobound,cartel}/
    run_NN/
      conf.json
      train_history.jsonl
      eval_history.jsonl
      trained_model.weights.h5  # Q-learning
      trained_model.zip         # SAC
results/
  individual_runs.csv
  evaluation_summary.csv
  figures/
```

The runner seeds Python, NumPy, and TensorFlow. `conf.json` records actual settings, model/customer seeds, and completion status. JSONL histories stream one record per step: prices, sales, non-purchases, arrivals, unscaled revenues/rewards, reference price, and half-period accounting.

For Q-learning, construct `gymql.strategy.QLModel` with a discrete market and the recorded model settings, then call `load_weights(path)`. SAC uses `stable_baselines.SAC.load(path)`; normalize observations as in the runner before inference. [run_rl_duel.py](run_rl_duel.py) supplies concrete loading examples.

Analysis uses completed evaluation histories and reports means, sample standard deviations, medians, Student's t 95% confidence intervals, win rates, and matched SAC-minus-Q-learning differences within each competitor strategy. Fewer than two observations leave uncertainty estimates blank. A-minus-B revenue measures performance against the opponent; improvement over A's own fixed-price policy would require a separate fixed-versus-fixed baseline.

Plotting produces 300 DPI revenue comparisons, advantage, cumulative revenue, price trajectories, moving training revenue, revenue boxplots, and market share. Across-run bands/error bars represent one sample standard deviation when available. Options include `--price-start`, `--price-steps`, and `--smoothing-window`; missing matchups are skipped.

### Frozen Q-learning versus SAC duel

The duel performs **no learning** and evaluates both seating orders, since A and B reprice at different times. It requires completed checkpoints with matched evaluation seeds and **0.3 own-revenue / 0.7 competitive** weights; the script currently rejects other Q-learning reward weights.

```sh
python run_experiments.py --competitor fixed --revenue-weight 0.3 --competitive-weight 0.7 --runs 1 --output-dir experiments/revenue_30_own_70_comp_50k_10k_one_seed
python run_rl_duel.py --steps 10000 --output-dir experiments/ql_sac_duel_30_own_70_10k
```

The first command generates the checkpoints expected by the duel's default paths. Alternatively, pass `--ql-run` and `--sac-run` pointing to compatible completed run directories. Outputs include `duel_config.json`, per-orientation `conf.json` and `eval_history.jsonl`, and `duel_summary.csv` with revenue, reward, customer counts, and winner. This one-run example is not a repeated-seed statistical evaluation.

## Limitations, attribution, and license

- Demand, income shares, exchange rate, speeds, and competitor rules are assumptions; there is no real-market calibration or commercial validation. The state omits many real customer and market factors.
- The archive lacks raw data and manifests needed to reproduce its exact figures. Current defaults and executable analysis capabilities should be distinguished from experiments actually evidenced.
- The source attributes customer modeling to **Elliott et al. (2024)**, but supplies no complete bibliographic reference or cited PDF. That attribution is retained; a precise paper identification remains unresolved.
- Prioritized replay retains code attribution to [Morvan Zhou's Dueling DQN/Prioritized Replay implementation](https://github.com/MorvanZhou/Reinforcement-learning-with-tensorflow/blob/master/experiments/Solve_LunarLander/DuelingDQNPrioritizedReplay.py) and [Jaromír Janisch’s AI-blog implementation](https://github.com/jaromiru/AI-blog/blob/master/Seaquest-DDQN-PER.py) (cited as `jaara/AI-blog` in the source) in [gymql/store.py](gymql/store.py). SAC uses [Stable Baselines](https://github.com/hill-a/stable-baselines).
- No top-level license file is present. Existing source attribution does not establish a blanket reuse license; verify upstream and repository permissions before redistribution.

</details>
