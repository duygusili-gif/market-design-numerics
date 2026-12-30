# Market design numerics

Short Python scripts that recompute numerical results from two of my papers, one on kidney exchange between hospitals and one on delivery markets. Each script runs on its own with NumPy and prints the numbers it reproduces, so a reader can check most of them in a minute or two.

## What is here

| Script | What it does | Runs in |
|---|---|---|
| `kidney_exchange/single_hospital.py` | Value iteration for one hospital under three sets of restrictions on when patient-donor pairs may be matched. Reproduces the single-hospital values in the online appendix of the paper. | 1 to 2 minutes |
| `kidney_exchange/two_hospital.py` | Value iteration for the two-hospital model with a cost `c` per cross-hospital exchange. Reproduces the welfare gain over autarky for six values of `c`, the number of states at which a cross-hospital exchange is strictly optimal, and the share of states at which a cross-hospital three-way exchange is optimal. | 1 to 3 minutes |
| `kidney_exchange/two_hospital_holding.py` | A variant that is not in the paper: an arriving over-demanded pair may be held and matched later. Compares values and policies with the model of the paper. | 10 to 25 minutes per call |
| `kidney_exchange/fig_active_range.py` | Draws the figure below from the counts reported in the paper. | seconds |
| `delivery_game/potential_example.py` | Enumerates the 32 assignments of five customers to two providers and prints the equilibria. In this instance the equilibrium that maximizes the potential is neither the one with the highest aggregate utility nor the one with the lowest total payment. | instant |

![Grid states with a strictly optimal inter-hospital exchange, by coordination cost](kidney_exchange/fig_active_range.png)

## How to run

```
pip install -r requirements.txt

python3 kidney_exchange/single_hospital.py          # baseline calibration
python3 kidney_exchange/single_hospital.py uk       # UK registry calibration
python3 kidney_exchange/two_hospital.py
python3 kidney_exchange/two_hospital_holding.py 0.1 # cost c = 0.1
python3 kidney_exchange/fig_active_range.py
python3 delivery_game/potential_example.py
```

Tested with Python 3.13, NumPy 2.5 and Matplotlib 3.11. Matplotlib is needed only for the figure.

## What the output should show

`two_hospital.py` prints, among other lines:

```
c=0.0: gain over autarky 2.1238 = 0.343% of incremental autarky value, 0.184% of total autarky value
c=0.1: gain over autarky 1.7554 = 0.284% of incremental autarky value, 0.152% of total autarky value
c=1.0: gain over autarky 0.0000 = 0.000% of incremental autarky value, 0.000% of total autarky value
c=0.0: trigger states in window |x|<=45: 5748
c=0.1: trigger states in window |x|<=45: 3980
c=1.0: trigger states in window |x|<=45: 114
```

These are the welfare gains of cooperation (0.18 percent at `c = 0`, 0.15 percent at `c = 0.1`, zero at `c = 1`) and the trigger-state counts reported in the paper. `single_hospital.py` prints a cost of immediate clearing of 1.118 at a discount factor of 0.999 per event and of 0.844 at the own-clock discount factor of 0.9980.

## The models in brief

**Kidney exchange.** Two hospitals receive incompatible patient-donor pairs over time. An arriving over-demanded pair yields a two-way exchange, or a three-way exchange together with a stored reciprocal pair; two reciprocal pairs of opposite types form a two-way exchange. An exchange that uses a stored reciprocal pair can take that pair from the same hospital or from the other one, and an exchange across hospitals costs `c` in transplant-equivalent units. The state is each hospital's net stock of reciprocal pairs. The scripts compute the optimal policy by value iteration on a truncated grid with a discount factor of 0.999 per event. The event probabilities follow the calibration of the paper, which is taken from the literature; the option `uk` uses the UK registry calibration of the paper instead.

**Delivery market.** Customer `i` served by provider `j` receives `v[i][j] - p_j(m_j)`, where `m_j` is the number of customers of the provider and the tariff `p_j(m) = min(beta, beta_j / sqrt(m))` falls with volume. The game has an exact potential, and an assignment is an equilibrium when no customer gains by switching provider at the tariff she would pay after the switch.

## Papers

- *Dynamic Multi-Hospital Kidney Exchange: Coordination Costs, Complementarities, and Threshold Policies*, with Ömer Faruk Şahin and Özgür Yılmaz. [SSRN](https://ssrn.com/abstract=6941880)
- *Equilibrium Selection in Last-Mile Delivery Markets: Centralized Customer–Provider Assignment under Economies of Scale*, with Ali Nalbant and Barış Yıldız. [SSRN](https://ssrn.com/abstract=7412797)

## About this code

The models, assumptions and calibration come from the papers. The scripts were written in November and December 2026 with an AI coding assistant (Claude), from the models in the papers, as independent checks of the reported numbers. They are not the replication packages of the papers. Section, table and assumption numbers in the comments refer to the October 2026 version of the kidney exchange paper.

Two numerical notes. The value functions are computed on truncated grids, and a reciprocal pair that arrives at a full grid is lost. In `single_hospital.py` the unrestricted planner uses a smaller grid than the other two, so differences between planners below 0.001 are within truncation error; this is the case under the UK calibration, where the three planners coincide.

## Contact

Duygu Sili, [duygusili.netlify.app](https://duygusili.netlify.app)
