# Simulation Walkthrough: Repeated Coordination Game

This walkthrough documents the Python simulation of the Repeated Coordination Game involving 7 agents communicating via a sparse adjacency graph, using Q-learning.

## Summary of Completed Work
- Implemented the sparse adjacency graph exactly as specified by the diagram.
- Created robust Q-Learning agents for both strictly **Independent Learner** scenarios and **Joint Action Learner** scenarios.
- Handled the specialized payoff matrix logic where Type X prefers Action 1 and Type Y prefers Action 2.
- Configured $\epsilon$-greedy exploration to decay strictly over the first 80% of episodes, leaving the final 20% for pure exploitation and equilibrium observation.
- Generated comprehensive plotting code to analyze Q-values and average rewards.

## Final Theoretical Analysis

Based on the structure of the game and the sparse adjacency graph:

### The Dominant Strategy 
In this specific coordination game:
- Playing Action 1 guarantees a reward of at least 1, and up to 2 for a Type X agent.
- Playing Action 2 guarantees a reward of at least 1, and up to 2 for a Type Y agent.

Therefore, for X agents, **Action 1 is weakly dominant**. For Y agents, **Action 2 is weakly dominant**.

### The Graph's Impact on Convergence
The graph topology drastically influences the equilibrium:
- `Y1` is connected *only* to `X1`, `X3`, `X4` (all Type X).
- `Y2` is connected *only* to `X2`, `X3`, `X5` (all Type X).

Since X agents are mostly connected to other X agents (e.g. `X3` is connected to `X4`, `X5`), the network heavily incentivizes them to quickly learn and exploit their dominant strategy (Action 1). 

Once the X agents converge on playing Action 1:
- `Y1` strictly observes its neighbors playing Action 1. 
- If `Y1` plays Action 1 against a neighbor playing Action 1, it gets a reward of 1 (a Type Y gets 1 for a (1,1) coordination).
- If `Y1` plays Action 2 against a neighbor playing Action 1, it gets a reward of 1 (a Type Y gets 1 for a (2,1) coordination).

> [!NOTE]
> Because Type Y agents are entirely completely surrounded by Type X agents, **Type Y agents become completely indifferent to their action choices once Type X agents converge.** The Q-values for Action 1 and Action 2 for agents like `Y1` and `Y2` will eventually become identical in the simulation.  

### Independent vs Joint Action Learners
- **Independent Learners (IL)**: Update their Q-values based on the total accumulated rewards without tracking their neighbors. They are prone to initial instability but will still easily find the above equilibrium because the X-agents dominate the graph.
- **Joint Action Learners (JAL)**: Maintain empirical probabilities of their neighbors' joint actions. Because they track the expected value based on the empirical joint distribution, they converge to the equilibrium much smoother and faster. Their Q-values (Expected Values) will stabilize rapidly once the X agents commit to Action 1.

## Final Results & Plot Outputs

The python script (`main.py`) successfully handles calculating the Q-values across 5000 episodes and saving the results. 

Running the script generates the following two artifacts in the `plots/` directory relative to the script:
1. `q_values.png`: Three sets of graphs displaying the Q-Values for Y1, X1, X3 for both IL and JAL.
    - You will observe X1 and X3 rapidly increasing the Q-value of Action 1.
    - You will observe Y1's Q-values for both Action 1 and Action 2 converging to the *same value* (due to indifference).
2. `average_rewards.png`: Smoothing Moving Average line charts visualizing the average reward for Type X agents vs Type Y agents per episode.
    - Because Type X agents successfully coordinate on their preferred action (1,1), their average reward will approach 2.0.
    - Because Type Y agents are stuck coordinating with X agents on (1,1) or miscoordinating on (2,1), their average reward will safely bottom out and approach exactly 1.0.
