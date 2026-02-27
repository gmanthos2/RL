import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import itertools

# Actions
ACTION_1 = 0
ACTION_2 = 1

# Hyperparameters
TOTAL_EPISODES = 5000
GAMMA = 0.95
ALPHA = 0.1
# Epsilon decreases from 1.0 to 0.0 over 80% of episodes (4000 episodes)
DECREASE_STEPS = 100 # 1.0 / 0.01 = 100
EPISODES_PER_DECREASE = int((0.8 * TOTAL_EPISODES) / DECREASE_STEPS) # 40

# Graph Topology Definition
# X1 .. X5, Y1, Y2
AGENTS = ['X1', 'X2', 'X3', 'X4', 'X5', 'Y1', 'Y2']
TYPES = {
    'X1': 'X', 
    'X2': 'X', 
    'X3': 'X', 
    'X4': 'X', 
    'X5': 'X',
    'Y1': 'Y', 
    'Y2': 'Y'
}
ADJACENCY = {
    'X1': ['Y1'],
    'X2': ['Y2'],
    'X3': ['Y1', 'Y2', 'X4', 'X5'],
    'X4': ['Y1', 'X3'],
    'X5': ['Y2', 'X3'],
    'Y1': ['X1', 'X3', 'X4'],
    'Y2': ['X2', 'X3', 'X5']
}

def get_pairwise_reward(action_self, action_neighbor, type_self):
    """
    Returns the reward for the agent given its action, its neighbor's action, and its type.
    Type X prefers Action 1. Type Y prefers Action 2.
    """
    if action_self != action_neighbor:
        return 1.0
    if action_self == ACTION_1:
        return 2.0 if type_self == 'X' else 1.0
    if action_self == ACTION_2:
        return 2.0 if type_self == 'Y' else 1.0
    return 0.0

class IndependentLearner:
    def __init__(self, name, agent_type, num_actions=2):
        self.name = name
        self.type = agent_type
        self.num_actions = num_actions
        self.q_values = np.zeros(num_actions)
        
    def choose_action(self, epsilon):
        if np.random.rand() < epsilon:
            return np.random.randint(self.num_actions)
        else:
            return np.argmax(self.q_values)
            
    def update(self, action, reward, next_state=None):
        # Stateless Q-learning: Q(a) <- (1 - alpha) * Q(a) + alpha * (reward + gamma * max Q(a'))
        max_q = np.max(self.q_values)
        self.q_values[action] = (1 - ALPHA) * self.q_values[action] + ALPHA * (reward + GAMMA * max_q)
        
    def get_expected_q_values(self):
        return self.q_values.copy()

class JointActionLearner:
    def __init__(self, name, agent_type, neighbors, num_actions=2):
        self.name = name
        self.type = agent_type
        self.num_actions = num_actions
        self.neighbors = neighbors
        
        # Joint action space of neighbors is 2^(num_neighbors)
        num_neighbors = len(neighbors)
        self.neighbor_joint_actions = list(itertools.product([ACTION_1, ACTION_2], repeat=num_neighbors))
        self.neighbor_action_to_idx = {
            joint_action: idx for idx, joint_action in enumerate(self.neighbor_joint_actions)
        }
        
        # Q(a, a_N) where a_N is the joint action of neighbors
        self.q_values = np.zeros((self.num_actions, len(self.neighbor_joint_actions)))
        
        # C(a_N) is empirical count of neighbor joint actions
        self.counts = np.ones(len(self.neighbor_joint_actions))  # Laplace smoothing to avoid division by zero early on
        
    def get_expected_q_values(self):
        # EV(a) = sum_{a_N} P(a_N) * Q(a, a_N)
        probabilities = self.counts / np.sum(self.counts)
        ev = np.zeros(self.num_actions)
        for a in range(self.num_actions):
            ev[a] = np.sum(probabilities * self.q_values[a, :])
        return ev
        
    def choose_action(self, epsilon):
        if np.random.rand() < epsilon:
            return np.random.randint(self.num_actions)
        else:
            return np.argmax(self.get_expected_q_values())
            
    def update(self, action, reward, neighbor_joint_action):
        joint_idx = self.neighbor_action_to_idx[neighbor_joint_action]
        
        # Update empirical counts
        self.counts[joint_idx] += 1
        
        # Q(a, a_N) <- (1-alpha)*Q(a, a_N) + alpha*(reward + gamma * max_a' EV(a'))
        evs = self.get_expected_q_values()
        max_ev = np.max(evs)
        self.q_values[action, joint_idx] = (1 - ALPHA) * self.q_values[action, joint_idx] + ALPHA * (reward + GAMMA * max_ev)

def run_simulation(learner_type='IL'):
    # Initialize agents
    agents = {}
    for name in AGENTS:
        if learner_type == 'IL':
            agents[name] = IndependentLearner(name, TYPES[name])
        else:
            agents[name] = JointActionLearner(name, TYPES[name], ADJACENCY[name])
            
    # Data collection
    # We want Q-values for Y1, X1, X3
    q_data_y1 = []
    q_data_x1 = []
    q_data_x3 = []
    
    # We want average rewards per type per episode
    reward_data_x = []
    reward_data_y = []
    
    epsilon = 1.0
    
    for episode in range(TOTAL_EPISODES):
        actions = {}
        # Choose actions
        for name, agent in agents.items():
            actions[name] = agent.choose_action(epsilon)
            
        # Calculate rewards and update
        episode_rewards = {name: 0.0 for name in AGENTS}
        
        for name in AGENTS:
            my_action = actions[name]
            my_type = TYPES[name]
            
            # Sum up pairwise rewards from all neighbors
            total_reward = sum([get_pairwise_reward(my_action, actions[neighbor], my_type) for neighbor in ADJACENCY[name]])
            episode_rewards[name] = total_reward
            
            if learner_type == 'IL':
                agents[name].update(my_action, total_reward)
            else:
                neighbor_joint_action = tuple([actions[n] for n in agents[name].neighbors])
                agents[name].update(my_action, total_reward, neighbor_joint_action)
                
        # Decrease epsilon
        if episode > 0 and episode % EPISODES_PER_DECREASE == 0 and epsilon > 0.01:
            epsilon -= 0.01
            
        # Collect Data
        q_data_y1.append(agents['Y1'].get_expected_q_values())
        q_data_x1.append(agents['X1'].get_expected_q_values())
        q_data_x3.append(agents['X3'].get_expected_q_values())
        
        r_x = np.mean([episode_rewards[name] for name in AGENTS if TYPES[name] == 'X'])
        r_y = np.mean([episode_rewards[name] for name in AGENTS if TYPES[name] == 'Y'])
        reward_data_x.append(r_x)
        reward_data_y.append(r_y)
        
    return {
        'q_y1': np.array(q_data_y1),
        'q_x1': np.array(q_data_x1),
        'q_x3': np.array(q_data_x3),
        'reward_x': np.array(reward_data_x),
        'reward_y': np.array(reward_data_y),
        'agents': agents
    }

def plot_results(data_il, data_jal):
    # Setup plot directory if needed
    os.makedirs('plots', exist_ok=True)
    
    # Plot Q-values for Y1, X1, X3 over episodes
    fig, axes = plt.subplots(3, 2, figsize=(15, 12))
    agents_to_plot = [('Y1', 'q_y1'), ('X1', 'q_x1'), ('X3', 'q_x3')]
    
    for row, (name, key) in enumerate(agents_to_plot):
        # IL Plot
        axes[row, 0].plot(data_il[key][:, 0], label='Action 1 (Prefers X)', alpha=0.8)
        axes[row, 0].plot(data_il[key][:, 1], label='Action 2 (Prefers Y)', alpha=0.8)
        axes[row, 0].set_title(f'IL: {name} Q-values')
        axes[row, 0].set_xlabel('Episode')
        axes[row, 0].set_ylabel('Q-value')
        axes[row, 0].legend()
        
        # JAL Plot
        axes[row, 1].plot(data_jal[key][:, 0], label='Action 1 (Prefers X)', alpha=0.8)
        axes[row, 1].plot(data_jal[key][:, 1], label='Action 2 (Prefers Y)', alpha=0.8)
        axes[row, 1].set_title(f'JAL: {name} Expected Q-values')
        axes[row, 1].set_xlabel('Episode')
        axes[row, 1].set_ylabel('Expected Q-value')
        axes[row, 1].legend()
        
    plt.tight_layout()
    plt.savefig('plots/q_values.png')
    plt.close()
    
    # Plot Average Rewards
    fig, axes = plt.subplots(2, 1, figsize=(10, 10))
    window = 50 # Plot moving average to smooth
    
    def moving_avg(x, w):
        return np.convolve(x, np.ones(w), 'valid') / w
        
    # IL Rewards
    axes[0].plot(moving_avg(data_il['reward_x'], window), label='Type X Avg Reward', alpha=0.8)
    axes[0].plot(moving_avg(data_il['reward_y'], window), label='Type Y Avg Reward', alpha=0.8)
    axes[0].set_title(f'Independent Learners: Average Reward per Episode (MA={window})')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].legend()
    
    # JAL Rewards
    axes[1].plot(moving_avg(data_jal['reward_x'], window), label='Type X Avg Reward', alpha=0.8)
    axes[1].plot(moving_avg(data_jal['reward_y'], window), label='Type Y Avg Reward', alpha=0.8)
    axes[1].set_title(f'Joint Action Learners: Average Reward per Episode (MA={window})')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Reward')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('plots/average_rewards.png')
    plt.close()

if __name__ == '__main__':
    print('Running strictly independent learners...')
    res_il = run_simulation('IL')
    print('Running joint action learners...')
    res_jal = run_simulation('JAL')
    print('Generating plots...')
    plot_results(res_il, res_jal)
    print('Done. Results saved in "plots" directory.')
