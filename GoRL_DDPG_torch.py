
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal
import collections
import random

class Trajectory:
    ''' 用来记录一条完整轨迹 '''
    def __init__(self):
        self.length = 0
        self.state_memory = []
        self.action_memory = []
        self.reward_memory = []
        self.new_state_memory = []
        self.terminal_memory = []

    def store_step(self, state, action, reward, new_state, done):

        self.state_memory.append(state)
        self.action_memory.append(action)
        self.reward_memory.append(reward)
        self.new_state_memory.append(new_state)
        self.terminal_memory.append(done)
        self.length += 1


class ReplayBuffer_Trajectory:
    def __init__(self, capacity): 



        self.buffer = collections.deque(maxlen=capacity)

    def add_trajectory(self, trajectory):
        self.buffer.append(trajectory)

    def size(self):
        return len(self.buffer)

    def sample(self, batch_size, use_HER=True, HER_ratio=0.8):

        batch = dict(states=[],
                    actions=[],
                    rewards=[],
                    next_states=[],
                    dones=[])
        for _ in range(batch_size):


            traj = random.sample(self.buffer, 1)[0] 
            step_state = np.random.randint(traj.length) 
            state = traj.state_memory[step_state]
            action = traj.action_memory[step_state]
            reward = traj.reward_memory[step_state]
            next_state = traj.new_state_memory[step_state]
            done = traj.terminal_memory[step_state]


            if use_HER and np.random.uniform() <= HER_ratio:


                if step_state + 1 < traj.length:
                    step_goal = np.random.randint(step_state + 1, traj.length) 
                    goal = traj.state_memory[step_goal][:40].max() 
                    goal = goal * 10 + 340 - 340
                    goal = np.array([goal])
                else:
                    goal = traj.new_state_memory[step_state][:40].max()
                    goal = goal * 10 + 340 - 340
                    goal = np.array([goal])



                tmax_nor = next_state[0:40].max()
                tmax = tmax_nor * 10 + 340

                if tmax >= (goal[0] + 340):
                    reward = (goal[0] + 340) - tmax
                else:
                    reward = tmax - (goal[0] + 340)


                state = np.hstack((state[:80], goal))
                next_state = np.hstack((next_state[:80], goal))

            batch['states'].append(state)
            batch['actions'].append(action)
            batch['rewards'].append(reward)
            batch['next_states'].append(next_state)
            batch['dones'].append(done)

        states = np.array(batch['states'])
        actions = np.array(batch['actions'])
        rewards = np.array(batch['rewards'])
        states_ = np.array(batch['next_states'])
        dones = np.array(batch['dones'])

        return states, actions, rewards, states_, dones

class PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound  

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc3(x)) * self.action_bound


class QValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(QValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, a):
        cat = torch.cat([x, a], dim=1) 
        x = F.relu(self.fc1(cat))
        x = F.relu(self.fc2(x))
        return self.fc_out(x)

class DDPG:
    ''' DDPG算法 '''
    def __init__(self, 
                 state_dim, 
                 hidden_dim, 
                 action_dim, 
                 action_bound, 
                 sigma, 
                 actor_lr, 
                 critic_lr, 
                 tau, 
                 gamma,
                 max_size, 
                 batch_size,
                 warm_up,
                 device):

        self.actor = PolicyNet(state_dim, hidden_dim, action_dim, action_bound).to(device)
        self.critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.target_actor = PolicyNet(state_dim, hidden_dim, action_dim, action_bound).to(device)
        self.target_critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)

        self.target_critic.load_state_dict(self.critic.state_dict())
        self.target_actor.load_state_dict(self.actor.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.gamma = gamma
        self.sigma = sigma  
        self.tau = tau  
        self.warm_up = warm_up

        self.memory = ReplayBuffer_Trajectory(max_size) 
        self.batch_size = batch_size 
        self.device = device
        self.action_bound = action_bound
        self.action_dim = action_dim
        self.state_dim = state_dim 

    def choose_action(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device) 

        state = state.view(-1,self.state_dim) 





        action = self.actor(state).cpu().data.numpy().flatten()
        action = action + self.sigma * np.random.randn(self.action_dim) 

        action_bound = np.array(self.action_bound) 
        action = np.clip(action, -action_bound, action_bound)

        return action 

    def remember(self, trajectory): 
        self.memory.add_trajectory(trajectory) 

    def soft_update(self, net, target_net):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)

    def learn(self):

        if self.memory.size() < self.warm_up: 
            return

        states, actions, rewards, new_states, dones = self.memory.sample(self.batch_size)   


        states = torch.tensor(states, dtype=torch.float).view(-1,self.state_dim).to(self.device) 
        actions = torch.tensor(actions, dtype=torch.float).view(-1, self.action_dim).to(self.device) 
        rewards = torch.tensor(rewards, dtype=torch.float).view(-1, 1).to(self.device) 
        states_ = torch.tensor(new_states, dtype=torch.float).view(-1,self.state_dim).to(self.device) 
        dones = torch.tensor(dones, dtype=torch.float).view(-1, 1).to(self.device) 




        with torch.no_grad(): 
            next_q_values = self.target_critic(states_, self.target_actor(states_))
            q_targets = rewards + self.gamma * next_q_values * (1 - dones)

        critic_loss = torch.mean(F.mse_loss(self.critic(states, actions), q_targets))
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = -torch.mean(self.critic(states, self.actor(states)))
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.soft_update(self.actor, self.target_actor)  
        self.soft_update(self.critic, self.target_critic)  


    def save_models(self):
        print( '... saving models ...' )
        torch.save(self.actor.state_dict(), r'.\actor_DDPG.h5')
        torch.save(self.critic.state_dict(), r'.\critic_DDPG.h5')
        torch.save(self.target_actor.state_dict(), r'.\target_actor_DDPG.h5')
        torch.save(self.target_critic.state_dict(), r'.\target_critic_DDPG.h5')

    def load_models(self):
        print('... loading models ...' )
        self.actor.load_state_dict(torch.load(r'.\actor_DDPG.h5'))
        self.critic.load_state_dict(torch.load(r'.\critic_DDPG.h5'))
        self.target_actor.load_state_dict(torch.load(r'.\target_actor_DDPG.h5'))
        self.target_critic.load_state_dict(torch.load(r'.\target_critic_DDPG.h5'))


    def save_temp_models(self):
        print( '... saving temp models ...' )
        torch.save(self.actor.state_dict(), r'.\actor_DDPG_temp.h5')
        torch.save(self.critic.state_dict(), r'.\critic_DDPG_temp.h5')
        torch.save(self.target_actor.state_dict(), r'.\target_actor_DDPG_temp.h5')
        torch.save(self.target_critic.state_dict(), r'.\target_critic_DDPG_temp.h5')

    def load_temp_models(self):
        print('... loading temp models ...' )
        self.actor.load_state_dict(torch.load(r'.\actor_DDPG_temp.h5'))
        self.critic.load_state_dict(torch.load(r'.\critic_DDPG_temp.h5'))
        self.target_actor.load_state_dict(torch.load(r'.\target_actor_DDPG_temp.h5'))
        self.target_critic.load_state_dict(torch.load(r'.\target_critic_DDPG_temp.h5'))


    def save_best_models(self, index):
        print( '... saving best models ...' )
        torch.save(self.actor.state_dict(), '.\\{}\\actor_DDPG_best.h5'.format(index))
        torch.save(self.critic.state_dict(), '.\\{}\\critic_DDPG_best.h5'.format(index))
        torch.save(self.target_actor.state_dict(), '.\\{}\\target_actor_DDPG_best.h5'.format(index))
        torch.save(self.target_critic.state_dict(), '.\\{}\\target_critic_DDPG_best.h5'.format(index))

    def load_best_models(self, index):
        print('... loading best models ...' )
        self.actor.load_state_dict(torch.load('.\\{}\\actor_DDPG_best.h5'.format(index)))
        self.critic.load_state_dict(torch.load('.\\{}\\critic_DDPG_best.h5'.format(index)))
        self.target_actor.load_state_dict(torch.load('.\\{}\\target_actor_DDPG_best.h5'.format(index)))
        self.target_critic.load_state_dict(torch.load('.\\{}\\target_critic_DDPG_best.h5'.format(index)))