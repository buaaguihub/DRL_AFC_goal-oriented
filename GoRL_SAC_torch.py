
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.distributions import Normal
import matplotlib.pyplot as plt
import os, sys
import random
import collections
from time import sleep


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
                    goal = traj.state_memory[step_goal][0:20].max()
                    goal = goal * 10 + 330 - 330
                    goal = np.array([goal])
                else:
                    goal = traj.state_memory[step_state][0:20].max()
                    goal = goal * 10 + 330 - 330
                    goal = np.array([goal])



                tmax_nor = next_state[0:20].max()
                tmax = tmax_nor * 10 + 330

                if tmax >= (goal[0] + 330):
                    reward = (goal[0] + 330) - tmax
                else:
                    reward = tmax - (goal[0] + 330)


                state = np.hstack((state[:40], goal))
                next_state = np.hstack((next_state[:40], goal))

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

class PolicyNetContinuous(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound):
        super(PolicyNetContinuous, self).__init__()

        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc_mu = torch.nn.Linear(hidden_dim, action_dim)
        self.fc_std = torch.nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound

    def forward(self, x):

        x = F.relu(self.fc1(x))
        mu = self.fc_mu(x)
        std = F.softplus(self.fc_std(x)) + 1e-7
        dist = Normal(mu, std)
        normal_sample = dist.rsample()  
        log_prob = dist.log_prob(normal_sample)
        action = torch.tanh(normal_sample)
        log_prob = log_prob - torch.log(1 - torch.tanh(action).pow(2) + 1e-7)
        
        log_prob = log_prob.sum(dim=1, keepdim=True) 
        action = action * self.action_bound
        return action, log_prob

class QValueNetContinuous(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(QValueNetContinuous, self).__init__()

        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, a):

        cat = torch.cat([x, a], dim=1)
        x = F.relu(self.fc1(cat))
        x = F.relu(self.fc2(x))
        Q_value = self.fc_out(x)
        return Q_value

class SACContinuous:
    ''' CQL算法 '''
    def __init__(self,
                state_dim, 
                hidden_dim, 
                action_dim, 
                action_bound,
                actor_lr, 
                critic_lr, 
                alpha_lr, 
                target_entropy, 
                tau, 
                gamma,
                max_size, 
                batch_size,
                warm_up,
                device):

        self.actor = PolicyNetContinuous(state_dim, hidden_dim, action_dim, action_bound).to(device)  
        self.critic_1 = QValueNetContinuous(state_dim, hidden_dim, action_dim).to(device)  
        self.critic_2 = QValueNetContinuous(state_dim, hidden_dim, action_dim).to(device)  
        self.target_critic_1 = QValueNetContinuous(state_dim, hidden_dim, action_dim).to(device)  
        self.target_critic_2 = QValueNetContinuous(state_dim, hidden_dim, action_dim).to(device)  

        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(), lr=critic_lr)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(), lr=critic_lr)


        self.log_alpha = torch.tensor(np.log(0.01), dtype=torch.float)
        self.log_alpha.requires_grad = True  
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

        self.memory = ReplayBuffer_Trajectory(max_size) 

        self.batch_size = batch_size 
        self.target_entropy = target_entropy  
        self.gamma = gamma
        self.tau = tau
        self.warm_up = warm_up
        self.device = device
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.action_bound = action_bound

    def choose_action(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device) 

        state = state.view(-1,self.state_dim) 
        action = self.actor(state)[0].cpu().data.numpy().flatten()
        return action 

    def remember(self, trajectory):
        self.memory.add_trajectory(trajectory) 

    def calc_target(self, rewards, next_states, dones): 
        next_actions, log_prob = self.actor(next_states)
        entropy = -log_prob
        q1_value = self.target_critic_1(next_states, next_actions)
        q2_value = self.target_critic_2(next_states, next_actions)
        next_value = torch.min(q1_value, q2_value) + self.log_alpha.exp() * entropy
        td_target = rewards + self.gamma * next_value * (1 - dones)
        return td_target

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

        td_target = self.calc_target(rewards, states_, dones)
        critic_1_loss = torch.mean(F.mse_loss(self.critic_1(states, actions), td_target.detach()))
        critic_2_loss = torch.mean(F.mse_loss(self.critic_2(states, actions), td_target.detach()))

        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward(retain_graph=True)
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward(retain_graph=True)
        self.critic_2_optimizer.step()


        new_actions, log_prob = self.actor(states)
        entropy = -log_prob
        q1_value = self.critic_1(states, new_actions)
        q2_value = self.critic_2(states, new_actions)
        actor_loss = torch.mean(-self.log_alpha.exp() * entropy - torch.min(q1_value, q2_value))
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()


        alpha_loss = torch.mean((entropy - self.target_entropy).detach() * self.log_alpha.exp())
        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

        self.soft_update(self.critic_1, self.target_critic_1)
        self.soft_update(self.critic_2, self.target_critic_2)


    def save_models(self):
        print( '... saving models ...' )
        torch.save(self.actor.state_dict(), r'.\actor_SAC.h5')
        torch.save(self.critic_1.state_dict(), r'.\critic_1_SAC.h5')
        torch.save(self.critic_2.state_dict(), r'.\critic_2_SAC.h5')
        torch.save(self.target_critic_1.state_dict(), r'.\target_critic_1_SAC.h5')
        torch.save(self.target_critic_2.state_dict(), r'.\target_critic_2_SAC.h5')

    def load_models(self):
        print('... loading models ...' )
        self.actor.load_state_dict(torch.load(r'.\actor_SAC.h5'))
        self.critic_1.load_state_dict(torch.load(r'.\critic_1_SAC.h5'))
        self.critic_2.load_state_dict(torch.load(r'.\critic_2_SAC.h5'))
        self.target_critic_1.load_state_dict(torch.load(r'.\target_critic_1_SAC.h5'))
        self.target_critic_2.load_state_dict(torch.load(r'.\target_critic_2_SAC.h5'))

    def save_temp_models(self):
        print( '... saving temp models ...' )
        torch.save(self.actor.state_dict(), r'.\actor_SAC_temp.h5')
        torch.save(self.critic_1.state_dict(), r'.\critic_1_SAC_temp.h5')
        torch.save(self.critic_2.state_dict(), r'.\critic_2_SAC_temp.h5')
        torch.save(self.target_critic_1.state_dict(), r'.\target_critic_1_SAC_temp.h5')
        torch.save(self.target_critic_2.state_dict(), r'.\target_critic_2_SAC_temp.h5')

    def load_temp_models(self):
        print('... loading temp models ...' )
        self.actor.load_state_dict(torch.load(r'.\actor_SAC_temp.h5'))
        self.critic_1.load_state_dict(torch.load(r'.\critic_1_SAC_temp.h5'))
        self.critic_2.load_state_dict(torch.load(r'.\critic_2_SAC_temp.h5'))
        self.target_critic_1.load_state_dict(torch.load(r'.\target_critic_1_SAC_temp.h5'))
        self.target_critic_2.load_state_dict(torch.load(r'.\target_critic_2_SAC_temp.h5'))


    def save_best_models(self, index):
        print( '... saving best models ...' )
        torch.save(self.actor.state_dict(), '.\\{}\\actor_SAC_best.h5'.format(index))
        torch.save(self.critic_1.state_dict(), '.\\{}\\critic_1_SAC_best.h5'.format(index))
        torch.save(self.critic_2.state_dict(), '.\\{}\\critic_2_SAC_best.h5'.format(index))
        torch.save(self.target_critic_1.state_dict(), '.\\{}\\target_critic_1_SAC_best.h5'.format(index))
        torch.save(self.target_critic_2.state_dict(), '.\\{}\\target_critic_2_SAC_best.h5'.format(index))

    def load_best_models(self, index):
        print('... loading best models ...' )
        self.actor.load_state_dict(torch.load('.\\{}\\actor_SAC_best.h5'.format(index)))
        self.critic_1.load_state_dict(torch.load('.\\{}\\critic_1_SAC_best.h5'.format(index)))
        self.critic_2.load_state_dict(torch.load('.\\{}\\critic_2_SAC_best.h5'.format(index)))
        self.target_critic_1.load_state_dict(torch.load('.\\{}\\target_critic_1_SAC_best.h5'.format(index)))
        self.target_critic_2.load_state_dict(torch.load('.\\{}\\target_critic_2_SAC_best.h5'.format(index)))
