# A Beginner’s Guide to Reinforcement Learning and its Basic Implementation from Scratch



find original docs here : https://medium.com/analytics-vidhya/a-beginners-guide-to-reinforcement-learning-and-its-basic-implementation-from-scratch-2c0b5444cc49

### Submission format:
Please create a new notebook on colab and use that to run this and attach the notebook to classroom , 
If you wanna run it locally you can zip the code files and add it ,
You could also do it on kaggle and add .ipynb to classroom

## Intro:

_Basics of Reinforcement Learning with Real-World Analogies and a Tutorial to Train a Self-Driving Cab to pick up and drop off passengers at right destinations using Python from Scratch._

Most of you must have probably heard of AI learning to play computer games on its own, a very popular example being **_Deepmind_**, which hit the news and took the world by storm when their **_AlphaGo_** program defeated the South Korean Go world champion in 2016.

> So what’s the secret behind this major breakthrough? Hold your horses! You’ll understand this in a couple of minutes.

![](https://miro.medium.com/v2/resize:fit:543/0*qsbGpH7NvDjeLHwN.jpg)

An Analogy of Reinforcement Learning

Let’s consider the analogy of teaching a dog new dog tricks. In this scenario, we emulate a situation and the dog tries to respond in different ways. If the dog’s response is a desired one, we reward it with dog food. Else, we convey in one way or the other that its response isn’t the desired one.

Now, every time the dog is exposed to the same situation, the dog executes a similar action with even more enthusiasm in expectation of more food. It is basically learning what to do from positive experiences. Similarly, it will tend to learn what not to do when coming face to face with negative experiences.

> That’s exactly how Reinforcement Learning works in a broader sense!

- The dog is an **_agent_** that is exposed to an **_environment_**. The _environment_ could be thought of your house, with you.
- The situations encountered are analogous to a **_state_**. An example of a _state_ could be your dog standing and you using a specific word in a certain tone in your living room.
- Our _agent_ reacts by performing an **_action_** to transition from one state to another. For example, your dog goes from _standing to running to catch a stick_.
- After the transition, it may receive a **_reward_** or **_penalty_** in return. You give a treat as a _reward_ or simply say “_No”_ as a _penalty_.
- The **_policy_** is the strategy of choosing an _action_, given a _state_, in expectation of better outcomes.

> Now, putting all this together…

A **_Reinforcement Learning (RL)_** task is about training an **_agent_** that interacts with its **_environment_**. The agent transitions between different scenarios of the environment, referred to as **_states_**, by performing **_actions_**. Actions, in return, yield **_rewards_**, which could be positive, negative or zero. The agent’s sole purpose is to maximize the notion of cumulative **_reward_** over an **_episode_**, which is everything that happens between an initial state and a terminal state, where we decide the rewards which align with the tasks that we want to accomplish.

Hence, we **_reinforce_** the agent to perform certain actions by providing it with positive rewards, and to stray away from others by providing negative rewards. This is how an agent learns to develop a strategy or **_policy_**.

![](https://miro.medium.com/v2/resize:fit:640/0*ITDZP-8uimj7m2zG.gif)

Illustration of the Process of Reinforcement Learning

**_Reinforcement learning_** is one of three basic **_Machine Learning_** paradigms, alongside **_Supervised_** and **_Unsupervised Learning._** It deals with **_exploitation_** or **_exploration._**

> A Few Important Things to Note…

1. **_Being greedy doesn’t always work_**  
    There are things that are easy to do for instant gratification, and there are things that provide long term rewards. The goal is to not be greedy by merely looking for quick immediate rewards, but instead to optimize for maximum rewards over the whole training.
2. **_Sequence matters in Reinforcement Learning_**  
    The reward agent does not just depend on the current state, but the entire history of states. Unlike supervised and unsupervised learning, time is important here.

In a way, **_Reinforcement Learning_** is the science of making optimal decisions using experiences. Breaking it down, the process involves these simple steps:

1. _Observation of the environment_
2. _Deciding how to act using some strategy_
3. _Acting accordingly_
4. _Receiving a reward or penalty_
5. _Learning from the experiences and refining our strategy_
6. _Iterate until an optimal strategy is found_

> Coming back to **AlphaGo**…

_AlphaGo_ is a classic example of an RL agent, where the agent has learned how to play the game of Go to maximize its reward. In this tutorial, let’s understand Reinforcement Learning by actually developing an agent to learn to play a game automatically on its own.

> Reinforcement Learning is not just limited to games!
> 
> It is used for managing stock portfolios and finances, for making humanoid robots, for manufacturing and inventory management, to develop general AI agents, etc…

## Designing a Self-Driving Cab from Scratch

Let’s design a simulation of a S**_elf-Driving Smart Cab_**. The major goal is to demonstrate, in a simplified environment, how you can use RL techniques to develop an efficient and safe approach for tackling this problem.

The Smart Cab’s job is to pick up the passenger at one location and drop them off in another. The things that we want our Smart Cab to take care:

- _Drop off the passenger at the right location._
- _Save passenger’s time by taking minimum time possible to drop off._
- _Take care of the passenger’s safety and traffic rules._

There are different aspects that need to be considered here while modelling an RL solution to this problem: _rewards, states, and actions._

### 1. Rewards

Since the **_agent_** _(imaginary driver)_ is reward-motivated and is going to learn how to control the cab by trial and error experiences in the environment, we need to decide the **_rewards_** and/or **_penalties_** and their magnitude accordingly. Here a few points to consider:

- _The agent should receive a high positive reward for a successful dropoff because this behaviour is highly desired._
- _The agent should be penalized if it tries to drop off a passenger in wrong locations._
- _The agent should get a slightly negative reward for not making it to the destination after every time-step._
- _“Slightly” negative because we would prefer our agent to reach late instead of making wrong moves trying to reach to the destination as fast as possible._

### 2. State Space

In RL, the agent encounters a **_state_** and then takes **_action_** according to the state it’s in.

The **_State Space_** is the set of all possible situations our taxi could inhabit. The state should contain useful information the agent needs to make the right action.

Let’s say we have a training area for our Smart Cab where we are teaching it to transport people in a parking lot to four different locations (R, G, Y, B):

![](https://miro.medium.com/v2/resize:fit:501/0*c6tyKItRB5ZvfGsG.png)

Representation of a Smart Cab in a Parking Lot

_Let’s assume that the Smart Cab is the only vehicle in this parking lot. We can break up the parking lot into a 5x5 grid, which gives us 25 possible taxi locations. These 25 locations are one part of our state space. The current location state of our taxi is (3, 1)._

There are 4 locations that we can pick up and drop off a passenger: **_R, G, Y, B_** or `[(0,0), (0,4), (4,0), (4,3)]` in (row, col) coordinates. Our passenger is in location **_Y_** and they wish to go to location **_R_**.

If we have 1 additional passenger state of being inside the taxi, we can take all combinations of passenger locations and destination locations to come to a total number of states for our taxi environment; there are 4 destinations and five _(4+1)_ passenger locations.

So, our taxi environment has _5×5×5×4=500_ total possible states. _(Taxi’s location — 5×5, the passenger’s location — 5, and destination location — 4)_

### 3. Action Space

The **_action space_** is the set of all the actions that our agent can take in a given state. The agent encounters one of the _500 states_ and takes an action. The action in our case can be to move in a direction or decide to _pickup/dropoff a passenger._

In other words, we have _six possible actions_:

1. `south`
2. `north`
3. `east`
4. `west`
5. `pickup`
6. `dropoff`

In the illustration above, the taxi cannot perform certain actions in certain states due to the walls. In the environment’s code, we will provide a _-1 penalty_ for every wall hit, which will just rack up penalties causing the taxi to consider going around the wall.

## Implementation with Python

_Fortunately,_ [_OpenAI Gym_](https://gym.openai.com/) _has this exact environment already built for us._

[_OpenAI Gym_](https://gym.openai.com/) provides different game environments which we can plug into our code and test an agent. The library takes care of API for providing all the information that our agent would require, like possible actions, score, and current state. We just need to focus just on the algorithm part for our agent.

We’ll be using the Gym environment called `Taxi-V2` where all of the details explained above are pulled from.

### Gym’s Interface

_We need first install_ `gym`_. Executing the following code should work:_

``` python
!pip install git+https://github.com/Kojoley/atari-py.git
```

#### Fixes:
first start by defining a function, running on a normal system might not need it but to fix the formatting issues of kaggle's output we need this:
```python
import gym
import re

def render_taxi(text):    
    # Handle possible list return (Gym sometimes wraps output in a list)
    if text != []:
        op = text[0]
        op1 = re.sub(r'\x1b\[43m \x1b\[0m', '□', op)
        # Remove all other ANSI escape codes (color codes)
        output_clean = re.sub(r'\x1b\[[0-9;]*m', '', op1)
        print(output_clean)

```

_Once installed and with the new function, we can load the game environment and render how it looks:_

``` python
import gym  
env = gym.make("Taxi-v3", render_mode="ansi").env 
env.reset()
render_taxi(env.render())
```

The core gym interface is `env`, which is the **_unified environment interface_**.

![](https://miro.medium.com/v2/resize:fit:139/1*-DOs5Tv33YV0v144uCidIg.png)

The following are the `env` methods that we would encounter in the code.

`env.reset`_: Resets the environment and returns a random initial state._

`env.step(action)`_: Moves through the environment by one timestep. Returns_

- **_observation_**_: Observations of the environment_
- **_reward_**_: If your action was beneficial or not_
- **_done_**_: Indicates if we have successfully picked up and dropped off a passenger, also called one episode_
- **_info_**_: Additional info such as performance and latency for debugging purposes_
- `env.render`_: Renders one frame of the environment (helpful in visualizing the environment)_

Here’s our restructured problem statement _(from_ [_Gym docs_](https://gym.openai.com/docs/)_)_:

> There are 4 locations (labeled by different letters), and our job is to pick up the passenger at one location and drop him off at another. We receive +20 points for a successful drop-off and lose 1 point for every time-step it takes. There is also a 10 point penalty for illegal pick-up and drop-off actions.

_Let’s dive more into the environment -_

``` python
env.reset() # reset environment to a new, random state 
render_taxi(env.render())
print("Action Space {}".format(env.action_space)) 
print("State Space {}".format(env.observation_space))
```
![](https://miro.medium.com/v2/resize:fit:147/1*dLwD689DiC_B1zIDD68qzQ.png)

Action Space Discrete(6)  
State Space Discrete(500)

- The **_filled square_** represents the taxi, which is **_yellow_** _without a passenger_ and **_green_** with a _passenger_.
- The **_pipe (‘|’)_** represents a wall which the taxi cannot cross.
- **_R, G, Y, B_** are the possible _pickup/destination_ locations. The **_blue letter_** represents the current passenger _pick-up location_, and the **_purple letter_** is the _destination_.

We have an **_Action Space_** of _size 6_ and a **_State Space_** of _size 500_. RL learns to choose an action number from the _possible actions 0–5_ where:

- `0-south`
- `1-north`
- `2-east`
- `3-west`
- `4-pickup`
- `5-dropoff`

RL will learn the mappings of **_states_** to the _optimal_ **_action_** to perform in that state by **_exploration_**, i.e. the agent explores the environment and takes actions based on rewards defined in the environment.

The optimal action for each state is the action that has the **_highest cumulative long-term reward_**_._

> Back to our illustration…

Let’s take our illustration, encode its state, and give it to the environment to render in `gym`. Recall that we have our taxi at _row 3, column 1_, our passenger is at _location 2_, and the destination is _location 0_. Using the `Taxi-V2` state encoding method, we can do the following:

```python
state = env.encode(3, 1, 2, 0) 
#(taxi row, taxi column, passenger index, destination index)
print("State:", state)
env.s = state
render_taxi(env.render())
```

![](https://miro.medium.com/v2/resize:fit:147/1*dLwD689DiC_B1zIDD68qzQ.png)

State: 328

We are using our illustration’s coordinates to generate a number corresponding to a state between _0 and 499_, which turns out to be **_328_** for our illustration’s state.

Then we can set the environment’s state manually with `env.env.s` using that encoded number. You can play around with the numbers and you'll see the taxi, passenger, and destination move around.

### Reward Table

When the Taxi environment is created, there is an initial Reward table that has been created, called `P`. We can think of it as a matrix that has the _number of states_ as _rows_ and _number of actions_ as _columns_, i.e. **_states × actions_** matrix.

Since every state is in this matrix, we can see the default reward values assigned to our illustration’s state:
```python
env.P[328]
```
_Output:_

{0: [(1.0, 428, -1, False)],  
 1: [(1.0, 228, -1, False)],  
 2: [(1.0, 348, -1, False)],  
 3: [(1.0, 328, -1, False)],  
 4: [(1.0, 328, -10, False)],  
 5: [(1.0, 328, -10, False)]}

This dictionary has the structure `{action: [(probability, nextstate, reward, done)]}`.

A few things to note:

- The _0–5_ corresponds to the actions _(south, north, east, west, pickup, dropoff)_ the taxi can perform at the current state.
- In this env, `probability` is always _1.0_.
- The `nextstate` is the state we would be in if we take the action at this index of the dictionary.
- All the movement actions have a _-1 reward_ and the _pickup/dropoff actions_ have _-10 reward_ in this particular state. If we are in a state where the taxi has a passenger and it is on top of the right destination, we would see a _reward of 20_ at the dropoff action (5)
- `done` is used to tell us when we have successfully dropped off a passenger in the right location. Each _successful dropoff_ is the end of an **_episode._**

Note that if our agent chose to explore action two (2) in this state it would be going East into a wall. The source code has made it impossible to actually move the taxi across a wall, so if the taxi chooses that action, it will just keep accruing _-1 penalties_, which affects the **_long-term reward_**_._

### Entering Reinforcement Learning

We are going to use a simple RL algorithm called _Q-learning_ which will give our agent some memory.

> For More on **Q-Learning** refer my blog —
> 
> [Introduction to Q-Learning for the Self-Driving Cab Problem](https://medium.com/@tp6145/introduction-to-q-learning-for-the-self-driving-cab-problem-ee1dbf959b99)

## Implementing Q-Learning in Python

### Training the Agent

_First, we’ll initialize the Q-table to a 500×6500×6 matrix of zeros:_

```python
import numpy as np  
q_table = np.zeros([env.observation_space.n, env.action_space.n])
```

We can now create the training algorithm that will update this Q-table as the agent explores the environment over thousands of episodes.

In the first part of `while not done`, we decide whether to _pick a random action_ or to _exploit the already computed Q-values_. This is done simply by using the `epsilon` value and comparing it to the `random.uniform(0, 1)` function, which returns an arbitrary number between 0 and 1.

We execute the chosen action in the environment to obtain the `next_state` and the `reward` from performing the action. After that, we calculate the maximum Q-value for the actions corresponding to `next_state`, and with that, we can easily update our Q-value to the `new_q_value`:

```python
%%time
"""Training the agent with a progress bar"""
import random
import numpy as np
from tqdm import trange  # tqdm provides a one-line progress bar

# Hyperparameters
alpha = 0.1
gamma = 0.6
epsilon = 0.1

# For plotting metrics
all_epochs = []
all_penalties = []

episodes = 100_000

for i in trange(1, episodes + 1, desc="Training Agent", ncols=100):
    state = env.reset()
    epochs, penalties, reward = 0, 0, 0
    done = False

    while not done:
        if random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()  # Explore action space
        else:
            action = np.argmax(q_table[state])  # Exploit learned values

        next_state, reward, done, info = env.step(action)

        old_value = q_table[state, action]
        next_max = np.max(q_table[next_state])
        new_value = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)
        q_table[state, action] = new_value

        if reward == -10:
            penalties += 1

        state = next_state
        epochs += 1

    all_epochs.append(epochs)
    all_penalties.append(penalties)

print("\nTraining finished.")
```


_Output:_

Episode: 100000  
Training finished.Wall time: 30.6 s

Now that the Q-table has been established over 100,000 episodes, let’s see what the Q-values are at our illustration’s state:
```python
q_table[328]
```

_Output:_

array([ -2.30108105,  -1.97092096,  -2.30357004,  -2.20591839,  
       -10.3607344 ,  -8.5583017 ])

The max Q-value is _“north” (-1.971)_, so it looks like Q-learning has effectively learned the best action to take in our illustration’s state!

### Evaluating the Agent

> It’s time to evaluate the performance of our agent…
```python
"""Evaluate agent's performance after Q-learning"""
total_epochs, total_penalties = 0, 0
episodes = 100
for _ in range(episodes):
    state = env.reset()
    epochs, penalties, reward = 0, 0, 0
    
    done = False
    
    while not done:
        action = np.argmax(q_table[state])
        state, reward, done, info = env.step(action)
if reward == -10:
            penalties += 1
epochs += 1
total_penalties += penalties
total_epochs += epochs
print(f"Results after {episodes} episodes:")
print(f"Average timesteps per episode: {total_epochs / episodes}")
print(f"Average penalties per episode: {total_penalties / episodes}")
```

_Output:_

Results after 100 episodes:  
Average timesteps per episode: 12.3  
Average penalties per episode: 0.0

Go ahead and try different values for different episode, you will see the number reduce.

We can see that the agent’s performance improved significantly and it incurred no penalties, which means it performed the correct pickup/dropoff actions with _100 different passengers._

### Comparing our Q-Learning Agent to No Reinforcement Learning

Let’s see how much better our _Q-learning solution_ is when compared to the agent _just making random moves_.

> For Implementation **without Reinforcement Learning** refer my blog —
> 
> [Solving the Self-Driving Cab Problem without Reinforcement Learning](https://medium.com/@tp6145/solving-the-self-driving-cab-problem-without-reinforcement-learning-5b07ac3c53ba)

With Q-learning, the agent commits errors initially during exploration but once it has explored enough, it can act wisely maximizing the rewards making smart moves.

We evaluate our agents according to the following metrics,

- **_Average number of penalties per episode_** _(the lower the better)_
- **_Average number of timesteps per trip_** _(the lower the better)_
- **_Average rewards per move_** _(the higher the better)_

![](https://miro.medium.com/v2/resize:fit:539/1*ag4Qw9-d3h2gi4Z2t3PuDA.png)

Comparison of both our Agents (with and without RL)

> Looks like our Q-Learning Agent has nailed it!

### Tuning the hyperparameters

The values of **_alpha, gamma, and epsilon_** were mostly based on intuition and _hit and trial_, but there are better ways to come up with good values.

Ideally, all three should decrease over time because as the agent continues to learn, it actually builds up more resilient priors. Hence, it is extremely crucial to play around and experiment with the hyperparameters.

## Conclusion and What’s Ahead

Alright! We began with understanding Reinforcement Learning with the help of real-world analogies. We then dived into the basics of Reinforcement Learning and framed a _Self-Driving Cab_ as a _Reinforcement Learning Problem_ using _OpenAI’s Gym_ in python to provide us with a related environment, where we can develop our agent and evaluate it.

Then we observed how terrible our agent was without using any algorithm to play the game, so we went ahead to implement the _Q-Learning Algorithm from Scratch_. The agent’s performance improved significantly after _Q-Learning_.

> Q-Learning is one of the easiest Reinforcement Learning algorithms. The problem with Q-Learning however is, once the number of states in the environment are very high, it becomes difficult to implement them with Q-table as the size would become very, very large.
> 
> State of the art techniques uses Deep neural networks instead of the Q-table (Deep Reinforcement Learning). The neural network takes in state information and actions to the input layer and learns to output the right action over time.

If you’d like to continue with this project to make it better, here are a few things you can add —

- _Turn this code into a module of functions that can use multiple environments_
- _Tune alpha, gamma, and/or epsilon using a decay over episodes_
- _Implement a grid search to discover the best hyperparameters_

> “It turns out that Reinforcement Learning is a type of Machine Learning whose hunger for data is even greater than Supervised Learning. It is really difficult to get enough data for Reinforcement Learning Algorithms.”
> 
> — Andrew Ng
