from fuzzywuzzy import fuzz     # allow us having multiple degree of truth
import random
import string
import math

###


class Agent:    # inidviduals are called agents
    def __init__(self, length):
        self.string = ''.join(random.choice(string.ascii_letters) for _ in range(length)) 
        self.fitness = -1   # evaluation is not yet taking place

    # allow you to alter the behabiour of certain functions that work on objects
    def __str__(self) -> str:
        return f'String: {str(self.string)}   Fitness: {str(self.fitness)}'


# in_str = None
# in_str_length = None
population = 200
generations = 100000000


def ga():
    # Generate population
    agents = init_agents(population, in_str_length)

    # Do generations
    for generation in range(generations):

        print(f'Generation: {str(generation)}')

        agents = fitness(agents)    # compute agents fitness
        agents = selection(agents)  # select parents
        agents = crossover(agents)  # crossover between parents
        agents = mutation(agents)

        # if an agent fitness goes above a minimun fitness stop generating
        if any(agent.fitness >= 100 for agent in agents):
            print('Threshold met!')

            def got_agent(agent):
                return agent.fitness >= 100 

            [agent] = filter(got_agent, agents)
            
            print(f'String: {agent.string}   Fitness: {agent.fitness}')
            break


def init_agents(population, length):
    return [Agent(length) for _ in range(population)]


def fitness(agents):
    for agent in agents:
        agent.fitness = fuzz.ratio(agent.string, in_str)

    return agents


def selection(agents):
    agents = sorted(agents, key=lambda agent: agent.fitness, reverse=True)
    print('\n'.join(map(str, agents)))  # return str function for each agent
    agents = agents[:int(0.2 * len(agents))]

    return agents


def crossover(agents):
    offspring = []
    for _ in range(math.floor((population - len(agents)) / 2)):
        parent1 = random.choice(agents)
        parent2 = random.choice(agents)
        child1 = Agent(in_str_length)
        child2 = Agent(in_str_length)
        split = random.randint(0, in_str_length)
        child1.string = parent1.string[0:split] + \
            parent2.string[split:in_str_length]
        child2.string = parent2.string[0:split] + \
            parent1.string[split:in_str_length]

        offspring.append(child1)
        offspring.append(child2)

    agents.extend(offspring)

    return agents


def mutation(agents):
    for agent in agents:
        for idx, param in enumerate(agent.string):
            if random.uniform(0.0, 1.0) <= 0.1:     # 10% of probability of mutation
                agent.string = agent.string[0:idx] + random.choice(string.ascii_letters) + agent.string[idx + 1: in_str_length]

    return  agents

if __name__ == '__main__':   # __name__: filename ; __main__:name of the file executing the code (top-level code)
    in_str = 'LaPamPaAraCabezaBuque'
    in_str_length = len(in_str)
    ga()


'''
What does `if __name__ == '__main__':`
    1.  In Short: It Allows You to Execute Code When the File Runs as a Script, but Not When It's Imported as a Module
'''