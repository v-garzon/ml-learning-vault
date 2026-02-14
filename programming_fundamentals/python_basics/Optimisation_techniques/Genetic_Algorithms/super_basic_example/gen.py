# https://www.youtube.com/watch?v=4XZoVQOt-0I

import random

# Function to optimise, we want f(x, y, z) = 25
def foo(x, y, z):
    return 6*x**3 + 9*y ** 2 + 90*z - 25


# Fitness function
def fitness(x, y, z):
    ans = foo(x, y, z)

    if ans == 0:
        return 9999999999
    else:
        return abs(1/ans)


# Generate solutions / Initialize population
solutions = []
for s in range(1000):
    solutions.append(
        (
            random.uniform(0, 10000),
            random.uniform(0, 10000),
            random.uniform(0, 10000)
        )
    )

# Select number of max generations
for i in range(1):
    rankedsolutions = []
    for s in solutions:
        rankedsolutions.append(
            (fitness(s[0], s[1], s[2]), s)
        )
    rankedsolutions.sort()
    rankedsolutions.reverse()

    print(f'=== Gen {i} best solutions === ')
    print(rankedsolutions[0])

    # if the solution is good enough stop generating
    if rankedsolutions[0][0] > 999999:
        break

    # select parents
    bestsolutions = rankedsolutions[:100]

    elements = []
    for s in bestsolutions:
        elements.append(s[1][0])
        elements.append(s[1][1])
        elements.append(s[1][2])

    # build up the childs (new generation)
    newGen = []
    for _ in range(1000):
        e1 = random.choice(elements) * random.uniform(0.99, 1.01)    
        e2 = random.choice(elements) * random.uniform(0.99, 1.01)
        e3 = random.choice(elements) * random.uniform(0.99, 1.01)

        newGen.append((e1, e2, e3))
    
    # change old population with new generation     (wrong way)
    solutions = newGen


print(rankedsolutions[0])

'''
    This code is too simplistic and it cannot be applied to commond problems
'''
