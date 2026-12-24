from typing import Any
import numpy as np 

# In this file we define a a template class called "RandomInput"
# for any kind of function that can generate random numbers,
# as well as daughter classes for the typical distributions
# "Normal", "Uniform" and "Poisson"

class RandomInput:
    """Basic class for representing random variables""" 
    def sample(self, rng: np.random.Generator) -> Any:
        ...

class Normal(RandomInput):
    """
    Class for representing a normal distribution
    Attributes:
        self.mean: float ; The mean of the distribution
        self.std:  float ; The standard deviation of the distribution
    Methods:
        self.sample(rng): Returns a random number from the distribution,
            when given a random number generator (np.random.Generator)
    """
    def __init__(self, mean: float, std: float) -> None:

        self.mean = mean 
        self.std  = std

    def sample(self, rng: np.random.Generator) -> float:
        return rng.normal(self.mean, self.std)

class Poisson(RandomInput):
    """
    Class for representing a poisson distribution
    Attributes:
        self.lam:  float ; The poisson distribution parameter which
            is related to the expected number of events in an interval
    Methods:
        self.sample(rng): Returns a random number from the distribution,
            when given a random number generator (np.random.Generator)
    """
    def __init__(self, lam: float) -> None:

        self.lam  = lam

    def sample(self, rng: np.random.Generator) -> float:
        return rng.poisson(self.lam)

class Uniform(RandomInput):
    """
    Class for representing a uniform distribution
    Attributes:
        self.low:  float ; The lower bound of the distribution
        self.high: float ; The upper bound of the distribution
    Methods:
        self.sample(rng): Returns a random number from the distribution,
            when given a random number generator (np.random.Generator)
    """
    def __init__(self, low: float, high: float) -> None:

        self.low  = low 
        self.high = high

    def sample(self, rng: np.random.Generator) -> float:
        return rng.uniform(self.low, self.high)