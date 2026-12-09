"""Exact polynomial expansion of the new identities, not sampled examples."""
from collections import defaultdict
import unittest


class Polynomial:
    """Sparse integer polynomials in the nine components of n, u, v."""
    def __init__(self, terms=None):
        self.terms = {m:c for m,c in (terms or {}).items() if c}

    @staticmethod
    def variable(index):
        powers = [0]*9
        powers[index] = 1
        return Polynomial({tuple(powers):1})

    def __add__(self, other):
        coefficients = defaultdict(int,self.terms)
        for m,c in other.terms.items():
            coefficients[m] += c
        return Polynomial(coefficients)

    def __neg__(self):
        return Polynomial({m:-c for m,c in self.terms.items()})

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        coefficients = defaultdict(int)
        for a,c in self.terms.items():
            for b,d in other.terms.items():
                coefficients[tuple(x+y for x,y in zip(a,b))] += c*d
        return Polynomial(coefficients)


def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def cross(a,b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


class SymbolicIdentityTests(unittest.TestCase):
    def setUp(self):
        self.n,self.u,self.v = [[Polynomial.variable(k+j) for j in range(3)] for k in (0,3,6)]
        n,u,v=self.n,self.u,self.v
        self.N,self.U,self.V=dot(n,n),dot(u,u),dot(v,v)
        self.A,self.B,self.D=dot(u,n),dot(v,n),dot(u,v)
        self.h=cross(u,n)
        self.H=dot(self.h,self.h)
        self.C=self.N*self.D-self.A*self.B

    def test_lagrange_identity(self):
        self.assertEqual((self.H-self.N*self.U+self.A*self.A).terms,{})

    def test_projected_dot_identity(self):
        self.assertEqual((self.C-dot(self.h,cross(self.v,self.n))).terms,{})

    def test_sine_identity(self):
        self.assertEqual((dot(self.h,cross(self.u,self.v))-self.U*self.B+self.A*self.D).terms,{})

    def test_projection_identity_after_positive_denominators_cleared(self):
        K=dot(self.v,self.h)
        self.assertEqual((self.N*self.H*self.V-self.N*K*K-self.B*self.B*self.H-self.C*self.C).terms,{})


if __name__ == "__main__":
    unittest.main()
