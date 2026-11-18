#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul 16 18:12:24 2026

@author: Fabian Rodriguez Leon
"""
#This code generates the symbolic expression for the linear system in the case of the linear model.
import sympy as sp  
from sympy.interactive import init_printing

init_printing(use_latex=True) 

N = 1

#Define the symbolic variables
Omega, tau, nu_0, V, b, lamb = sp.symbols("Omega tau nu_0 V b lambda" , real=True)

x = sp.symbols('x', real=True)

def b_mn(m, n, lamb=lamb):
    Hn = sp.hermite(n, x/sp.sqrt(2))
    Hm = sp.hermite(m, x/sp.sqrt(2))
    integrand = sp.exp(lamb*x - x**2/2) * Hn * Hm
    integral = sp.integrate(integrand, (x, -sp.oo, sp.oo))
    norm = 1/sp.sqrt(2*sp.pi * 2**(m+n) * sp.factorial(n) * sp.factorial(m))
    return sp.simplify(norm * integral)

B = sp.Matrix(N+1, N+1, lambda i, j: b_mn(i, j))

#c_mn1 matrix
def c_mn(m,n,tau=tau,lamb=lamb):
    delta_mn = 1 if m==n else 0
    result = nu_0*tau*b_mn(m,n, lamb) + m*delta_mn
    return result

#Source terms
def h_n(n, tau=tau):
    delta_1n = 1 if n == 1 else 0
    return - (nu_0 * tau)**2 * b * delta_1n

def g_n(n, tau=tau):
    delta_0n = 1 if n==0 else 0 
    return -(nu_0 * tau)**2 * delta_0n

C = sp.Matrix(N+1, N+1, lambda m, n: c_mn(m, n))
h = sp.Matrix([h_n(n) for n in range(N+1)])
g = sp.Matrix([g_n(n) for n in range(N+1)])


P = sp.Matrix([sp.symbols(f"P_{n}") for n in range(N+1)])
O = sp.Matrix([sp.symbols(f"O_{n}") for n in range(N+1)])
S = sp.Matrix([sp.symbols(f"S_{n}") for n in range(N+1)])
R = sp.Matrix([sp.symbols(f"R_{n}") for n in range(N+1)])
Q = sp.Matrix([sp.symbols(f"Q_{n}") for n in range(N+1)])
T = sp.Matrix([sp.symbols(f"T_{n}") for n in range(N+1)])


Id = sp.eye(N+1)

A = C*C + ((Omega*tau)**2) *Id
hattau = nu_0*tau

G = g
solP = A.solve(G, method='LDL')
solO = C * solP /hattau
solS = hattau*C.solve(solP, method='LDL')

H = h
solR = A.solve(H, method='LDL')
solQ = C*solR /hattau
solT = hattau*C.solve(solR, method='LDL')


#P
for m in range(N+1):   
    expr = solP[m]
    expr = sp.simplify(expr)
    expr = sp.radsimp(expr)
    org_expr = sp.cancel(expr)
    eq = sp.Eq(P[m], org_expr)
    latex_str = sp.latex(eq)
    print(f"% P_{m}")
    print(latex_str)
    print()

#O
for m in range(N+1):   
    expr = solO[m]
    expr = sp.simplify(expr)
    expr = sp.radsimp(expr)
    org_expr = sp.cancel(expr)
    eq = sp.Eq(O[m], org_expr)
    latex_str = sp.latex(eq)
    print(f"% O_{m}")
    print(latex_str)
    print()

#S
for m in range(N+1):   
    expr = solS[m]
    expr = sp.simplify(expr)
    expr = sp.radsimp(expr)
    org_expr = sp.cancel(expr)
    eq = sp.Eq(S[m], org_expr)
    latex_str = sp.latex(eq)
    print(f"% S_{m}")
    print(latex_str)
    print()

#R
for m in range(N+1):   
    expr = solR[m]
    expr = sp.simplify(expr)
    expr = sp.radsimp(expr)
    org_expr = sp.cancel(expr)
    eq = sp.Eq(R[m], org_expr)
    latex_str = sp.latex(eq)
    print(f"% R_{m}")
    print(latex_str)
    print()

#Q
for m in range(N+1):   
    expr = solQ[m]
    expr = sp.simplify(expr)
    expr = sp.radsimp(expr)
    org_expr = sp.cancel(expr)
    eq = sp.Eq(Q[m], org_expr)
    latex_str = sp.latex(eq)
    print(f"% Q_{m}")
    print(latex_str)
    print()

#T
for m in range(N+1):   
    expr = solT[m]
    expr = sp.simplify(expr)
    expr = sp.radsimp(expr)
    org_expr = sp.cancel(expr)
    eq = sp.Eq(T[m], org_expr)
    latex_str = sp.latex(eq)
    print(f"% T_{m}")
    print(latex_str)
    print()




