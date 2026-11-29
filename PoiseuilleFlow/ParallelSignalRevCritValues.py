#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 23:18:33 2026

@author: fabianrodriguez
"""

import numpy as np
from scipy.special import factorial, hermite

from scipy.integrate import quad
from scipy.optimize import root_scalar

#Initial parameters (um and s)
V = 27
nu_0 = 0.22
b = 5
alpha = 0.33
lamb = 1.62
d = 3 #Dimension
H = 50
rho_0 = 1

kappa = 2 #Inverse proportionality constant

#b reescaled

lp = 1/(kappa*b)

#Fixed memory value for E. coli
tau = 19

hattau = nu_0*tau

# b_mn matrix for the linear case
def b_mn(m,n):
    Hn, Hm = hermite(n), hermite(m)
    def integrand(x):
        return np.exp(lamb*x - x**2/2) * Hn(x/np.sqrt(2)) * Hm(x/np.sqrt(2))
    integral, error = quad(integrand, -np.inf, np.inf)
    return (1/np.sqrt(2 * np.pi * 2**(m + n) *factorial(n)*factorial(m))) * integral

# c_mn1 matrix
def c_mn1(m,n,tau):
    delta_mn = 1 if m==n else 0
    result = nu_0*tau*b_mn(m,n)*(1-alpha) + m*delta_mn
    return result

#Sources
def h_n(n, tau):
    delta_1n = 1 if n == 1 else 0
    return - ((nu_0 * tau)**2) * b * delta_1n

def g_n(n, tau):
    delta_0n = 1 if n==0 else 0 
    return -((nu_0 * tau)**2 )* delta_0n

N = 10 #Define the truncation of the linear system (we utilized N = 10 for all plots)

#Construct the matrix elements based on the above analytical expresions
C = np.array([[c_mn1(m, n, tau) for n in range(N)] for m in range(N)])
h = np.array([h_n(n, tau) for n in range(N)])
g = np.array([g_n(n, tau) for n in range(N)])
CC = C@C
hattau = nu_0*tau
I = np.eye(N)

u_maxs = [10, 30, 50, 70]

def omega(z, umax):
    return umax * z / H

z = np.linspace(-H, H, 1000)/H #zeta = z_fis/H

#Upstream current spatial regions and u-interval 
def Labcurrent(um, z):
    z = np.atleast_1d(np.asarray(z, dtype=float))
    w = omega(z, um)

    O0 = np.zeros_like(w)
    Q0 = np.zeros_like(w)
    P0 = np.zeros_like(w)
    R0 = np.zeros_like(w)
    
    for i, wi in enumerate(w):
        A = CC + (wi * tau) ** 2 * I
        P = np.linalg.solve(A, g)
        R = np.linalg.solve(A, h)
        O = C @ P / hattau
        Q = C @ R / hattau
        O0[i], Q0[i], P0[i], R0[i] = O[0], Q[0], P[0], R[0]

    D_para  = -O0*V**2/(d*nu_0)
    mu_para =  Q0*V**2/(d*hattau)
    D_perp  = -P0*V**2/(d*nu_0**2)*w
    mu_perp =  V**2/(d*nu_0*hattau)*R0*w

    term1 = um*(1 - z**2)        # <- factor que faltaba
    term2 = -lp*D_perp*mu_perp/D_para
    term3 = -lp*mu_para
    return term1 + term2 + term3


#Create a np.array of all the roots of the laboratory bacterial current
#depending on the flow velocity
def roots(J_list, u_list):
    J_vals = np.array([J_list(u) for u in u_list])
    roots = []
    for k in range(len(u_list) - 1):
        if J_vals[k] == 0:
            roots.append(u_list[k])
        elif J_vals[k] * J_vals[k + 1] < 0:
            r = root_scalar(J_list, bracket=[u_list[k], u_list[k + 1]], method="brentq")
            roots.append(r.root)
    return np.array(roots), J_vals



#Determine the critical flow velocity at which the laboratory
#bacterial current vanishes at the channel centerline.
#Below this velocity, the centerline current becomes negative,
#indicating upstream bacterial motion
J0 = lambda um: Labcurrent(um, 0.0)[0]
roots_u_critical_1, _ = roots(J0, u_maxs)
u_critical_1 = roots_u_critical_1[0]
print(f"u_crit_1 = {u_critical_1:.4f}")


#Determine the critical flow velocity below which the laboratory
#bacterial current is negative across the entire channel cross-section
Jmax = lambda um: Labcurrent(um, z).max()
roots_max, J_vals_max = roots(Jmax, u_maxs)
u_critical_2 = roots_max[-1]
print(f"u_crit_2 = {u_critical_2:.4f}")


#Particular case for fixed flow velocity: 30 um/s (green curve in the plot)
def z_zeros(um):
    f_z = lambda z: Labcurrent(um, z)[0]
    vals = Labcurrent(um, z)
    zs = []
    for k in range(len(z) - 1):
        if vals[k] == 0:
            zs.append(z[k])
        elif vals[k] * vals[k + 1] < 0:
            zs.append(root_scalar(f_z, bracket=[z[k], z[k + 1]],method="brentq").root)
    return np.array(zs)

um_green = 30
print(f"Laboratory current zeros for um={um_green:.4f}:", z_zeros(um_green))
