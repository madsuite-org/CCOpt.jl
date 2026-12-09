# Solving MPCCs using CasADi and CCOpt

In order to provide users of languages other than Julia use of CCOpt, we developed an interface to the symbolic modelling and automatic differentiation tool: CasADi. 
This tutorial walks you through the process of installing the required tools, modelling your first MPCC in CasADi, and using CCOpt to solve it.
We will provide examples both for the Python and MATLAB interfaces for CasADi, and we assume that you have a working installation and a working knowledge of one of the two languages.

!!! info
    This tutorial also assumes that the user is on an `x86-64` Linux platform. We additionally support `x86-64` Windows platforms and both `x86-64` and `arm64` based macOs platforms.
    Additional information for these platforms can be found in [Appendix A: other platforms](@ref).

We advise python users to use your favorite virtual environment manager ([`virtualenv`](https://virtualenv.pypa.io/en/latest/), [`venv`](https://docs.python.org/3/library/venv.html), etc.) to set up your environment, as some environment variable manipulation is required.

## Installing the prerequisites:

### CasADi

In order to use the CCOpt interface in CasADi, you will need to install the [latest CasADi version](https://web.casadi.org/get/), and at least version 3.8.
For python users this can easily be done via PyPI:

```shell
pip install casadi>=3.8
```

whereas in matlab you will need to download the correct version and run:

```matlab
addpath('<yourpath>/casadi-3.8.2-windows64-matlab2018b')
```

In order to verify that installation was successful, in python run:

```python
from casadi import *
x = MX.sym("x")
print(jacobian(sin(x),x))
```

or in MATLAB:

```matlab
import casadi.*
x = MX.sym('x')
disp(jacobian(sin(x),x))
```

### libMad
The CasADi binaries ship with a plugin for CCOpt, but not the actual binaries. These are provided by `libMad.so` and its bundled Julia runtime.
The library can be installed from [its GitHub releases page](https://github.com/madsuite-org/libMad/releases/latest).
Alternatively, you can install the latest release by dowloading and untarring the release:

```shell
curl -L https://github.com/madsuite-org/libMad/releases/download/<release-tag>/libMad-ubuntu-x86_64-<release-tag>.tar.gz --output libMad.tar.gz
tar -xzf libMad.tar.gz
```

in the location you wish to install the library to.
Finally, add the installation to the library path:

```shell
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:<path-to-libMad-install>/libMad-ubuntu-x86_64-v0.0.12-casadi/lib"
```

!!! info
    Due to version conflicts between the host languages and Julia you may additionally need to preload specific versions of system libraries.

    #### Python
    
    ```shell
    export LD_PRELOAD="<path-to-libMad-install>/libMad-ubuntu-x86_64-v0.0.12-casadi/lib/julia/libcrypto.so"
    ```
    
    #### MATLAB
    
    ```shell
    export LD_PRELOAD="<path-to-libMad-install>/libMad-ubuntu-x86_64-v0.0.12-casadi/lib/julia/libunwind.so"
    ```
    
    More details can be found in the [README.md of libMad](https://github.com/madsuite-org/libMad).
    
## Modeling an MPCC

Now you are ready to model your first MPCC in CasADi! 

First we will model:

```math
  \begin{aligned}
    \min_{x\in\mathbb{R^3}} \; & (x_1-1)^2 + (x_2-2)^2 + (x_3-3)^2 \\
    \text{subject to} \quad &  x_1 - x_2 + 2*x_3 = 1\\
                            &  0\le x_1 \perp x_2 \ge 0\\
  \end{aligned}
```

which is a QPCC in vertical form, in python.
This can be modelled using CasADi in the following way:

```python
import casadi as ca
import numpy as np

x = ca.SX.sym("x", 3)
x1 = x[0]
x2 = x[1]
x3 = x[2]

g = x1 - x2 + 2*x3

f = (x1-1)**2 + (x2-2)**2 + (x3-3)**2

nlp = {
    "x": x,
    "f": f,
    "g": g,
}

x0=[2.0, 2.0, 2.0]
lbx=[0.,0.,-np.inf]
ubx=[np.inf, np.inf, np.inf]
lbg=[1]
ubg=[1]
```

This generates all the symbolic variables, constraints, as well as the objective. Additionally we create the necessary bounds.

We then need to provide the CCOpt plugin with the information about the complementarity constraints.
This is done by passing a list of pairs of indices, along with a list of complementarity types: `VARVAR=0`, `VARCON=1`, `CONVAR=2`, `CONCON=3`.
These correspond to complementarity between two variables, a variable and an expression, or two expressions.
For more details see the [MPCCModels API](@extref MPCCModels API). 

```python
cc_pairs = np.array([[0,1]])
cc_types = np.array([0])

casadi_solver_opts = {
    "cc_pairs": cc_pairs.tolist(),
    "cc_types": cc_types.tolist(),
}
```

In this case we have a complementarity constraint between `x[0]` and `x[1]`.

!!! note
    The vector `cc_pairs` is a ``n_{cc}\times 2`` vector and is zero indexed, in python _and_ in MATLAB!

We then can pass options to the CCOpt solver, in the standard CasADi way. That is to say as dictionary entries in the options dictionary:

```python
casadi_solver_opts["ccopt"] = {
    "relaxation_update.TYPE": "RolloffRelaxationUpdate",
    "q_regularization": "critical_rho",
}
casadi_solver_opts["madnlp"] = {
    "linear_solver": "MumpsSolver",
    "tol": 1e-8
}
```

Finally, we can create the solver and obtain the solution for given bounds on the variables and expressions:

```python
ccopt_solver = ca.nlpsol("ccopt_mpcc", "ccopt", nlp, casadi_solver_opts)

res = ccopt_solver(
    x0=x0,
    lbx=lbx,
    ubx=ubx,
    lbg=lbg,
    ubg=ubg,
)

print(f"Solution: x1 = {res['x'][0]}, x2 = {res['x'][1]}, x3 = {res['x'][2]}")
```

```shell
This is MadNLP version v0.10.1, using CCOpt extension, running with MUMPS v5.9.1

Number of nonzeros in constraint Jacobian............:        5
Number of nonzeros in Lagrangian Hessian.............:        4

Total number of variables............................:        3
                     variables with only lower bounds:        2
                variables with lower and upper bounds:        0
                     variables with only upper bounds:        0
Total number of equality constraints.................:        1
Total number of inequality constraints...............:        1
        inequality constraints with only lower bounds:        0
   inequality constraints with lower and upper bounds:        0
        inequality constraints with only upper bounds:        1

iter    objective    inf_pr  inf_rnlp   inf_du inf_comp lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls lg(σ)   inf_cc
   0  2.0000000e+00 4.00e+00 3.01e+00 1.56e+00 2.00e+00  -1.0 0.00e+00    -  0.00e+00 0.00e+00   0  -0.0  4.00e+00
   1  2.8729879e+00 4.31e-01 4.64e-01 8.61e-01 1.83e-01  -1.0 1.81e+00    -  9.18e-01 1.00e+00h  1  -0.0  4.31e-01
   2  2.6668847e+00 8.52e-01 5.24e-02 9.02e-01 2.17e-02  -1.7 4.07e-01    -  6.33e-01 1.00e+00h  1  -0.0  8.52e-01
   3  2.6761850e+00 6.48e-01 2.43e-03 3.07e-02 3.35e-02  -1.7 1.54e-01    -  1.00e+00 1.00e+00h  1  -0.0  6.48e-01
   4  2.6713606e+00 7.18e-01 4.32e-04 9.50e-04 9.75e-03  -2.5 1.81e-01    -  1.00e+00 1.00e+00h  1  -0.1  7.18e-01
   5  2.6799830e+00 6.02e-01 5.81e-01 7.71e-02 6.67e-04  -3.8 5.16e-01    -  1.00e+00 3.31e-01h  1  -1.7  6.02e-01
   6  2.7904451e+00 3.29e-02 1.13e-02 4.24e-02 1.57e-04  -3.8 2.16e-01    -  1.00e+00 1.00e+00h  1  -1.7  3.29e-02
   7  2.7934509e+00 2.16e-02 7.31e-05 2.20e-04 1.50e-04  -3.8 1.65e-02    -  1.00e+00 1.00e+00h  1  -1.7  2.16e-02
   8  2.7999050e+00 3.09e-04 3.05e-04 1.08e-04 1.88e-06  -5.7 8.29e-03    -  1.00e+00 9.86e-01h  1  -5.5  3.09e-04
   9  2.8000000e+00 2.04e-08 2.46e-06 1.26e-04 1.86e-06  -5.7 1.20e-04    -  1.00e+00 9.92e-01h  1  -5.5  2.04e-08
iter    objective    inf_pr  inf_rnlp   inf_du inf_comp lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls lg(σ)   inf_cc
  10  2.7999983e+00 5.63e-06 2.22e-06 7.74e+00 1.87e-05  -5.7 6.06e-05    -  1.00e+00 9.66e-02h  1  -5.5  5.63e-06
  11  2.7999991e+00 2.90e-06 1.21e-12 1.84e-06 5.63e-06  -5.7 1.15e-06    -  1.00e+00 1.00e+00h  1  -5.5  2.90e-06
  12  2.8000000e+00 1.31e-08 1.30e-12 2.91e-08 7.43e-08  -8.6 1.17e-06    -  1.00e+00 1.00e+00h  1  -8.0  1.31e-08
  13  2.8000000e+00 1.31e-08 6.71e-20 1.35e-08 2.55e-09  -8.6 7.35e-09    -  1.00e+00 1.00e+00h  1  -8.0  1.31e-08
  14  2.8000000e+00 1.67e-08 1.04e-19 6.25e-11 1.07e-09  -9.0 3.58e-09    -  1.00e+00 1.00e+00h  1  -8.0  1.67e-08
  15  2.8000000e+00 1.72e-08 6.23e-21 7.31e-13 9.11e-10  -9.0 5.36e-10    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  16  2.8000000e+00 1.72e-08 4.44e-16 9.33e-15 9.09e-10  -9.0 6.20e-12    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  17  2.8000000e+00 1.72e-08 1.65e-24 9.33e-15 9.09e-10  -9.0 8.29e-16    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  18  2.8000000e+00 1.72e-08 2.48e-24 9.77e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  19  2.8000000e+00 1.72e-08 1.65e-24 9.33e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
iter    objective    inf_pr  inf_rnlp   inf_du inf_comp lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls lg(σ)   inf_cc
  20  2.8000000e+00 1.72e-08 8.27e-25 9.33e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  21  2.8000000e+00 1.72e-08 3.31e-24 9.33e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  22  2.8000000e+00 1.72e-08 0.00e+00 9.33e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  23  2.8000000e+00 1.72e-08 8.27e-25 9.33e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  24  2.8000000e+00 1.72e-08 3.31e-24 9.33e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  25  2.8000000e+00 1.72e-08 0.00e+00 9.33e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  26  2.8000000e+00 1.72e-08 8.27e-25 9.33e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08
  27  2.8000000e+00 1.72e-08 3.31e-24 9.33e-15 9.09e-10  -9.0 9.40e-17    -  1.00e+00 1.00e+00h  1  -8.0  1.72e-08

Number of Iterations....: 27

                                   (scaled)                 (unscaled)
Objective...............:   2.7999999946970933e+00    2.7999999946970933e+00
Dual infeasibility......:   9.3258734068513149e-15    9.3258734068513149e-15
Constraint violation....:   3.3087224502121107e-24    1.7234446252343225e-08
Complementarity.........:   9.0909090909090931e-10    9.0909090909090931e-10
Primal Complementarity..:   1.7234446252343225e-08    1.7234446252343225e-08
Overall NLP error.......:   1.7234446252343225e-08    1.7234446252343225e-08

Number of objective function evaluations              = 28
Number of objective gradient evaluations              = 28
Number of constraint evaluations                      = 28
Number of constraint Jacobian evaluations             = 28
Number of Lagrangian Hessian evaluations              = 27
Number of KKT factorizations                          = 28
Number of KKT backsolves                              = 28

Total wall secs in initialization                     =  1.814 s
Total wall secs in linear solver                      =  0.003 s
Total wall secs in NLP function evaluations           =  0.000 s
Total wall secs in solver (w/o init./fun./lin. alg.)  =  0.252 s
Total wall secs                                       =  2.070 s

  ccopt_mpcc  :   t_proc      (avg)   t_wall      (avg)    n_eval
       nlp_f  |        0 (       0)  25.00us (892.86ns)        28
       nlp_g  |        0 (       0)  29.00us (966.67ns)        30
  nlp_grad_f  |        0 (       0)  11.00us (379.31ns)        29
  nlp_hess_l  |        0 (       0)  37.00us (  1.37us)        27
   nlp_jac_g  |        0 (       0)  14.00us (482.76ns)        29
       total  |   8.65 s (  8.65 s)   8.67 s (  8.67 s)         1
Solution: x1 = 6.62863e-09 x2 = 2.6, x3 = 1.8
```

### Nonlinear complementarity

We now model the more complicated complementarity problem:

```math
  \begin{aligned}
    \min_{x\in\mathbb{R^5}} \; & \frac{1}{2}||x||^2 \\
    \text{subject to} \quad &  0\le x_1 \perp x_2 \ge 0\\
                            &  0\le x_1+2x_3^2 \perp x_5 \ge 0\\
                            &  -2\le x_4 \perp (x_3-5)^2 \ge 0\\
                            &  0\le x_5^3-3x_3^2 \perp x_1^2 + x_2 \ge -3\\
  \end{aligned}
```

As before we first model the expressions and numerical data:

```python
import casadi as ca
import numpy as np

x = ca.SX.sym("x", 5)
x1 = x[0]
x2 = x[1]
x3 = x[2]
x4 = x[3]
x5 = x[4]

g = ca.vertcat(
    x1 + 2*x3**2,
    (x3-5)**2,
    x5**3 - 3*x3**2,
    x1**2 + x2,
)

f = 0.5*ca.norm_fro(x)**2

nlp = {
    "x": x,
    "f": f,
    "g": g,
}

x0 = np.ones(5)
lbx=[0.,0.,-np.inf, -2., 0]
ubx=np.inf*np.ones(5)
lbg=[0., 0., 0., -3.]
ubg=np.inf*np.ones(4)
```

Followed by the complementarity data:

```python
cc_pairs = np.array([[0,1], [0,4], [3,1], [2,3]])
cc_types = np.array([0,2,1,3])

casadi_solver_opts = {
    "cc_pairs": cc_pairs.tolist(),
    "cc_types": cc_types.tolist(),
}
```

Note that here we use all four complementarity types, and index into both `x` and `g`.

Finally, we can again create the solver and obtain the solution for given bounds on the variables and expressions:

```python
ccopt_solver = ca.nlpsol("ccopt_mpcc", "ccopt", nlp, casadi_solver_opts)

res = ccopt_solver(
    x0=x0,
    lbx=lbx,
    ubx=ubx,
    lbg=lbg,
    ubg=ubg,
)

print(f"Solution: x = {res['x']}")
print(f"Solution: g = {res['g']}")
```

```shell
This is MadNLP version v0.10.1, using CCOpt extension, running with MUMPS v5.9.1

Number of nonzeros in constraint Jacobian............:       19
Number of nonzeros in Lagrangian Hessian.............:        9

Total number of variables............................:        9
                     variables with only lower bounds:        8
                variables with lower and upper bounds:        0
                     variables with only upper bounds:        0
Total number of equality constraints.................:        4
Total number of inequality constraints...............:        4
        inequality constraints with only lower bounds:        0
   inequality constraints with lower and upper bounds:        0
        inequality constraints with only upper bounds:        4

iter    objective    inf_pr  inf_rnlp   inf_du inf_comp lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls lg(σ)   inf_cc
   0  2.5000000e+00 4.80e+01 4.79e+01 9.86e-01 1.60e+01  -1.0 0.00e+00    -  0.00e+00 0.00e+00   0  -1.0  4.80e+01
   1  2.8640768e+00 8.81e-01 8.65e-01 2.62e+00 1.72e+00  -1.0 3.65e+00    -  8.17e-01 8.13e-01h  1  -1.0  8.81e-01
   2  2.4237614e+00 3.61e-01 3.82e-01 8.80e-01 3.89e-01  -1.0 3.13e+00    -  1.00e+00 6.74e-01h  1  -1.0  3.61e-01
   3  2.1761732e+00 2.20e-01 2.20e-01 3.55e-01 1.55e-01  -1.7 3.60e+00    -  7.74e-01 7.81e-01h  1  -1.7  6.87e-02
   4  2.0503857e+00 9.15e-02 9.15e-02 2.14e+00 6.07e-02  -1.7 7.19e-01    -  1.00e+00 7.55e-01h  1  -1.7  3.03e-02
   5  2.0160572e+00 3.00e-02 3.00e-02 3.14e+00 3.42e-02  -1.7 4.40e-01    -  1.00e+00 8.46e-01h  1  -1.7  2.17e-02
   6  2.0107421e+00 9.84e-03 2.69e-03 1.42e-01 2.38e-02  -1.7 3.06e-01    -  1.00e+00 1.00e+00h  1  -1.7  9.84e-03
   7  2.0039756e+00 3.06e-03 2.31e-03 9.08e-02 6.57e-03  -2.5 1.12e-01    -  1.00e+00 1.00e+00h  1  -2.5  3.06e-03
   8  2.0018183e+00 1.44e-03 4.00e-04 4.67e-02 3.36e-03  -2.5 1.25e-01    -  1.00e+00 1.00e+00h  1  -2.5  1.44e-03
   9  2.0016816e+00 1.44e-03 3.30e-04 3.01e-01 2.85e-03  -2.5 1.05e-01    -  1.00e+00 1.00e+00h  1  -2.5  1.44e-03
iter    objective    inf_pr  inf_rnlp   inf_du inf_comp lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls lg(σ)   inf_cc
  10  2.0017500e+00 1.44e-03 1.86e-04 3.89e-02 2.86e-03  -2.5 7.92e-02    -  1.00e+00 1.00e+00h  1  -2.5  1.44e-03
  11  2.0022192e+00 1.45e-03 8.41e-05 1.63e+00 3.15e-03  -2.5 2.47e-02    -  1.00e+00 5.00e-01h  2  -2.5  1.45e-03
  12  2.0035109e+00 1.55e-03 1.45e-04 3.70e-02 3.19e-03  -2.5 2.09e-02    -  1.00e+00 1.00e+00h  1  -2.5  1.55e-03
  13  2.0030911e+00 1.59e-03 1.51e-05 5.88e-03 2.84e-03  -2.5 5.86e-03    -  1.00e+00 1.00e+00h  1  -2.5  1.59e-03
  14  2.0013113e+00 5.59e-04 5.99e-04 2.60e-01 8.83e-04  -3.8 2.52e-02    -  1.00e+00 8.69e-01h  1  -3.8  5.59e-04
  15  2.0006093e+00 1.79e-04 8.80e-05 4.61e-03 2.97e-04  -3.8 1.26e-02    -  1.00e+00 1.00e+00h  1  -3.8  1.79e-04
  16  2.0003334e+00 1.01e-04 1.11e-05 3.01e-03 1.68e-04  -3.8 8.06e-03    -  1.00e+00 1.00e+00h  1  -3.8  1.01e-04
  17  2.0002427e+00 8.86e-05 9.86e-07 1.43e-03 1.51e-04  -3.8 3.85e-03    -  1.00e+00 1.00e+00h  1  -3.8  8.86e-05
  18  2.0001102e+00 3.67e-05 5.16e-05 2.38e+00 5.00e-05  -5.7 8.72e-03    -  1.00e+00 7.26e-01h  1  -5.7  3.67e-05
  19  2.0000458e+00 8.33e-06 7.94e-06 1.52e-03 1.30e-05  -5.7 4.35e-03    -  1.00e+00 1.00e+00h  1  -5.7  8.33e-06
iter    objective    inf_pr  inf_rnlp   inf_du inf_comp lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls lg(σ)   inf_cc
  20  2.0000200e+00 2.59e-06 1.46e-06 1.03e-03 4.25e-06  -5.7 2.93e-03    -  1.00e+00 1.00e+00h  1  -5.7  2.59e-06
  21  2.0000095e+00 1.34e-06 2.00e-07 7.54e-04 2.18e-06  -5.7 1.89e-03    -  1.00e+00 1.00e+00h  1  -5.7  1.34e-06
  22  2.0000047e+00 1.07e-06 7.28e-08 6.13e-04 1.85e-06  -5.7 1.33e-03    -  1.00e+00 1.00e+00h  1  -5.7  1.07e-06
  23  2.0000024e+00 9.64e-07 1.35e-07 5.04e-04 1.84e-06  -5.7 9.68e-04    -  1.00e+00 1.00e+00h  1  -5.7  9.64e-07
  24  2.0000013e+00 8.33e-07 1.90e-07 7.60e+01 2.01e-06  -5.7 1.35e-03    -  1.00e+00 5.00e-01h  2  -5.7  8.33e-07
  25  2.0000011e+00 7.79e-07 2.20e-07 2.77e+02 4.02e-06  -5.7 2.69e-03    -  8.11e-01 1.11e-01h  3  -5.7  7.79e-07
  26  2.0000011e+00 8.18e-07 2.52e-07 1.96e+02 4.97e-06  -5.7 1.67e-03    -  1.00e+00 2.10e-01h  3  -5.7  8.18e-07
  27  2.0000011e+00 8.29e-07 1.36e-08 7.17e-05 2.93e-06  -5.7 1.16e-04    -  1.00e+00 1.00e+00h  1  -5.7  8.29e-07
  28  2.0000011e+00 8.19e-07 1.64e-08 2.64e-05 1.88e-06  -5.7 1.28e-04    -  1.00e+00 1.00e+00h  1  -5.7  8.19e-07
  29  2.0000011e+00 8.17e-07 1.23e-10 2.83e-07 1.85e-06  -5.7 1.12e-05    -  1.00e+00 1.00e+00h  1  -5.7  8.17e-07
iter    objective    inf_pr  inf_rnlp   inf_du inf_comp lg(mu)  ||d||  lg(rg) alpha_du alpha_pr  ls lg(σ)   inf_cc
  30  2.0000003e+00 2.06e-07 2.46e-07 2.18e+00 4.63e-07  -8.6 5.94e-04    -  1.00e+00 9.86e-01h  1  -8.0  2.06e-07
  31  2.0000001e+00 1.08e-07 1.08e-07 1.50e+00 1.19e-07  -8.6 3.28e-04    -  9.48e-01 1.00e+00h  1  -8.0  5.98e-08
  32  2.0000000e+00 2.54e-08 7.86e-09 3.86e-01 3.61e-08  -8.6 8.86e-05   0.0 8.54e-01 1.00e+00h  1  -8.0  2.54e-08
  33  2.0000000e+00 1.70e-08 2.35e-09 6.21e-02 9.11e-09  -8.6 4.85e-05    -  9.55e-01 1.00e+00h  1  -8.0  1.70e-08
  34  2.0000000e+00 1.15e-08 1.15e-08 5.33e-05 1.35e-08  -8.6 1.07e-04    -  1.00e+00 1.00e+00h  1  -8.0  9.15e-10
  35  2.0000000e+00 2.25e-09 4.67e-10 5.91e-06 4.73e-09  -8.6 3.09e-05    -  1.00e+00 1.00e+00h  1  -8.0  2.25e-09
  36  2.0000000e+00 2.89e-09 9.92e-11 1.08e-06 2.64e-09  -8.6 1.07e-05    -  1.00e+00 1.00e+00h  1  -8.0  2.89e-09
  37  2.0000000e+00 2.93e-09 6.22e-13 5.37e-09 2.51e-09  -8.6 7.88e-07    -  1.00e+00 1.00e+00h  1  -8.0  2.93e-09

Number of Iterations....: 37

                                   (scaled)                 (unscaled)
Objective...............:   2.0000000049041202e+00    2.0000000049041202e+00
Dual infeasibility......:   5.3676231924695573e-09    5.3676231924695573e-09
Constraint violation....:   6.2155934967087628e-13    2.9336455560017569e-09
Complementarity.........:   2.5068499812914603e-09    2.5068499812914603e-09
Primal Complementarity..:   2.9336455560017569e-09    2.9336455560017569e-09
Overall NLP error.......:   5.3676231924695573e-09    5.3676231924695573e-09

Number of objective function evaluations              = 48
Number of objective gradient evaluations              = 38
Number of constraint evaluations                      = 48
Number of constraint Jacobian evaluations             = 38
Number of Lagrangian Hessian evaluations              = 37
Number of KKT factorizations                          = 41
Number of KKT backsolves                              = 42

Total wall secs in initialization                     =  1.221 s
Total wall secs in linear solver                      =  0.007 s
Total wall secs in NLP function evaluations           =  0.001 s
Total wall secs in solver (w/o init./fun./lin. alg.)  =  0.013 s
Total wall secs                                       =  1.242 s

  ccopt_mpcc  :   t_proc      (avg)   t_wall      (avg)    n_eval
       nlp_f  |        0 (       0)  61.00us (  1.27us)        48
       nlp_g  |        0 (       0)  38.00us (760.00ns)        50
  nlp_grad_f  |        0 (       0)  16.00us (410.26ns)        39
  nlp_hess_l  |        0 (       0)  74.00us (  2.00us)        37
   nlp_jac_g  |        0 (       0)  33.00us (846.15ns)        39
       total  |   2.47 s (  2.47 s)   2.47 s (  2.47 s)         1
Solution: x = [6.44099e-05, 4.55465e-05, -5.3367e-09, -2, 4.55426e-05]
Solution: g = [6.44099e-05, 25, 9.43756e-14, 4.55506e-05]
```

## Appendix A: other platforms

### Windows

For Windows hosts a similar process can be followed. 
The only major difference is that the shared libraries on Windows are stored in the `bin` subdirectory of the libMad installation.
This path needs to then be added to the `PATH`, for example using the steps in [this tutorial](https://www.architectryan.com/2018/03/17/add-to-the-path-on-windows-10/).

### macOS
Installation on `x86-64` and `aarch64` apple platforms follows similarly to the process for Linux platforms.
The primary difference involves the use of `DYLD_LIBRARY_PATH` and `DYLD_PRELOAD` for setting up paths and library preload orders.

!!! warning 
    You will likely have to disable apple "System Integrity Protection" as otherwise, the `DYLD_LIBRARY_PATH` variable will be silently hidden from processes you run. 
    Alternatively you can use `otool` to set absolute paths for `libcasadi_nlpsol_ccopt.dylib` in your virtual environment `site-packages`.
    See this [blog post](https://briandfoy.github.io/macos-s-system-integrity-protection-sanitizes-your-environment/) for more details.
    