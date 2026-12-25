# From the derivation to the Python functions

Equation numbers refer to `Geoadditive_NS_Complete_Derivation.Rmd`. The Python package computes the Stage 1 marginal likelihood and the selected mean shifts required by Stage 3. It leaves all conditional marginal density approximations and their mixtures to the external inference step.

| Task | Source |
|---|---|
| Observation log likelihood and derivatives | `_design.py`, `Observations.stats` |
| B-splines and RW2 constraints | `_design.py`, `Smooth.make` |
| Spatial precision $K$ and rows $A_g$ | `spatial.py`, `Spatial` |
| Restricted solves, log determinants and selected variances | `_solver.py`, `SpatialSystem` |
| Newton mode and marginal likelihood | `model.py`, `GeoadditiveModel._fit` |
| Mean-only shift and log correction | `model.py`, `_correction` |
| Hyperprior map and sampling | `priors.py`, `model.py`, `sampling.py` |
| Posterior masses and internal coordinates | `export.py` |

## 1. Stage 1 in stable coordinates

Let $s=\sqrt{\tau_\gamma^2}$ and write the spatial effect as $\gamma=sg$, with $g$ having precision $K$ on $A_g g=0$. Each row of $W$ selects the corresponding area. This $W$ is the observation incidence matrix. The adjacency passed to `Spatial.from_adjacency` is a separate matrix.

For each RW2 smooth with second-difference matrix $D_2$ and constraint rows $A_f$, solve

$$
\begin{bmatrix}D_2\\ A_f\end{bmatrix}N
=\begin{bmatrix}I\\0\end{bmatrix}.
$$

Then $b_f=\sqrt{\tau_f^2}N z_f$ satisfies the constraints and $b_f^\top D_2^\top D_2 b_f/\tau_f^2=z_f^\top z_f$. Combine all $z_f$ and the prior-standardized fixed effects into a vector $z$ with independent unit Gaussian coordinates. With $D$ the resulting design, the linear predictor and log kernel are

$$
\eta=o+X m_\beta + Dz+sWg,\qquad
h(z,g)=\sum_j \ell_j(\eta_j)-\tfrac12 z^\top z-\tfrac12 g^\top K g.
$$

Here $o$ includes any log exposure. Normalization of each transformed prior absorbs the Jacobian. The observation log likelihood includes its constants. No predictor noise is added.

For $C=\operatorname{diag}(-\ell_j'')$, set $H_g=K+s^2W^\top CW$. Denote the inverse on the constrained subspace by $P=V(V^\top H_gV)^{-1}V^\top$, where $V$ is orthonormal and spans $\ker(A_g)$. For the small coefficient block use

$$
T=sW^\top C D,\qquad U=PT,\qquad B=D-sWU,
$$

$$
S=I+D^\top CD-T^\top PT
 =I+B^\top CB+U^\top K U.
$$

The second expression for the Schur complement avoids subtracting two large nearly equal terms. The Newton step uses the current score $q_j=\ell_j'(\eta_j)$,

$$
\delta z=S^{-1}(B^\top q-z+U^\top Kg),\qquad
\delta g=P(sW^\top q-Kg)-U\delta z.
$$

A backtracking step controls the increase in $h$. At the mode, using $|M|_{\mathcal S_g}=|V^\top M V|$, the log likelihood is

$$
\ell_{\rm LA}
=h(\widehat z,\widehat g)
+\tfrac12\left(\log |K|_{\mathcal S_g}-\log|H_g|_{\mathcal S_g}-\log |S|\right).
$$

The determinant ratio includes the effect of every prior scale through $D$ and $s$. `Evaluation.mode` maps the result back to fixed coefficients, original smooth coefficients and spatial effects in `model.F` column order. `Evaluation.constraint_error` is the maximum absolute residual for the orthonormalized constraint rows.

## 2. Sparse computation

For small fields `backend="auto"` uses direct restricted coordinates up to 128 areas. Above that size it chooses CHOLMOD if available, then SciPy. You may set `backend="scipy"`, `"cholmod"` or `"dense"` explicitly. Reserve dense computation for small checks.

For orthonormal constraint rows the absolute determinant of the bordered matrix

$$
\begin{bmatrix}H_g&A_g^\top\\A_g&0\end{bmatrix}
$$

is $|H_g|_{\mathcal S_g}$, and the leading block of its inverse is $P$. The sparse solver factors a positive definite principal minor, then solves a dense border of size $2r$ for $r$ constraint rows. It never forms the full spatial covariance. This also handles a singular unrestricted prior at zero jitter. `epsilon=0` is the default. Positive `epsilon` adds diagonal regularization to the working Hessian in original coordinates, including its determinant and variance calculation. It can affect the result. Check sensitivity if using it.

`variance_method="selected"` uses a Takahashi recursion on the filled sparse factor with a low-rank border correction. If structural zeros invalidate the recursion, the solver uses batched unit-vector solves. `variance_method="solve"` explicitly requests that method. `rhs_batch` bounds the batch size. `"auto"` can also use direct solves for smaller sparse blocks without Numba. No variance diagonal is needed in a baseline run.

The small design and cross-products are dense. Memory depends on sparse factor fill, the number of observations and areas times the number of small coefficients, and the number of spatial constraints. This design is intended for a modest total spline basis and a small number of graph components. A large set of disconnected components or hundreds of smooths may need another blocking scheme.

## 3. Mean-only Gaussian copula correction

For the selected fixed-effect indices $J$, let $E$ select their standardized coordinates, with each selected column multiplied by the corresponding prior SD. At the final mode compute

$$
v=s^2\operatorname{diag}(WPW^\top)+\operatorname{diag}(BS^{-1}B^\top),\qquad
k=BS^{-1}E,\qquad \Sigma_{JJ}=E^\top S^{-1}E.
$$

Thus $v_j$ is a predictor variance, $k_{ji}$ is the covariance of predictor $j$ and coefficient $i$, and $\sigma_i^2=(\Sigma_{JJ})_{ii}$. Since each observation belongs to one area, the first diagonal uses only $P_{aa}$ for its area $a$.

The standard normal transformation cancels through $\Phi^{-1}(\Phi(t))=t$, leaving a translation. Equation (39) gives its size. Equations (42), (44) and (45) give the likelihood adjustment,

$$
\Delta_i=\tfrac12\sum_j\ell_j'''(\widehat\eta_j)\,k_{ji}
 \left(v_j-\frac{k_{ji}^2}{\sigma_i^2}\right),\qquad
C_J=\tfrac12\Delta_J^\top\Sigma_{JJ}^{-1}\Delta_J,
$$

$$
u=|J|\zeta,\qquad C_t=u\tanh(C_J/u),\qquad
\ell_{\rm MO}=\ell_{\rm LA}+C_t.
$$

The precision here is the inverse of the **marginal covariance block**. `fixed_shift` and `fixed_covariance` follow `model.correction_terms`. `correction_raw` is $C_J$ and `correction` is $C_t$. Set `zeta=None` to use $C_t=C_J$. For Gaussian observations the third derivative is zero and the code skips the correction. The optional fixed-effect quantities are `None` when skipped.

This computation uses the location term from the simplified Laplace expansion. It requires no numerical normal-CDF inversion and no skew-normal fitting. The approximation can be sensitive to weak identification or severe skewness. Improved accuracy for a particular data set is an empirical question.

## 4. Weights and evidence

For a direct run normalize Dynesty's `logwt` with log-sum-exp. For a baseline run with normalized weights $w_m$, the optional reweighting step uses

$$
a_m=\log w_m+C_t(\theta_m),\qquad
\log w_m^c=a_m-\operatorname{logsumexp}(a),\qquad
\log\widehat Z_c=\log\widehat Z_{\rm LA}+\operatorname{logsumexp}(a).
$$

The implementation operates on log masses before exponentiating. It does not exponentiate the log evidence. The reported weight ESS is $1/\sum_m(w_m^c)^2$. Check how much it falls relative to baseline. A constant correction changes log evidence while leaving all normalized weights unchanged.

## 5. Numerical checks

The six-observation example in the derivation has one smooth with $\tau_f^2=4$. `tests/test_laplace.py` checks the following figures, rounded here.

| Spatial variance | Laplace log likelihood | Log correction | Corrected log likelihood |
|---:|---:|---:|---:|
| 0.25 | −7.56488479 | 0.03066141 | −7.53422337 |
| 2.00 | −7.78751116 | 0.05668339 | −7.73082776 |

The independent test uses a full coefficient-space null-space basis and dense Gaussian covariance for small problems. It checks modes, determinants, shifts and covariance blocks across observation families and spatial choices. The Gaussian limit is checked against an observation-space multivariate normal density. Additional tests cover disconnected and unobserved areas, very small variance coordinates, alternative spline constraints, selected diagonals, reweighting, export and checkpoint recovery. Agreement verifies numerical implementation of the approximation. It does not measure approximation error against an exact non-Gaussian posterior.

## References

- Rue, Martino and Chopin (2009), [Approximate Bayesian inference for latent Gaussian models by using integrated nested Laplace approximations](https://doi.org/10.1111/j.1467-9868.2008.00700.x).
- Ferkingstad and Rue (2015), [Improving the INLA approach for approximate Bayesian inference for latent Gaussian models](https://doi.org/10.1214/15-EJS1092).
- Rue, [User defined integration points](https://www.inla.r-inla-download.org/r-inla.org/doc/vignettes/int-design.pdf), second example.
