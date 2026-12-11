#set document(title: "Triangular transport adaptation in nutpie", author: "Adrian Seyboldt")

#set page(
  paper: "a4",
  numbering: "1",
)
#set par(justify: true)
#set text(
  font: "Libertinus Serif",
  size: 11pt,
)

#set math.equation(numbering: "(1)")

#import "split_figure.typ": split-figure
#import "transformer_figure.typ": slice-figure, conditioner-diagram
#import "fill_figure.typ": fill-figure
#import "bench_figure.typ": bench-figure

#let inner(x, y) = $lr(angle.l #x, #y angle.r)$

#title("Triangular transport adaptation in nutpie")

In previous work @seyboldt2026preconditioninghamiltonianmontecarlo we showed how
minimizing a Fisher divergence can lead to improved linear preconditioners for
Hamiltonian Monte Carlo (HMC) sampling. In this paper we generalize this to
non-linear triangular maps.

Instead of sampling the posterior $p_cal(T)$ on the target space $cal(T) =
bb(R)^d$ directly, we pick a diffeomorphism $F: cal(A) -> cal(T)$ and run HMC on
the adapted space $cal(A) = RR^d$, where the density is
$
  p_cal(A)(x; F) = p_cal(T)(F(x)) abs(det J_F (x)).
$

Running HMC with the identity metric on $p_cal(A)$ is the same thing as running
HMC on $cal(T)$ with the metric pushed forward by $F$ (Appendix B of the paper),
so choosing $F$ is choosing a position-independent mass matrix -- a flat
Riemannian metric.

If the adapted distribution $p_cal(A)$ is close to a standard normal $q =
cal(N)(0, I)$, it makes sense to modify the leapfrog step to take advantage of
this. Instead of splitting the Hamiltonian $H = K(p) + V(q)$, we split it into the
Hamiltonian $H = H_q + H_(q p)$, where $H_q$ is the Hamiltonian of the standard
normal distribution $q$, and $H_(q p)$ is a correction to recover $H$:
$
  H_q (x, rho) = 1/2 norm(x)^2 + 1/2 norm(rho)^2, quad
  H_(q p) (x, rho) = -log ((p_cal(A)(x)) / q(x)).
$

A leapfrog scheme with this split makes a half-step in the exact flow of $H_q$,
which is just a rotation, then a momentum kick along $nabla log (p_cal(A) / q)$, 
and then another half-step in the exact flow of $H_q$:
$
  Phi_epsilon = Phi^(H_q)_(epsilon \/ 2) compose Phi^(H_(q p))_epsilon compose Phi^(H_q)_(epsilon \/ 2).
$
The closer the adapted distribution is to a standard normal, the
smaller the gradient step $Phi^(H_(q p))_epsilon$ becomes, and the more accurate the integrator is. The
Fisher divergence
$
  D_F (p_cal(A) \| q) = integral norm(partial_x log((p_cal(A)(x)) / q(x)))^2 p_cal(A)(x) dif x  = integral norm(partial_x log p_cal(A)(x) + x)^2 p_cal(A)(x) dif x
$
is exactly the expected squared norm of the momentum kick $nabla log (p_cal(A) / q)$. This makes it a natural
measure of how close the adapted distribution is to a standard normal. As $D_F (p_cal(A) \| q)$
approaches zero, the integration error vanishes and the leapfrog step
becomes exact, irrespective of the step size or the dimension of the space. At
that point one leapfrog with step size $pi / 2$ gives us an independent posterior
draw.

We use this objective during warmup of the sampler: we start with a simple
preconditioning function $F$, and use it to produce a couple of posterior draws.
We then fit $F$ to minimize the Fisher divergence of the adapted distribution,
with those draws and their scores. We then use the new $F$ to produce more
draws, and repeat the process. After warmup the preconditioner is fixed.

Compared to minimizing KL divergence, which is the usual approach in mass matrix
adaptation and variational inference, this has several advantages: it keeps the
adapted distribution smoother, because it uses derivative information. We can
also estimate it directly, without a missing constant, so that the estimated
values are interpretable. Since we use the forward Fisher divergence, and
compare to a standard normal, it also dominates the KL divergence: $D_F
(p_cal(A) \| q) \/ 2 >= "KL" (p_cal(A), \| q)$ under mild regularity conditions
on $p$. And last, we can use more information per draw. With the KL divergence
we only use the draw in isolation, while the Fisher divergence also uses the
score, which is available for free in HMC. With it, we are not bound by the
Fisher-Rao lower bound, and can even get exact estimates in special cases, as we
show in our previous paper @seyboldt2026preconditioninghamiltonianmontecarlo.

#figure(
  split-figure,
  caption: [
    Four leapfrog steps ($epsilon = 0.9$) on a slightly non-normal 2d density
    $p_cal(A)$ (solid contours; dashed: $q = cal(N)(0, I)$), from the same start
    ($bullet$) and initial momentum. Coloured lines are the position updates,
    arrows the momentum kicks (drawn at half scale), and the dotted line the
    exact trajectory, ending at $times$. Left: the usual split, with straight
    drifts and kicks along the full score. Right: exact rotations under $q$ and
    kicks along $partial_x log (p_cal(A) \/ q)$ only, which are much smaller and
    stay close to the exact trajectory.
  ],
  placement: auto,
) <fig:split>

Based on this objective, our previous paper developed three different classes of
affine preconditioners: diagonal, dense and low-rank plus diagonal.
Generalizations that use nonlinear transformations seem straightforward at
first: We simply replace the linear transformation by a normalizing flow like
for instance a coupling flow. While this does work to some extent (nutpie has
had an implementation since ??) we ran into practical issues quickly. As the
flow becomes more flexible, we need more and more warmup draws to fit it
reasonably. To make these ideas more scalable, we use model specific
information. The structural sparsity of the Hessian encodes which parameters are
conditionally independent, which constrains the possible dependencies in a flow
dramatically for a large class of sufficiently sparse models.

We will develop this framework first in the linear context and then generalize to
non-linear transformations.

= Triangular linear maps

Let's start by assuming that our posterior distribution over $y$ is a $d$-dimensional Gaussian, with mean
$mu$ and precision $Q := Sigma^(-1)$. The precision has a nice property 
that if $y$ is distributed according to a multivariate Gaussian, 
then $Q_(i j) = 0$ when $y_i perp y_j | y_(-(i,j))$ (conditional independence). 
We can equivalently represent our Gaussian as a graph $G$ with a set of nodes 
$y_i$ and a set of edges $E(G)$ where $(i,j) in E(G)$ when $Q_(i j) != 0$.

We want to find a linear map $F$ that transforms the posterior into a standard
normal distribution. Any factorization $L^top L = Q$ gives a linear map $F(y) = L^(-1) y + mu$ 
that transforms the distribution of $y$ into a standard normal. 
By restricting $L$ to be lower triangular with a positive diagonal, the choice becomes 
unique, and $L^top L = Q$ is the (reversed) Cholesky factorization of $Q$. 

We write $L = D (I - B)$ with $D$ positive diagonal and
$B$ strictly lower triangular. Then we can read off $F^(-1)(y) = D (I - B) (y -
mu)$ row by row: letting $"Affine"(sigma, nu)(y) = sigma y + nu$, we can evaluate $F^(-1)$
at each entry of $y$ as
$
  F^(-1)_i (y) = "Affine"(sigma_i, nu_i)^(-1)(y_i), quad
  sigma_i = D_i^(-1), quad
  nu_i = mu_i + sum_(j < i) B_(i j) (y_j - mu_j).
$

Note that each successive transformation of $y_i$ is a linear combination of previous entries.
Recall $F_i$ transforms $y_i$ so that $F^(-1)_i (y)_i tilde cal(N) (0, 1)$. Thus $B_(i j)$ is the 
coefficient in the regression
$
y_i = Sigma_(j<i) B_(i j) y_j + epsilon_i, epsilon tilde cal(N)(0,1)
$
If $B_(i j) != 0$, then we say that the 
parameter $y_j$ is a _parent_ of parameter $y_i$. These are the variables which affect the conditional
distribution $p(y_i|y_(<i))$. We denote the set of parents of $y_i$ as
$
  P(i) := {j < i : B_(i j) != 0}.
$

Note that $Q_(i j) = 0$ implies $y_i perp y_j | y_(-i j)$, but it does _not_
imply that $y_i perp y_j | y_(< i)$. The former is a weaker condition. As we will
see in a moment, this means
that entries $B_(i j)$ can be nonzero even when $Q_(i j) = 0$.

Thus obtaining the Cholesky factor is an iterative process of marginalizing out the variables.
To get from the joint distribution of $y$ to the marginal distribution of $y_(-d)$, we integrate out the last parameter
$y_d$. The precision of this marginal is the $d-1 times d-1$ Schur complement of $y_d$ in $Q$:
$
  Q' := Q_(< d, < d) - Q_(< d, d) Q_(d, < d) \/ Q_(d d).
$
and the correction term $Q_(< d, d) Q_(d, < d) \/ Q_(d d)$ can only be nonzero for pairs of parameters $y_z, y_w$ that 
both neighboured $y_d$ in $G$. Specifically, for two variables $y_z, y_w$, the marginal precision entry is 
$
 Q'_(z w) = Q_(z w) - Q_(z d) Q_(w d) \/ Q_(d d).
$
If either $Q_(z d)$ or $Q_(w d)$ are zero, then the correction is zero and $Q'_(z w)=Q_(z w)$. 
But if both are connected to $y_d$ in $G$, then $Q'_(z w)$ is nonzero and 
thus $G'$ has an edge between $y_z$ and $y_w$.
If we keep going and integrate out $y_d, y_(d-1),
dots, y_(i+1)$, we get the graph of the marginal of $y_1, dots, y_i$, and the nonzero
edges from $y_i$ to $y_(< i)$ in its associated graph connect its parents:
$
  P(i) = {j < i : (i, j) in E(G) union "fill"}.
$
where _fill_ is the set of edges absent from $E(G)$ but present in the resulting graph. This is exactly the symbolic phase of a
sparse Cholesky factorisation: $L$ is the Cholesky factor of $Q$ with the
parameters eliminated from last to first, and its extra nonzeros are the usual
fill-in.

= Choosing the order

If $Q$ is dense, then $B_(i j)$ will have $d (d-1) \/ 2$ nonzero values. In 
sufficiently large models, this is too many entries for it to be computationally efficient
to use at each MCMC draw. But let us 
consider the case in which it is sparse.
While a fixed $Q$ has a unique $L$, there is no necessary 
ordering of the parameter vector $y$ we must abide by. 
This permits us to seek a permutation $P$ such that $P Q P^T$ has a more sparse $L$ corresponding to it. Another way to think 
about the possible permutations is to think about the different ways to
factorize our multivariate Gaussian distribution. The full joint distribution is
$
p(y_0,y_1,dots,y_d) = p(y_i)p(y_j|y_i)p(y_k|y_j,y_i)...p(y_l|y_(-l))
$ 
for any permutation of $1:d$ we'd like. These permutations correspond to the
different Cholesky factorizations of $P Q P^T$ for different values of $P$. 
The number of nonzero values in the resulting $B$ is heavily dependent upon the 
choice of ordering of this factorization.

A star-shaped graph is the simplest illustration of this phenomenon. Consider a "hub" node 
$h$ that is connected to "leaf" nodes $ell_1, dots, ell_k$, which are not connected to each 
other. If $h$ comes first, we factorize the joint distribution as 
$
p(h)p(ell_1 | h) dots p(ell_k | h).
$
Each consecutive multiplicand is conditioned on only one element. If $h$ comes last, on the other hand,
it is integrated out first. This connects all
the leaves with each other and we get something like
$
p(ell_1)p(ell_2 | ell_1) dots p(ell_k | ell_(1 : k-1))p(h | ell_(1:k)).
$

Here, a leaf $ell_j$ has all earlier leaves as parents,
and we have $k (k-1) \/ 2$ extra non-zero entries in $L$.

#figure(
  fill-figure,
  caption: [
    Sparsity pattern of the triangular factor for a star with $k = 6$ leaves. Row $i$ shows the
    parents of parameter $i$. Black: diagonal and edges of $G$, gray: fill. With the hub first
    there is no fill. With the hub last, integrating it out first connects all leaves, and every
    leaf gets all earlier leaves as parents.
  ],
  placement: auto,
) <fig:fill>

The goal is to find a factorization which minimizes the amount of conditioning required.
This task is optimized by a well-developed theory of sparse Cholesky factorizations.
This example motivates the principle that parameters that 
interact with many others in the precision matrix should come early. Hierarchical scale
parameters are the typical example. We use standard fill-reducing orderings in
nutpie, METIS or AMD, applied to the reversed order. For instance, in the centered
eight schools model, each $theta_j$ is connected to $mu$ and $log tau$, and $mu$ to
$log tau$. With the order $log tau, mu, theta_1, dots, theta_8$ there is no fill
at all: $P(mu) = {log tau}$ and $P(theta_j) = {log tau, mu}$.

The order also decides how sequential the map is. The inverse $F^(-1)$ is always
fully parallelizable across variables, but in evaluating $F$ itself, only variables whose
parents are already known can be computed together. The _level_ of a parameter
is the length of its longest chain of parents, and the number of levels is the
parallel depth of evaluating $F$. Eight schools has three.

We will later see that the order has further consequences in the non-linear
case, where it can also influence how complex the non-linear maps are. For this
reason, nutpie supports overrides, that allow users to force important
hyperparameters to come first in the elimination order, even if it increases
fill-in.

= Nonlinear triangular maps

So far everything was Gaussian, and the map was linear. Triangular transport
maps @ramgraber2026friendlyintroductiontriangulartransport generalize this
construction to arbitrary (within reason) posteriors and nonlinear maps.

In sufficiently large models, dense Q is too many entries for it to be computationally efficient
to use a triangular map at each draw. But for most posterior distributions 
over parameter spaces induced by Bayesian models, the majority of entries $Q_(i j)$ 
are in fact exactly zero due to the model's graphical structure.

Instead of the sparsity pattern of the precision matrix, we now use the
structural sparsity of the Hessian. Two nodes in the graph $G$ are connected, if
the Hessian of $log p_cal(T)$ has a nonzero entry anywhere in parameter space.
This is exactly the Markov network of the model. The concept of fill also
transfers directly @3291125.3309628.

For any absolutely continuous posterior with a given variable order there is
exactly one transformation
$
  F^(-1)(y) = (S_1 (y_1, y_P(1)), dots, S_d (y_d, y_P(d)))
$
that transforms it into a standard normal distribution (todo ref), where $S_i$ is
monotone increasing in its first argument. We split $S_i$ into two parts: a
scalar monotone function $T$, which we call the _transformer_, and a conditioner
$C$ that computes the coefficients of $T$ from the parents:
$
  S_i (y_i, y_P(i)) = T(y_i; C (i, y_P(i))).
$

#figure(
  slice-figure,
  caption: [
    One row of a triangular map, with parent $y_1$ and child $y_2$. Each slice $y_1 = c$ of the
    target (left; ridges are the conditional densities $p(y_2 | y_1 = c)$) gets its own monotone
    transformer (middle, same colour), with coefficients $pi(c)$ chosen by the conditioner. Here the location
    is quadratic in $y_1$, the log-scale linear (a scale skip) and the skewness constant. Every
    slice is mapped to the same standard normal (right).
  ],
  placement: auto,
) <fig:slices>

Depending on the type of transformer we're using, $T$ will be parametrized differently. We will use 
$pi_i$ to refer to the parameters of the transformer acting on $y_i$. In the linear case, the transformer is 
an inverse affine map, and the conditioner is a linear function of the parents:
$
  T_"aff" (y; m, s) = "Affine"(e^s, m)^(-1)(y) = e^(-s) (y - m), \
  C(i, y_P(i)) = (m_i, s_i) = (mu_i + sum_(j in P(i)) b_(i j) (y_j - mu_j), -log d_i).
$

In the following, we assume several conditioners $C_k$ whose outputs add
together to give the transformer coefficients,
$pi_i = sum_k C_k (i, y_P(i))$.

#figure(
  conditioner-diagram,
  caption: [
    The conditioner computes the transformer coefficients $pi_i$ of row $i$ as a sum of
    constants, a location skip (only $m_i$), a scale skip (only $ell_i$) and an MLP (all
    coefficients). The transformer then maps $y_i$ to $x_i$.
  ],
  placement: auto,
) <fig:conditioner>

= Choosing the transformer and conditioner

We can control how expressive the preconditioner is by making choices about
the transformer and the conditioner.

We support four transformers: The simplest is to just stick with affine. With a
conditioner that is expressive enough, this can already capture a lot of
structure, but long or asymmetric tails are often a problem. We extend it with
the sinh-arcsinh family (`sas`, `asymmetric_sas`, `tangent_sas`), which adds
skewness and tail-weight coefficients. Each transformer keeps a location and
a scale parameter.

A single `sas` layer is a smooth, monotone map built by applying `asinh`,
affinely changing its output, and applying `sinh` again. In the generative
direction, from an adapted value $x$ to a target value $y$, it is
$
  T_"sas" (y; pi) := T(y; m, s, alpha, beta, nu) = m + 2 s / gamma sinh(gamma "asinh"((x - nu) / 2) + 2 log delta), \
  gamma = exp("asinh"(alpha)), quad delta = exp("asinh"(beta)), quad
  s = exp(kappa "asinh"(sigma / kappa)).
$
Here $m$ and $nu$ are output and input shifts, $s$ is a positive scale, $gamma$
controls tail weight, and $delta$ controls skewness. $kappa$ is a fixed hyperparameter 
that prevents exponential blowup of the scale for large inputs. By
default, $kappa = 3$. $T_"sas"$ is monotone in $y$, and setting all coefficients to zero gives 
the identity, $T(y) = y$. Stacking `sas` layers composes these monotone shape changes. 

`asymmetric_sas` allows different tail-weight parameters on either side of a center, while `tangent_sas`
uses an alternative centered parameterization of skew and tail weight.

The conditioner $C$ computes $pi_i$ as a function of $y_P(i)$. $C$ 
can take three forms: it can be a constant, it can be a linear function of $y_P(i)$, or it can be 
a small Multi-Layer Perceptron (MLP). The linear function can be split into a location skip and a scale
skip, which are linear functions of the parents that add to the location parameters $m$ and the 
log-scale coefficients $s$, respectively.

All the pieces have their own ridge penalties, and the MLPs start with outputs
close to zero. The first fits of a new flow only use the sparse linear part, and
later fits add the rest, starting from the identity in those directions.

= Optimisation

Finding a stable way to optimize these maps was the main challenge of this
method.

During a warmup window we have a set of draws $y^((k))$ and corresponding scores
$beta^((k))$, and we want to fit the map $F_theta$ to minimize the estimate of
the Fisher divergence
$
  hat(D)_F (p_cal(A) \| q) =
  1 / N sum_k norm(alpha^((k)) + x^((k)))^2
  = 1 / N sum_k norm(r^((k)))^2,
  quad r^((k)) = alpha^((k)) + x^((k)),
$
where
$
  alpha^((k)) = partial_x log p_cal(A)(x^((k)))
  = J_F (x)^top (beta^((k)) - g^((k))),
  quad
  g = partial_y log abs(det J_(F^(-1))(y^((k))))
$


The parameters of the conditioners in $F$ can be optimized with first order
methods like Adam or L-BFGS, but they often tend to stall long before attaining a
good minimum. But we can make more use of the problem structure: on the adapted
space we have the metric of the standard normal, which we also use to define the
Hamiltonian. The pullback of that to the parameters of $F$ gives us a natural
metric on the parameter space. Since our objective is a non-linear least squares
problem, the Gauss–Newton approximation of the Hessian is exactly that metric.
This motivates the use of Levenberg–Marquardt to make use of second order
information. Even for moderate problem sizes, the full Gauss–Newton matrix is
too large to store, so we use conjugate gradients to solve the linear system in
each step. The Gauss-Newton matrix has a natural block structure, where all
parameters that belong to the conditioners of one posterior variable form a
block. The blocks are small enough to store, and we use them as a preconditioner
for the conjugate gradient solve.

= Implementation

The loss function itself already contains the Jacobian of $F$, so that gradients
of the loss with respect to the parameters of $F$ use second order information.
As the loss function also makes heavy use of ragged arrays, it is not well-suited
to current autodiff frameworks like Jax.

We used a combination of hand-written Jax code as reference and partially-LLM
generated code for the derivatives in Rust. This allowed us reasonably quick
iteration with verifiable results, but also decent run-time performance.

To speed up the optimization we also made use of several ideas. The cost and
parallelizability of $F$ depends heavily on the direction of evaluation:
$F^(-1)$ (i.e., the map from the target space to the adapted space) can be
evaluated fully in parallel. $F$ is at least partially sequential in nature. The
evaluation of the residuals involves both directions: We need to map the
posterior draws from the target space to the adapted space, and apply the
transposed jacobian of $F$ to the scores. To avoid the full cost of the
evaluation of $F$, we compute the sparse jacobian $J_(F^(-1))$ during the pass
through $F^(-1)$. Since $J_F = J_(F^(-1))^(-1)$, the backward pass then only
needs to solve a sparse triangular linear system, which is much faster than a
full $F$ evaluation.

We then need vector jacobian products and jacobian vector products of this
residual evaluation. In addition, we need the diagonal blocks of the full
Gauss-Newton matrix.

todo: mention Takahashi's equation etc

= The sparsity structure

todo Explain how we get the sparsity. structural program analysis for jax,
hessian vector autodiff probes with bloom filter for stan.

== Typical sparsity patterns

todo: what if the posterior is not sparse? We are allowed to lie about
the sparsity. This is a common method in spatial models, but here it doesn't
affect the posterior draws, only the efficiency of the sampler.

We need model specific information about the model, for instance
the spatial distance between points that correspond to parameters.

= Evaluation (llm written)

We compare the triangular flow adaptation (`flow`) with nutpie's default
diagonal mass matrix adaptation (`diag`) on 24 models with 3 to 2907
parameters: 23 from posteriordb and a stochastic volatility model written in
PyMC. Most of them are the models we excluded from the evaluation of the linear
preconditioners in @seyboldt2026preconditioninghamiltonianmontecarlo, because
none of the samplers we compared there converged on them. We did not pick the
models by how well the flow does on them, to avoid cherry-picking, and the set
contains several models that no adaptation of a single map can fix, like
multimodal mixtures.

Each model is sampled with 4 chains and 3000 warmup draws, once with NUTS
(maximum tree depth 10) and once with WALNUTS (maximum tree depth 6, up to 8
step size halvings), all with the exact normal trajectory from @fig:split, and
a single seed per configuration. All runs are on a 12 core AMD EPYC (Zen 5)
machine (Scaleway STANDARD3-X12C-48G). We report the minimum bulk ESS over all
parameters, divided either by the total number of gradient evaluations
including warmup, or by the total wall time of sampling including the flow fits
(@fig:bench). We count a run as converged if the maximum $hat(R)$ over all
parameters is at most 1.01.

#figure(
  bench-figure,
  caption: [
    Minimum bulk ESS per 1000 gradient evaluations (left) and per second of wall
    time (right), both including warmup. Each model has a row for WALNUTS with
    maximum tree depth 6 (upper) and NUTS with maximum tree depth 10 (lower), and
    the number in brackets is its dimension. Hollow markers are runs with
    $hat(R) > 1.01$, whose ESS is not trustworthy.
  ],
  placement: auto,
) <fig:bench>

*Reliability.* With diagonal adaptation 12 of the 48 runs converge, with the
flow 29. Every run that converges with the diagonal mass matrix also converges
with the flow. Of the 19 runs where the flow fails, 10 are on models it cannot
be expected to fix: the three mixture models, which are multimodal, the
motorcycle splines model, and the Poisson GLMM, where both adaptations diverge
on every draw with WALNUTS. Eight of the other nine miss the threshold narrowly,
with $hat(R)$ between 1.010 and 1.035, and only the motorcycle GP with WALNUTS
is clearly not converged ($hat(R) = 1.13$). On several models the flow turns a
sampler that does not mix at all into a usable one: on pilots, the UK drivers
state space model, diamonds, election88 and stochastic volatility the diagonal
mass matrix ends with an ESS between 5 and 25 in at least one configuration,
while the flow converges in at least one configuration with an ESS between 700
and 4700.

*Cost per gradient.* In the 29 converged flow runs the flow gives between 2 and
almost 3000 times the ESS per gradient of the diagonal mass matrix, with a
median of 34. After adaptation a draw costs 3 to 11 gradient evaluations with
the flow, compared to up to 745 with the diagonal mass matrix, and because
trajectories become short early in warmup, the flow also uses fewer gradient
evaluations during warmup in 43 of the 48 runs, despite the additional draws
the fits need.

*Wall time.* The gain per gradient is paid for with the time it takes to fit the
flow. In the converged flow runs the median gain in ESS per second is a factor
of 5.7, but in 8 of the 29 the flow is slower. On small models with cheap
gradients the fits dominate: on non-centred eight schools and surgical the
flow runs take under a second, but diagonal adaptation is done in about 0.1
seconds. The most expensive case is the hierarchical 2PL model on the SAT data,
whose 669 parameters have about 39000 edges in $G$. Diagonal adaptation already
converges there with NUTS in 36 seconds, while the flow takes about 20 minutes.
On the harder models the flow is far ahead: up to 490 times the ESS per second
on diamonds, 30 to 290 times on election88, where the flow is also faster in
absolute terms, and 45 to 160 times on stochastic volatility.

*Centring.* With the flow, the centred eight schools parametrization is sampled
reliably, with an ESS per gradient within a factor of 1.6 of the non-centred
one. The sparse parents of each $theta_j$ (only $mu$ and $log tau$) are enough
for the conditioner to capture the funnel. The same holds for the centred radon
model with varying slopes, which converges with the flow in both
configurations, but not with the diagonal mass matrix.

*Divergences.* With WALNUTS the flow runs only diverge on the Poisson GLMM, the
motorcycle splines and the collapsing Gaussian mixture, none of which converge.
With NUTS the flow runs diverge on 19 of the 24 models, also in 12 of the
converged runs, for instance 287 times on election88 and 132 times on pilots.
WALNUTS, which adapts the step size within a trajectory, seems to be the better
match for the flow.

*Variability.* The diagonal adaptation is reproducible, but the flow fits are
not: diamonds with NUTS gives an ESS of 2218 in an earlier run with the same
settings and 1102 here, and the UK drivers model with NUTS 58 and 737. With a
single seed per configuration the numbers above should be read as orders of
magnitude.

todo: which models differ from the excluded set of the previous paper; number
of posterior draws; does wall time include JAX compilation for the stochastic
volatility model?


#bibliography("references.bib")
