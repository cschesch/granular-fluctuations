"""Factor-count tests through one unit-invariant numerical implementation.

Gaussian LR uses T; Hayakawa corrected RLS follows the 2019 n=T-1 convention.
ADF minimizes the original empirical-moment quadratic criterion. Correlation
scaling and Cholesky whitening are algebraic preconditioning, not regularization.
Nonnegative uniquenesses are optimized directly, never through log variances.
ML and ADF use deterministic multistarts; ADF also uses feasible nested warm
starts. Failed numerical checks yield unavailable p-values, never an ML-moment
fallback mislabeled as a minimized ADF statistic. No ridge or pseudoinverse is
used to make an unavailable test reportable.

The public entry point is factor_rank_tests. Helpers are shared by its tests.
Chi-square references remain nominal under iid/regularity assumptions. Values
at the Ledermann bound denote censoring, and nonmonotone decisions are retained.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve_triangular
from scipy.optimize import minimize, least_squares, lsq_linear
from scipy.stats import chi2

MAX_M_FOR_J_TEST = 10
METHODS = ('gaussian_lr','hayakawa_rls','adf_j')

def j_test_reportable(m: int, t: int | None = None) -> bool:
    """Whether the ordinary distribution-free J weight is estimable."""
    m = int(m)
    enough_observations = t is None or int(t) - 1 >= m * (m + 1) // 2
    return m <= MAX_M_FOR_J_TEST and enough_observations

def factor_rank_ledermann(n: int) -> int:
    """Ledermann bound: largest rank whose factor model has df >= 0."""
    return int(n + 0.5 * (1.0 - np.sqrt(8 * n + 1)))

def factor_rank_max_testable(n: int) -> int:
    """Largest rank with a non-degenerate chi-square test, i.e. df > 0.

    This is the Ledermann bound itself whenever df is strictly positive there,
    and one rank below it when the bound is exactly saturated (df = 0, as at
    N = 10 and N = 45).  df falls by n - r as r increases, so it is strictly
    decreasing over the admissible range and the search below is well posed.
    """
    ledermann = factor_rank_ledermann(n)
    return ledermann if factor_rank_degrees_of_freedom(n, ledermann) > 0 else ledermann - 1

def factor_rank_degrees_of_freedom(n: int, r: int) -> int:
    """Chi-square degrees of freedom for an N-variable rank-r factor-analysis model."""
    p_full = n * (n + 1) // 2
    p_r = n * r + n - r * (r - 1) // 2
    return int(p_full - p_r)


def profile_fit(s: np.ndarray, psi: np.ndarray, r: int):
    """Exact loading profile conditional on positive uniquenesses."""
    root = np.sqrt(psi)
    eig, vec = eigh(s / np.outer(root, root), check_finite=False)
    loading = (root[:, None] * vec[:, -r:] * np.sqrt(np.maximum(eig[-r:] - 1, 0))) if r else np.empty((len(psi), 0))
    fitted = loading @ loading.T + np.diag(psi)
    inv = np.linalg.inv(fitted)
    value = np.linalg.slogdet(fitted)[1] - np.linalg.slogdet(s)[1] + np.trace(inv @ s) - len(psi)
    gradient = np.diag(inv - inv @ s @ inv)
    return float(value), gradient, loading, fitted

def fit_rank(s: np.ndarray, r: int, starts: int = 32, floor: float = 1e-8):
    """Deterministic boundary-aware multistart profile ML on a correlation scale.

    Starts have a stable prefix: four fixed uniqueness levels, then alternating
    uniform and log-uniform uniqueness vectors. The latter cover boundary basins
    which variance-scale uniform starts can miss. Near-equivalent objective
    values are resolved by optimizer success and Fisher-scaled stationarity.
    """
    m = len(s)
    scale = np.sqrt(np.diag(s))
    corr = s / np.outer(scale, scale)
    solutions = []
    if r == 0:
        psi = np.diag(corr).copy()
    else:
        rng = np.random.default_rng(20261102 + 100 * m + r)
        guesses = [np.full(m, value) for value in (.5, .1, .01, .001)]
        for j in range(max(int(starts)-4, 0)):
            guess = rng.uniform(.02, .95, m) if j % 2 == 0 else np.exp(rng.uniform(np.log(1e-6), np.log(.95), m))
            guesses.append(guess)
        for guess in guesses:
            try:
                solution = minimize(
                    lambda p: profile_fit(corr, p, r)[:2], guess, jac=True,
                    method="L-BFGS-B", bounds=[(floor, 1.)] * m,
                    options={"maxiter": 5000, "ftol": 1e-14, "gtol": 1e-9, "maxls": 50},
                )
                if np.isfinite(solution.fun):
                    solutions.append(solution)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                continue
        if not solutions:
            raise RuntimeError(f"No finite profile ML solution at M={m}, r={r}.")

    def assess(candidate_psi):
        value, gradient, loading, fitted = profile_fit(corr, candidate_psi, r)
        projected = gradient.copy()
        projected[(candidate_psi <= floor * 1.01) & (gradient > 0)] = 0
        projected[(candidate_psi >= 1 - 1e-9) & (gradient < 0)] = 0
        # sqrt(expected information) for variance coordinate i is proportional
        # to (Sigma^-1)_ii. Normalize the projected score by this quantity; the
        # raw score is retained separately. This avoids dependence on curvature.
        information_scale = np.maximum(np.diag(np.linalg.inv(fitted)), np.finfo(float).tiny)
        relative = float(np.max(np.abs(projected) / information_scale))
        return value, projected, relative, loading, fitted

    if r:
        minimum = min(solution.fun for solution in solutions)
        tolerance = max(1e-10, abs(minimum)*1e-10)
        near = [solution for solution in solutions if solution.fun <= minimum+tolerance]
        evaluated = [(solution, assess(solution.x)) for solution in near]
        best, assessment = min(evaluated, key=lambda item: (not item[0].success, item[1][2], item[1][0]))
        if not best.success or assessment[2] > 1e-6:
            try:
                polished = minimize(lambda p: profile_fit(corr,p,r)[:2], best.x,
                    jac=True, method="L-BFGS-B", bounds=[(floor,1.)]*m,
                    options={"maxiter":5000,"ftol":1e-12,"gtol":1e-9,"maxls":100})
                if np.isfinite(polished.fun) and polished.fun <= minimum+tolerance:
                    solutions.append(polished)
                    evaluated.append((polished,assess(polished.x)))
                    best, assessment = min(evaluated,key=lambda item:(not item[0].success,item[1][2],item[1][0]))
            except (np.linalg.LinAlgError,ValueError,FloatingPointError):
                pass
        psi = best.x
    else:
        assessment = assess(psi)
    value, projected, relative, loading, fitted = assessment
    success = bool(best.success) if solutions else True
    diagnostics = {
        "boundary_fit": bool(psi.min() <= max(10 * floor, 1e-6)),
        "min_uniqueness_fraction": float(psi.min()),
        "ml_projected_gradient": float(np.max(np.abs(projected))),
        "ml_relative_projected_gradient": relative,
        "ml_converged": bool(success and relative <= 1e-6),
        "ml_optimizer_success": success,
        "ml_optimizer_message": str(best.message) if solutions else "diagonal closed form",
        "ml_starts": len(solutions),
        "ml_starts_at_best": int(sum(abs(solution.fun - value) < 1e-7 for solution in solutions)),
    }
    return fitted * np.outer(scale, scale), loading * scale[:, None], psi * scale**2, diagnostics

def statistics(s: np.ndarray, fitted: np.ndarray, multiplier: int):
    """Gaussian LR and RLS via symmetric whitening."""
    chol = np.linalg.cholesky(fitted)
    whitened = np.linalg.solve(chol, s)
    whitened = np.linalg.solve(chol, whitened.T).T
    eigen = np.linalg.eigvalsh((whitened + whitened.T) / 2)
    if np.min(eigen) <= 0:
        raise np.linalg.LinAlgError("Whitened sample covariance is not positive definite.")
    # log1p avoids cancellation close to an exact covariance fit.
    delta = eigen - 1
    lr = multiplier * np.sum(delta - np.log1p(delta))
    rls = multiplier / 2 * np.sum(delta**2)
    return float(max(lr, 0)), float(max(rls, 0))

def duplication_matrix(m: int):
    tri = np.triu_indices(m)
    d = np.zeros((m * m, len(tri[0])))
    for k, (i, j) in enumerate(zip(*tri)):
        d[i + m * j, k] = 1
        d[j + m * i, k] = 1
    return d

def factor_jacobian(loading: np.ndarray):
    """Derivative of vech(LL'+diag(psi)), using raw psi coordinates."""
    m, r = loading.shape
    ii, jj = np.triu_indices(m)
    g = np.zeros((len(ii), m * r + m))
    for k, (i, j) in enumerate(zip(ii, jj)):
        for a in range(m):
            for b in range(r):
                g[k, a*r+b] = (loading[j,b] if i == a else 0) + (loading[i,b] if j == a else 0)
        if i == j:
            g[k,m*r+i] = 1
    return g

def residual_metric(fitted: np.ndarray, loading: np.ndarray, r: int):
    """Return B with BB'=U; identify the tangent by removing loading rotations."""
    m = len(fitted)
    duplication = duplication_matrix(m)
    inv = np.linalg.inv(fitted)
    w = .5 * duplication.T @ np.kron(inv, inv) @ duplication
    chol = np.linalg.cholesky((w + w.T) / 2)
    g = factor_jacobian(loading)
    weighted = chol.T @ g
    norms = np.linalg.norm(weighted, axis=0)
    weighted = weighted[:, norms > 0] / norms[norms > 0]
    left, singular, _ = np.linalg.svd(weighted, full_matrices=False)
    rank = int(np.count_nonzero(singular > singular[0] * 1e-9))
    expected = m*r + m - r*(r-1)//2
    diagnostics = {"tangent_rank": rank, "expected_tangent_rank": expected,
                   "residual_df": len(duplication.T) - rank}
    if rank != expected:
        raise ValueError(f"singular tangent: rank {rank}, expected {expected}")
    residual = np.eye(len(duplication.T)) - left[:,:rank] @ left[:,:rank].T
    factor = chol @ residual
    diagnostics["projection_error"] = float(np.linalg.norm(residual @ residual - residual))
    return factor, w, diagnostics

def trace_estimates(y: np.ndarray):
    """a1 and the bias-corrected a2 in Hayakawa (2019), equation (19)."""
    n = len(y)
    if n < 4:
        raise ValueError("Corrected trace needs at least four observations.")
    y = y - y.mean(axis=0, keepdims=True)
    h = y.T @ y
    tr_h = float(np.trace(h))
    tr_h2 = float(np.sum(h*h))
    tr_d2 = float(np.sum(np.sum(y*y,axis=1)**2))
    return {
        "a1": tr_h/(n-1),
        "a2": tr_h2/(n-1)**2,
        "a2c": ((n-2)*(n-1)*tr_h2 - n*(n-1)*tr_d2 + tr_h**2)/(n*(n-1)*(n-2)*(n-3)),
    }

def adf_residual(theta, s, whitener, r):
    m = len(s)
    loading = np.asarray(theta[:m*r]).reshape(m,r)
    psi = np.asarray(theta[m*r:])
    return whitener @ (s-loading@loading.T-np.diag(psi))[np.triu_indices(m)]

def adf_jacobian(theta, s, whitener, r):
    m = len(s)
    loading = np.asarray(theta[:m*r]).reshape(m,r)
    return -whitener @ factor_jacobian(loading)

def scaled_problem(x):
    x = np.asarray(x,float)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('ADF expects a finite T x M array.')
    t,m = x.shape
    q = m*(m+1)//2
    if t-1 < q:
        raise ValueError(f'ADF unavailable: T-1={t-1} < M(M+1)/2={q}.')
    raw = x-x.mean(axis=0,keepdims=True)
    scale = raw.std(axis=0,ddof=1)
    if not np.all(scale>0):
        raise ValueError('ADF unavailable: a grouped series has zero variance.')
    z = raw/scale
    s = np.cov(z,rowvar=False,ddof=1)
    tri = np.triu_indices(m)
    moments = z[:,tri[0]]*z[:,tri[1]]
    omega = np.cov(moments,rowvar=False,ddof=1)
    if np.linalg.matrix_rank(omega)<q:
        raise np.linalg.LinAlgError('ADF moment covariance is rank deficient.')
    chol = np.linalg.cholesky((omega+omega.T)/2)
    whitener = solve_triangular(chol,np.eye(q),lower=True)
    raw_moments = raw[:,tri[0]]*raw[:,tri[1]]
    return dict(t=t,m=m,scale=scale,s=s,omega=omega,whitener=whitener,
                raw_s=np.cov(raw,rowvar=False,ddof=1),
                raw_inv_omega=np.linalg.inv(np.cov(raw_moments,rowvar=False,ddof=1)),
                omega_condition=float(np.linalg.cond(omega)))

def projected_kkt(theta, residual, jacobian, m, r, numerical_floor=1e-8):
    """Scale-free first-order diagnostic, with lower-bound KKT projection."""
    gradient = jacobian.T@residual
    projected = gradient.copy()
    # On a nonnegative uniqueness bound, positive gradient is KKT-consistent.
    psi = np.asarray(theta[m*r:])
    active = (psi <= 1e-8) & (gradient[m*r:] > 0)
    projected[m*r:][active] = 0
    column_norm = np.linalg.norm(jacobian,axis=0)
    denominator = np.maximum(column_norm,1e-12)*max(float(np.linalg.norm(residual)),numerical_floor)
    relative = float(np.max(np.abs(projected)/denominator))
    return {'relative_projected_gradient':relative,
            'absolute_projected_gradient':float(np.max(np.abs(projected))),
            'raw_gradient_infinity_norm':float(np.max(np.abs(gradient)))}

def _candidate(theta, problem, r, *, success, source, nfev, message):
    s,w,m,t = problem['s'],problem['whitener'],problem['m'],problem['t']
    residual = adf_residual(theta,s,w,r)
    jacobian = adf_jacobian(theta,s,w,r)
    # The floor only treats fits at numerical residual precision as exact fits.
    floor = np.sqrt(np.finfo(float).eps)*max(1.,float(np.linalg.norm(w@s[np.triu_indices(m)])))
    diagnostic = projected_kkt(theta,residual,jacobian,m,r,numerical_floor=floor)
    return {'theta':np.asarray(theta,float).copy(),'J':float(t*(residual@residual)),
            'optimizer_success':bool(success),'source':source,'nfev':int(nfev),
            'message':str(message),**diagnostic}

def _refine(candidate, problem, r, max_nfev):
    sol = least_squares(adf_residual,candidate['theta'],jac=adf_jacobian,
        args=(problem['s'],problem['whitener'],r),
        bounds=(np.r_[np.full(problem['m']*r,-np.inf),np.zeros(problem['m'])],np.inf),
        method='trf',x_scale='jac',max_nfev=max_nfev,
        ftol=1e-13,xtol=1e-13,gtol=1e-12)
    return _candidate(sol.x,problem,r,success=sol.success,source=candidate['source']+'+refined',
                      nfev=sol.nfev,message=sol.message)

def fit_adf_grid(x, ml_fits=None, starts=12, max_nfev=5000, kkt_tol=1e-5):
    """Fit every positive-df rank; return rank table and original-unit fits.

    ``ml_fits`` maps r to loading/uniqueness in original units (optional).
    The best feasible objective is retained even if its convergence diagnostic
    fails. Such a row has adf_converged=False and status='not_converged'; callers
    must not substitute its value as if it were a certified optimized test.
    """
    problem = scaled_problem(x)
    m,t,s,w = problem['m'],problem['t'],problem['s'],problem['whitener']
    scale = problem['scale']
    tri = np.triu_indices(m)
    rows,fits = [],{}
    previous = None
    for r in range(factor_rank_max_testable(m)+1):
        rng = np.random.default_rng(20261125+100*m+r)
        candidates=[]
        if r==0:
            design=np.zeros((len(tri[0]),m))
            design[np.flatnonzero(tri[0]==tri[1]),np.arange(m)]=1
            sol=lsq_linear(w@design,w@s[tri],bounds=(0,np.inf),tol=1e-13,max_iter=10000,lsmr_tol=1e-14)
            candidates.append(_candidate(sol.x,problem,r,success=sol.success,source='convex_diagonal',nfev=sol.nit,message=sol.message))
        else:
            guesses=[]
            if ml_fits is not None and r in ml_fits:
                supplied=ml_fits[r]
                loading=np.asarray(supplied['loading'])/scale[:,None]
                psi=np.asarray(supplied['uniqueness'])/scale**2
            else:
                _,loading,psi,_=fit_rank(s,r,starts=12)
            psi=np.maximum(psi,1e-12)
            guesses.append(('ML',np.r_[loading.ravel(),psi]))
            # A deterministic spectral initialization and alternative perturbations.
            if previous is not None:
                old_loading=previous['theta'][:m*(r-1)].reshape(m,r-1)
                old_psi=previous['theta'][m*(r-1):]
                exact=np.r_[np.column_stack([old_loading,np.zeros(m)]).ravel(),old_psi]
                candidates.append(_candidate(exact,problem,r,success=False,source='nested_exact',nfev=0,message='feasible upper bound only'))
                for amplitude in [.01,.08]:
                    new=np.column_stack([old_loading,rng.normal(0,amplitude,m)])
                    guesses.append(('nested_perturbed',np.r_[new.ravel(),np.maximum(old_psi,1e-12)]))
            while len(guesses)<max(int(starts),4):
                amplitude=[.03,.08,.2,.5][len(guesses)%4]
                new_loading=loading+rng.normal(0,amplitude,loading.shape)
                new_psi=np.maximum(psi+rng.normal(0,min(amplitude,.1),psi.shape),1e-8)
                guesses.append(('ML_perturbed',np.r_[new_loading.ravel(),new_psi]))
            for source,guess in guesses:
                try:
                    sol=least_squares(adf_residual,guess,jac=adf_jacobian,args=(s,w,r),
                        bounds=(np.r_[np.full(m*r,-np.inf),np.zeros(m)],np.inf),
                        method='trf',x_scale='jac',max_nfev=max_nfev,
                        ftol=1e-12,xtol=1e-12,gtol=1e-11)
                    candidate=_candidate(sol.x,problem,r,success=sol.success,source=source,nfev=sol.nfev,message=sol.message)
                    if np.isfinite(candidate['J']):candidates.append(candidate)
                except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                    continue
        if not candidates:
            raise RuntimeError(f'No finite feasible ADF candidate at rank {r}.')
        best=min(candidates,key=lambda v:v['J'])
        # Tighten termination for the best basin before declaring nonconvergence.
        if r>0 and (not best['optimizer_success'] or best['relative_projected_gradient']>kkt_tol):
            refined=_refine(best,problem,r,max_nfev*2)
            candidates.append(refined)
            # Refined objective may differ by roundoff; prefer its better KKT
            # when the original and refined objectives are effectively identical.
            minimum=min(c['J'] for c in candidates)
            near=[c for c in candidates if c['J']<=minimum+max(1e-8,abs(minimum)*1e-10)]
            best=min(near,key=lambda c:(not c['optimizer_success'],c['relative_projected_gradient'],c['J']))
        theta=best['theta']
        l=theta[:m*r].reshape(m,r)
        psi=theta[m*r:]
        fitted=(l@l.T+np.diag(psi))*np.outer(scale,scale)
        residual=(problem['raw_s']-fitted)[tri]
        direct=float(t*(residual@problem['raw_inv_omega']@residual))
        verified=bool(abs(direct-best['J'])<=max(1e-4,abs(best['J'])*1e-5))
        positive_psi=np.maximum(psi,1e-10)
        positive_residual=adf_residual(np.r_[l.ravel(),positive_psi],s,w,r)
        positive_J=float(t*(positive_residual@positive_residual))
        converged=bool(best['optimizer_success'] and best['relative_projected_gradient']<=kkt_tol and verified)
        df=factor_rank_degrees_of_freedom(m,r)
        values=np.array([c['J'] for c in candidates if c['source']!='nested_exact'])
        agreement=float(max(1e-6,abs(best['J'])*1e-7))
        monotone=previous is None or best['J']<=previous['J']+max(1e-7,abs(previous['J'])*1e-9)
        if not monotone:
            raise RuntimeError('Nested ADF objectives increased despite a feasible nested candidate.')
        rows.append({'r':r,'df':df,'J':best['J'],'pvalue_J':float(chi2.sf(best['J'],df)),
            'crit':float(chi2.ppf(.95,df)),'reject_J':bool(best['J']>chi2.ppf(.95,df)),
            'adf_gmm_error':best['relative_projected_gradient'],
            'gmm_error':best['relative_projected_gradient'],
            'adf_gmm_status':'ok' if converged else 'not_converged',
            'gmm_status':'ok' if converged else 'not_converged',
            'adf_converged':converged,'optimizer_success':best['optimizer_success'],
            'absolute_projected_gradient':best['absolute_projected_gradient'],
            'raw_gradient_infinity_norm':best['raw_gradient_infinity_norm'],
            'kkt_tolerance':kkt_tol,'n_starts':len(values),'n_starts_at_best':int(np.sum(values<=best['J']+agreement)),
            'best_start':best['source'],'max_nfev_used':max(c['nfev'] for c in candidates),
            'optimizer_message':best['message'],'omega_condition':problem['omega_condition'],
            'raw_scale_J':direct,'raw_scale_verified':verified,'positive_uniqueness_J':positive_J,
            'boundary_fit':bool(psi.min()<=1e-6),'min_uniqueness_fraction':float(psi.min()),
            'loading_rank':int(np.linalg.matrix_rank(l)) if r else 0,
            'nested_objective_monotone':monotone})
        fits[r]={'loading':l*scale[:,None],'uniqueness':psi*scale**2,
                 'fitted_covariance':fitted,'theta_scaled':theta.copy()}
        previous=best
    return pd.DataFrame(rows),fits

def summarize(meta, table, method, alpha=.05):
    table = table.sort_values('r')
    p = table[f'pvalue_{method}'].to_numpy(float)
    ranks = table.r.to_numpy(int)
    bound = factor_rank_ledermann(int(meta['M']))
    valid = np.isfinite(p)
    accepted = valid & (p >= alpha)
    all_rejected = bool(valid.all() and not accepted.any())
    nonmonotone = False
    optimizer_warning = False
    status = 'ok'
    if accepted.any():
        index = int(np.flatnonzero(accepted)[0])
        count = int(ranks[index])
        if not valid[:index].all():
            count, status = np.nan, 'unavailable_lower_rank'
        nonmonotone = bool((valid[index+1:] & (p[index+1:] < alpha)).any())
        if method == 'adf_j':
            optimizer_warning = not bool(table.iloc[index].get('adf_converged', False))
    elif all_rejected:
        count = bound
    else:
        count, status = np.nan, 'unavailable'
    return {**meta, 'method': method, 'factor_count': count,
            'all_ranks_rejected': all_rejected, 'nonmonotone': nonmonotone,
            'optimizer_warning': optimizer_warning,
            'status': status, 'ledermann_bound': bound,
            'ranks_with_unavailable_pvalue': ','.join(map(str,ranks[~valid])),
            'max_testable_rank': int(ranks.max()), 'alpha': alpha}

def factor_rank_tests(x, alpha=.05, *, ml_starts=128, adf_starts=64,
                      max_nfev=5000, progress_label=None):
    """Return rank-level statistics and summaries for LR, Hayakawa RLS, ADF J.

    Numerical fits are in table.attrs['fits']; summary['tests'] records each
    method's availability/censoring independently. Existing LR/J summary aliases
    are retained for the application pipeline. No cached result is read here.
    """
    x=np.asarray(x,float)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError('Expected finite T x M grouped observations.')
    t,m=x.shape
    if m!=10:
        raise ValueError('Factor-count application tests require M=10; never reduce M for ADF availability.')
    if not 0<alpha<1:
        raise ValueError('alpha must be between zero and one.')
    centered=x-x.mean(axis=0,keepdims=True)
    sigma=np.cov(centered,rowvar=False,ddof=1)
    if np.linalg.matrix_rank(sigma)<m:
        raise ValueError('Sample covariance is singular at the requested M=10.')
    np.linalg.cholesky(sigma)
    scales=np.sqrt(np.diag(sigma))
    z=centered/scales
    tri=np.triu_indices(m)
    moments=z[:,tri[0]]*z[:,tri[1]]
    rows,ml_fits=[],{}
    for r in range(factor_rank_max_testable(m)+1):
        df=factor_rank_degrees_of_freedom(m,r)
        fitted,loading,psi,diagnostics=fit_rank(sigma,r,starts=ml_starts)
        lr,rls=statistics(sigma,fitted,t)
        row=dict(r=r,df=df,gaussian_lr=lr,gaussian_rls=rls,
                 hayakawa_rls=np.nan,pvalue_gaussian_lr=np.nan,
                 pvalue_hayakawa_rls=np.nan,crit_gaussian_lr=float(chi2.ppf(1-alpha,df)),
                 crit_hayakawa_rls=np.nan,adf_j=np.nan,pvalue_adf_j=np.nan,
                 crit_adf_j=float(chi2.ppf(1-alpha,df)),
                 a1=np.nan,a2=np.nan,a2c=np.nan,effective_df=np.nan,
                 correction_status='unavailable',**diagnostics)
        if diagnostics['ml_converged']:
            row['pvalue_gaussian_lr']=float(chi2.sf(lr,df))
            try:
                b,_,tangent=residual_metric(fitted/np.outer(scales,scales),loading/scales[:,None],r)
                trace=trace_estimates(moments@b)
                row.update(tangent); row.update(trace)
                if trace['a1']>0 and trace['a2c']>0:
                    eff=trace['a1']**2/trace['a2c']
                    statistic=trace['a1']/trace['a2c'] * rls*(t-1)/t
                    row.update(hayakawa_rls=statistic,effective_df=eff,
                               pvalue_hayakawa_rls=float(chi2.sf(statistic,eff)),
                               crit_hayakawa_rls=float(chi2.ppf(1-alpha,eff)),correction_status='ok')
                else:
                    row['correction_status']='nonpositive trace estimate'
            except (ValueError,np.linalg.LinAlgError,FloatingPointError) as error:
                row['correction_status']=str(error)
        else:
            row['correction_status']='ML stationarity check failed'
        rows.append(row)
        ml_fits[r]=dict(fitted_covariance=fitted,loading=loading,uniqueness=psi)
    table=pd.DataFrame(rows)
    adf_fits={}; adf_reason=''
    try:
        adf_table,adf_fits=fit_adf_grid(x,ml_fits,starts=adf_starts,max_nfev=max_nfev)
        for adfrow in adf_table.to_dict('records'):
            index=table.index[table.r==adfrow['r']][0]
            for key,value in adfrow.items():
                if key not in ('r','df','J','pvalue_J','crit','reject_J'):
                    if key not in table:
                        table[key]=pd.Series([None]*len(table), dtype=object)
                    table.loc[index,key]=value
            table.loc[index,'adf_candidate_J']=adfrow['J']
            if adfrow['adf_converged']:
                table.loc[index,'adf_j']=adfrow['J']
                table.loc[index,'pvalue_adf_j']=float(chi2.sf(adfrow['J'],adfrow['df']))
    except (ValueError,np.linalg.LinAlgError) as error:
        adf_reason=str(error)
        table['adf_converged']=False
        table['adf_gmm_status']=adf_reason
    for method in METHODS:
        p=table['pvalue_'+method]
        table['reject_'+method]=[bool(value<alpha) if np.isfinite(value) else None for value in p]
    tests={}
    for method in METHODS:
        result=summarize({'M':m},table,method,alpha=alpha)
        result.pop('M',None); result['alpha']=alpha
        tests[method]=result
    table['LR']=table.gaussian_lr
    table['J']=table.adf_j
    table['crit']=table.crit_gaussian_lr
    table['pvalue_LR']=table.pvalue_gaussian_lr
    table['pvalue_J']=table.pvalue_adf_j
    table['reject_LR']=table.reject_gaussian_lr
    table['reject_J']=table.reject_adf_j
    table['ml_error']=table.ml_relative_projected_gradient
    table['ml_status']=np.where(table.ml_converged,'ok','not_converged')
    table['gmm_error']=table.get('adf_gmm_error',np.nan)
    table['gmm_status']=table.adf_gmm_status
    bound=factor_rank_ledermann(m)
    summary=dict(T=t,N_rank_test=m,alpha=alpha,min_rank=0,max_rank=int(table.r.max()),
        max_testable_rank=int(table.r.max()),ledermann_kbar=bound,ledermann_rank_grid_stop=bound,
        tests=tests,selected_rank_LR=tests['gaussian_lr']['factor_count'],
        selected_rank_J=tests['adf_j']['factor_count'],factor_lb_LR=tests['gaussian_lr']['factor_count'],
        factor_lb_J=tests['adf_j']['factor_count'],
        regular_certified_J=bool(tests['adf_j']['all_ranks_rejected']),
        all_ranks_rejected_J=tests['adf_j']['all_ranks_rejected'],
        sigma_jitter=0.,moment_cov_dimension=m*(m+1)//2,
        moment_cov_rank=m*(m+1)//2 if table.pvalue_adf_j.notna().any() else np.nan,
        moment_cov_condition=float(table.omega_condition.iloc[0]) if 'omega_condition' in table else np.nan,
        adf_unavailable_reason=adf_reason)
    table.attrs['fits']={'ML':ml_fits,'ADF':adf_fits}
    if progress_label:
        print(f'[{progress_label}] '+str({key:value['factor_count'] for key,value in tests.items()}),flush=True)
    return table,summary
