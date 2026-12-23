import warnings
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from Library import helper_functions

warnings.filterwarnings("ignore", category=UserWarning)


# =====================================================================
# --- 1. ODE SYSTEM (Per-kg Scaling) ---
# =====================================================================
def NicheTreatmentModel(t, y, p):
    y = np.maximum(y, 0.0)
    HSC, Neut, LSC, Blast = y

    total_stem = HSC + LSC
    if total_stem > p['niche_capacity']:
        scale = p['niche_capacity'] / total_stem
        HSC *= scale
        LSC *= scale
        total_stem = p['niche_capacity']

    s = 1.0 / (1.0 + p['k'] * Neut)

    empty_spaces = max(p['niche_capacity'] - total_stem, 0.0)
    p_empty = empty_spaces / p['niche_capacity']

    p_occ_H = HSC / p['niche_capacity']
    p_occ_L = LSC / p['niche_capacity']

    p_occ_L_total = p_empty + p_occ_H * p['p_HSCbyLSC']
    p_lodge_L = 1.0 - (1.0 - min(p_occ_L_total, 1.0)) ** p['tilde_n']

    p_occ_H_total = p_empty + p_occ_L * p['p_LSCbyHSC']
    p_lodge_H = 1.0 - (1.0 - min(p_occ_H_total, 1.0)) ** p['tilde_n']

    tmp1 = helper_functions.HSC_pushed_out(
        p_lodge_L, p['p1l'], LSC, p_occ_H, p['p_HSCbyLSC'], p_empty, p['tilde_n']
    )
    tmp2 = helper_functions.LSC_pushed_out(
        p_lodge_H, p['p1'] * s, HSC, p_occ_L, p['p_LSCbyHSC'], p_empty, p['tilde_n']
    )

    drug_on = p.get('drug_on', 0.0)
    kill_LSC = drug_on * p.get('ven_kill_rate_LSC', 0.0) * LSC
    kill_Blast = drug_on * p.get('ven_kill_rate_Blast', 0.0) * Blast
    kill_HSC = drug_on * p.get('ven_kill_rate_HSC', 0.0) * HSC
    kill_Neut = drug_on * p.get('ven_kill_rate_Neut', 0.0) * Neut

    dy0 = p_lodge_H * p['p1'] * s * HSC - tmp1 - p['d1'] * HSC - kill_HSC
    flux_h = (1.0 - p_lodge_H) * p['p1'] * s * HSC + tmp1
    dy1 = flux_h * (1.0 / (1.0 + p['gamma'] * Blast)) - p['d4'] * Neut - kill_Neut

    dy2 = p_lodge_L * p['p1l'] * LSC - tmp2 - kill_LSC
    flux_l = (1.0 - p_lodge_L) * p['p1l'] * LSC + tmp2
    dy3 = flux_l - p['d4l'] * Blast - kill_Blast

    return [dy0, dy1, dy2, dy3]


# =====================================================================
# --- 2. INITIAL DIAGNOSIS STATE ---
# =====================================================================
def get_diagnosis_state(p_model, target_blast_frac, initial_neut_obs=None):
    p_untreated = p_model.copy()
    p_untreated['drug_on'] = 0.0

    hsc_init = p_untreated['niche_capacity'] - 1.0
    lsc_init = 1.0
    neut_init = p_untreated.get('healthy_neut_per_kg', 4e8)
    y0_init = [hsc_init, neut_init, lsc_init, 0.0]

    def reach_diagnosis(t, y, p_arg):
        h, n, l, b = np.maximum(y, 0.0)
        blast_frac = (l + b) / (h + l + b + 1e-12)
        return blast_frac - target_blast_frac

    reach_diagnosis.terminal = True
    reach_diagnosis.direction = 1

    sol = solve_ivp(
        fun=NicheTreatmentModel,
        t_span=(0, 10000),
        y0=y0_init,
        args=(p_untreated,),
        events=reach_diagnosis,
        method='LSODA',
        rtol=1e-6,
        atol=1e-9,
    )

    if sol.success and len(sol.t_events[0]) > 0:
        return sol.y[:, -1]
    else:
        required_blasts = (hsc_init + lsc_init) * target_blast_frac / (1.0 - target_blast_frac + 1e-12)
        return [
            hsc_init,
            initial_neut_obs if initial_neut_obs is not None else neut_init,
            lsc_init,
            required_blasts,
        ]


# =====================================================================
# --- 3. PHASE SIMULATION ---
# =====================================================================
def run_phased_simulation(min_t, max_t, z0, p, schedule):
    boundaries = {min_t, max_t}
    for start, stop in schedule:
        if min_t <= start <= max_t:
            boundaries.add(start)
        if min_t <= stop <= max_t:
            boundaries.add(stop)
    boundaries = sorted(boundaries)

    t_all, y_all = [], []
    current_z0 = z0

    for i in range(len(boundaries) - 1):
        t0, t1 = boundaries[i], boundaries[i + 1]
        if t0 == t1:
            continue

        mid_t = (t0 + t1) / 2.0
        p['drug_on'] = 1.0 if any(start <= mid_t <= stop for start, stop in schedule) else 0.0

        sol = solve_ivp(
            fun=NicheTreatmentModel,
            t_span=(t0, t1),
            y0=current_z0,
            args=(p,),
            method='LSODA',
            rtol=1e-6,
            atol=1e-9,
        )

        if not sol.success:
            return None, None

        t_all.append(sol.t)
        y_all.append(sol.y)
        current_z0 = sol.y[:, -1]

    if not t_all:
        return None, None
    t_final = np.concatenate(t_all)
    y_final = np.concatenate(y_all, axis=1)

    t_unique, idx_unique = np.unique(t_final, return_index=True)
    return t_unique, y_final[:, idx_unique]


# =====================================================================
# --- 4. MULTI-START 2-PARAMETER OPTIMIZATION (MLE & MAP) ---
# =====================================================================
def optimize_patient_parameters(
    args,
    prior_mu=None,
    prior_inv_cov=None,
    lam=0.0,
    remission_target=2.0,
    censored_remission=True,
    remission_threshold=5.0,
):
    """
    Fits (DrugKill_LSC, DrugKill_HSC) using a dense 2D log-grid (anchored with the
    patient's proliferation rate p1l) followed by top-3 multi-start bounded Nelder-Mead
    refinement to prevent local-minimum trapping under MAP regularization.

    - Set lam=0.0 for standard MLE (e.g., 3-cycle atlas or isolated Cycle 1).
    - Set lam=0.08 with (prior_mu, prior_inv_cov) over log10(kill + 0.01) for
      Empirical Bayes (MAP) Digital Twin updating.
    - When censored_remission=True, remission (<5%) BM points incur zero penalty
      below remission_threshold (default 5.0%) and squared error only above it.
    """
    phsc_weighted, coef_weighted, base_params, clin_blood, clin_bm, schedule = args
    range_blast = 100.0
    range_neut = base_params.get('healthy_neut_per_kg', 4e8)

    if clin_blood.empty or clin_bm.empty:
        return None

    try:
        p_base = base_params.copy()
        p_base['p1l'] = p_base['p1'] * coef_weighted
        p_base['p_LSCbyHSC'] = 1.0 - phsc_weighted
        p_base['p_HSCbyLSC'] = phsc_weighted

        # Map remission (<5%) rows for initialization and (if uncensored) loss target
        bm_df = clin_bm.copy()
        if 'bm_blasts_target' not in bm_df.columns:
            bm_df['bm_blasts_target'] = bm_df['bm_blasts'].copy()
            if 'is_remission' in bm_df.columns:
                bm_df.loc[bm_df['is_remission'], 'bm_blasts_target'] = remission_target
        bm_df = bm_df.dropna(subset=['days_from_bm', 'bm_blasts_target'])
        if bm_df.empty:
            return None

        initial_neut = clin_blood['b_neut'].iloc[0]
        initial_blast_perc = float(bm_df['bm_blasts_target'].iloc[0]) / 100.0
        z0 = get_diagnosis_state(p_base, initial_blast_perc, initial_neut)

        # Anchor forward simulation at Day 0 so pre-treatment labs (days < 0) map to z0
        min_t = 0.0
        max_t = max(clin_blood['days_lab'].max(), bm_df['days_from_bm'].max(), 0.0) + 10.0

        blood_days = clin_blood['days_lab'].values
        blood_vals = clin_blood['b_neut'].values
        bm_days = bm_df['days_from_bm'].values
        bm_vals = bm_df['bm_blasts_target'].values
        is_rem_mask = (
            bm_df['is_remission'].astype(bool).values
            if 'is_remission' in bm_df.columns
            else np.zeros(len(bm_df), dtype=bool)
        )
        n_rem = int(is_rem_mask.sum())

        use_map = (lam > 0.0) and (prior_mu is not None) and (prior_inv_cov is not None)

        def obj(fitting_params):
            drug_kill_LSC, drug_kill_HSC = fitting_params
            if drug_kill_LSC < 0 or drug_kill_HSC < 0 or drug_kill_LSC > 5.0 or drug_kill_HSC > 5.0:
                return 1e9

            p = p_base.copy()
            p['ven_kill_rate_Blast'] = drug_kill_LSC
            p['ven_kill_rate_LSC'] = drug_kill_LSC
            p['ven_kill_rate_HSC'] = drug_kill_HSC
            p['ven_kill_rate_Neut'] = drug_kill_HSC

            t_sim, y_sim = run_phased_simulation(min_t, max_t, z0, p, schedule)
            if t_sim is None:
                return 1e9

            sim_neut_interp = np.interp(blood_days, t_sim, y_sim[1])
            rmse_neut = np.sqrt(np.mean(((sim_neut_interp - blood_vals) / range_neut) ** 2))

            sim_lsc = np.interp(bm_days, t_sim, y_sim[2])
            sim_blast = np.interp(bm_days, t_sim, y_sim[3])
            sim_hsc = np.interp(bm_days, t_sim, y_sim[0])
            sim_blast_perc = 100.0 * (sim_lsc + sim_blast) / (sim_hsc + sim_lsc + sim_blast + 1e-12)

            blast_residuals = sim_blast_perc - bm_vals
            if censored_remission and is_rem_mask.any():
                blast_residuals[is_rem_mask] = np.maximum(
                    sim_blast_perc[is_rem_mask] - remission_threshold, 0.0
                )
            rmse_blast = np.sqrt(np.mean((blast_residuals / range_blast) ** 2))

            total_loss = rmse_neut + rmse_blast
            if not np.isfinite(total_loss):
                return 1e9

            if use_map:
                theta = np.array([np.log10(drug_kill_LSC + 0.01), np.log10(drug_kill_HSC + 0.01)])
                diff = theta - prior_mu
                total_loss += lam * float(diff @ prior_inv_cov @ diff)

            return float(total_loss) if np.isfinite(total_loss) else 1e9

        # 1. Denser 2D log-grid + patient break-even proliferation rate p1l
        lsc_grid = sorted(set([0.02, 0.06, 0.12, 0.22, 0.40, 0.80, 1.50, float(p_base['p1l'])]))
        hsc_grid = [0.005, 0.02, 0.08, 0.25]

        candidates = []
        for lsc_g in lsc_grid:
            for hsc_g in hsc_grid:
                candidates.append((obj([lsc_g, hsc_g]), [lsc_g, hsc_g]))
        candidates.sort(key=lambda x: x[0])

        # 2. Multi-start bounded Nelder-Mead from top 3 distinct grid candidates
        best_res = None
        for _, x0_cand in candidates[:3]:
            res_cand = minimize(
                obj,
                x0=x0_cand,
                method='Nelder-Mead',
                bounds=[(0.0, 5.0), (0.0, 5.0)],
                options={'xatol': 1e-4, 'fatol': 1e-4, 'maxiter': 800, 'maxfev': 1200},
            )
            if best_res is None or res_cand.fun < best_res.fun:
                best_res = res_cand
        res = best_res

        best_kill_LSC, best_kill_HSC = float(res.x[0]), float(res.x[1])
        total_error = float(res.fun)
        is_valid_fit = np.isfinite(total_error) and (
            res.success or (total_error < 1e5 and best_kill_LSC >= 0 and best_kill_HSC >= 0)
        )

        if not is_valid_fit:
            return None

        return {
            'Predefined_pHSC': phsc_weighted,
            'Predefined_Coef': coef_weighted,
            'Fitted_DrugKill_LSC': best_kill_LSC,
            'Fitted_DrugKill_HSC': best_kill_HSC,
            'RangeScaled_Combined_Error': total_error,
            'N_Blood': int(len(clin_blood)),
            'N_BM': int(len(bm_df)),
            'N_BM_Remission': n_rem,
            'Convergence_Success': bool(res.success),
            'Convergence_Message': str(res.message),
        }
    except Exception:
        return None
