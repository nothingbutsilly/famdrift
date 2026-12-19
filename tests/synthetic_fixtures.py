"""Deterministic synthetic KronoDroid-shaped dataset generator for fast CI tests.

Generates a filtered dataframe matching the real KronoDroid schema (`MalFamily`,
6 `NUMERIC_MAPPED_COLS`, 166 binary permissions `ACCEPT_HANDOVER`..`WRITE_VOICEMAIL`,
`HighestModDate`, and date helper columns `_h_date`, `_h_year`, `_h_str`, `_h_window`)
while explicitly modeling KronoDroid's hard drift and redundancy pathologies:
- Exact `(vec, MalFamily)` duplicate bursts (~2.5-3.2x train, ~4-5.5x test compression)
- Date-clustered campaign spikes (e.g. `6/15/2018` in 2018)
- Severe temporal prior shift (`SMSreg` low in train, dominant in test)
- At least 2 `GENERIC_FAMILIES` (`Malap`, `Agent`) for `non_generic` filtering
- Cross-family identical-vector collisions (shared prototypes across families)
- At least 1 pre-2015 absent family (0 rows in <=2014, >=20 rows in 2015-2016)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from data_prep import GENERIC_FAMILIES, NUMERIC_MAPPED_COLS
except ImportError:  # pragma: no cover
    from src.data_prep import GENERIC_FAMILIES, NUMERIC_MAPPED_COLS

_BASE_FAMILY_NAMES: tuple[str, ...] = (
    "SMSreg",
    "Malap",
    "Agent",
    "Robtes",
    "Airpush",
    "Dowgin",
    "Kuguo",
    "Shedun",
    "Leadbolt",
    "Jiagu",
    "HiddenAds",
    "FakeDoc",
)


def _build_perm_names(n_perms: int) -> list[str]:
    """Return permission column names spanning ACCEPT_HANDOVER..WRITE_VOICEMAIL."""
    if n_perms < 2:
        raise ValueError(f"n_perms must be >= 2, got {n_perms}")
    if n_perms == 2:
        return ["ACCEPT_HANDOVER", "WRITE_VOICEMAIL"]
    mid = [f"PERM_{i:03d}" for i in range(1, n_perms - 1)]
    return ["ACCEPT_HANDOVER", *mid, "WRITE_VOICEMAIL"]


def _build_family_names(n_families: int) -> list[str]:
    """Return deterministic family list including SMSreg, >=2 generic families, and Robtes."""
    if n_families < 3:
        raise ValueError(f"n_families must be >= 3, got {n_families}")
    names = list(_BASE_FAMILY_NAMES[:n_families])
    for idx in range(len(names), n_families):
        names.append(f"SynthFam_{idx:02d}")
    return names


def _allocate_counts(total: int, weights: np.ndarray, min_each: np.ndarray) -> np.ndarray:
    """Allocate integer counts summing to `total` while respecting per-item minimums."""
    min_sum = int(min_each.sum())
    if total < min_sum:
        # Gracefully scale down proportionally when caller requests very small n_rows.
        w = np.maximum(weights, 1e-6)
        w = w / w.sum()
        raw = np.floor(w * total).astype(int)
        rem = total - int(raw.sum())
        if rem > 0:
            order = np.argsort(-(w * total - raw))
            raw[order[:rem]] += 1
        return raw

    counts = min_each.astype(int).copy()
    leftover = total - min_sum
    if leftover > 0:
        w = np.maximum(weights, 1e-9)
        w = w / w.sum()
        exact = w * leftover
        add = np.floor(exact).astype(int)
        rem = leftover - int(add.sum())
        if rem > 0:
            order = np.argsort(-(exact - add))
            add[order[:rem]] += 1
        counts += add
    return counts


def _allocate_burst_multiplicities(
    n_total: int,
    n_unique: int,
    rng: np.random.Generator,
    skew: float = 0.65,
) -> np.ndarray:
    """Split `n_total` rows across `n_unique` prototypes with heavy-tailed duplicate bursts."""
    if n_unique <= 0:
        return np.empty(0, dtype=np.int64)
    if n_total <= n_unique:
        return np.ones(n_total, dtype=np.int64)

    extra = n_total - n_unique
    # Log-normal / gamma weights produce realistic campaign bursts (1s alongside 10x-30x repeats).
    probs = rng.gamma(shape=skew, scale=1.0, size=n_unique)
    probs /= probs.sum()
    counts = np.ones(n_unique, dtype=np.int64)
    counts += rng.multinomial(extra, probs)
    return counts


def _sample_unique_vectors(
    n_unique: int,
    perm_probs: np.ndarray,
    num_params: tuple[np.ndarray, np.ndarray],
    rng: np.random.Generator,
    existing_keys: set[bytes] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `n_unique` distinct (numeric_6, perms) vectors for a family."""
    n_perms = perm_probs.shape[0]
    mu, sigma = num_params
    seen = set() if existing_keys is None else set(existing_keys)

    num_out = np.empty((n_unique, len(NUMERIC_MAPPED_COLS)), dtype=np.int64)
    perm_out = np.empty((n_unique, n_perms), dtype=np.int64)

    filled = 0
    attempts = 0
    max_attempts = max(64, n_unique * 8)
    while filled < n_unique and attempts < max_attempts:
        batch = max(8, (n_unique - filled) * 2)
        perms = (rng.random((batch, n_perms)) < perm_probs).astype(np.int64)
        # Ensure most APKs request at least 1 permission, leaving occasional 0-perm rows for edge-case tests.
        zero_mask = perms.sum(axis=1) == 0
        if np.any(zero_mask):
            keep_zero = rng.random(int(zero_mask.sum())) < 0.05
            fix_rows = np.flatnonzero(zero_mask)[~keep_zero]
            if fix_rows.size > 0:
                fix_cols = rng.integers(0, n_perms, size=fix_rows.size)
                perms[fix_rows, fix_cols] = 1

        # Manifest totals: Activities, NrServices, NrIntReceivers, TotalIntentFilters, total_perm, nr_custom.
        cont = np.rint(np.exp(rng.normal(mu[:4], sigma[:4], size=(batch, 4)))).astype(np.int64)
        cont = np.clip(cont, 0, 500)
        # Couple TotalIntentFilters gently to component counts for realism.
        cont[:, 3] = np.maximum(cont[:, 3], (cont[:, 1] + cont[:, 2]) // 2)

        nr_custom = np.clip(np.rint(np.exp(rng.normal(mu[5], sigma[5], size=batch)) - 1.0).astype(np.int64), 0, 80)
        total_perm = perms.sum(axis=1) + nr_custom
        nums = np.column_stack([cont, total_perm, nr_custom])

        for i in range(batch):
            key = nums[i].tobytes() + perms[i].tobytes()
            if key in seen:
                continue
            seen.add(key)
            num_out[filled] = nums[i]
            perm_out[filled] = perms[i]
            filled += 1
            if filled == n_unique:
                break
        attempts += 1

    # Guaranteed fallback if distribution is extremely tight.
    while filled < n_unique:
        row_p = (rng.random(n_perms) < perm_probs).astype(np.int64)
        col = filled % n_perms
        row_p[col] = 1 - row_p[col]
        nr_c = int(filled % 7)
        row_n = np.array([1 + (filled % 20), 1 + (filled % 8), 1 + (filled % 10), 2 + (filled % 15), int(row_p.sum()) + nr_c, nr_c], dtype=np.int64)
        key = row_n.tobytes() + row_p.tobytes()
        if key not in seen:
            seen.add(key)
            num_out[filled] = row_n
            perm_out[filled] = row_p
            filled += 1

    return num_out, perm_out


def _make_dates_pool(rng: np.random.Generator) -> dict[str, list[pd.Timestamp]]:
    """Pre-build distinct valid HighestModDate timestamp pools per split period."""
    def _range(start: str, end: str, k: int) -> list[pd.Timestamp]:
        days = pd.date_range(start, end, freq="D")
        idx = np.sort(rng.choice(len(days), size=min(k, len(days)), replace=False))
        return [days[i] for i in idx]

    d2018_all = _range("2018-01-05", "2018-12-20", 36)
    june15 = pd.Timestamp("2018-06-15")
    d2018_other = [d for d in d2018_all if d != june15]

    return {
        "le2014": _range("2012-02-01", "2014-12-20", 48),
        "2015_2016": _range("2015-01-05", "2016-12-20", 48),
        "2017": _range("2017-01-05", "2017-12-20", 28),
        "2018_other": d2018_other,
        "2019_2020": _range("2019-01-05", "2020-08-20", 32),
    }


def _fmt_mdy(ts: pd.Timestamp) -> str:
    """Format timestamp as M/D/YYYY without zero padding, matching real KronoDroid."""
    return f"{ts.month}/{ts.day}/{ts.year}"


def make_synthetic_kronodroid_frame(
    seed: int = 42,
    n_rows: int = 2400,
    n_families: int = 12,
    n_perms: int = 166,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build a deterministic synthetic KronoDroid-shaped DataFrame in <0.2s.

    Returns:
        (df_shared, feature_cols, kept_fams) where `feature_cols` contains the 6
        `NUMERIC_MAPPED_COLS` plus `n_perms` binary permission columns spanning
        `ACCEPT_HANDOVER`..`WRITE_VOICEMAIL`, and `df_shared` includes `MalFamily`,
        `HighestModDate`, `_h_date`, `_h_year`, `_h_str`, and `_h_window`.
    """
    rng = np.random.default_rng(seed)
    perm_cols = _build_perm_names(n_perms)
    feature_cols = list(NUMERIC_MAPPED_COLS) + perm_cols
    families = _build_family_names(n_families)
    n_fam = len(families)

    sms_idx = families.index("SMSreg")
    # Place the pre-2015 absent family at the end so SMSreg and generic families span <=2014..2020.
    absent_pre2015_idx = n_fam - 1
    generic_idxs = [i for i, f in enumerate(families) if f in GENERIC_FAMILIES]
    collision_candidates = list(dict.fromkeys([*generic_idxs, *(i for i, f in enumerate(families) if f == "Robtes"), sms_idx]))
    if len(collision_candidates) < 3:
        collision_candidates = list(range(min(3, n_fam)))

    # Train/test split sizes (~65% <=2016, ~35% 2017-2020).
    n_train = int(round(n_rows * 0.65))
    n_test = n_rows - n_train

    # Severe temporal prior shift: SMSreg is ~2.9% of train (>=20 rows for default n_rows) and ~50% of test.
    tr_weights = rng.uniform(0.75, 1.35, size=n_fam)
    tr_weights[sms_idx] = 0.0
    # Target ~3% of train for SMSreg while respecting >=20 cutoff filter when n_rows allows.
    tr_min = np.full(n_fam, 20, dtype=int)
    if n_train >= 20 * n_fam + 40:
        sms_tr_target = max(28, int(round(n_train * 0.029)))
        tr_counts = np.zeros(n_fam, dtype=int)
        tr_counts[sms_idx] = sms_tr_target
        other_mask = np.arange(n_fam) != sms_idx
        tr_counts[other_mask] = _allocate_counts(
            n_train - sms_tr_target,
            tr_weights[other_mask],
            tr_min[other_mask],
        )
    else:
        tr_weights[sms_idx] = 0.35
        tr_counts = _allocate_counts(n_train, tr_weights, tr_min)

    # Test family counts: SMSreg surges to ~50% of 2017-2020.
    te_weights = rng.uniform(0.75, 1.30, size=n_fam)
    sms_te_target = max(6, int(round(n_test * 0.50)))
    te_counts = np.zeros(n_fam, dtype=int)
    te_counts[sms_idx] = sms_te_target
    other_mask = np.arange(n_fam) != sms_idx
    te_min = np.full(n_fam, 4 if n_test - sms_te_target >= 4 * (n_fam - 1) else 1, dtype=int)
    te_counts[other_mask] = _allocate_counts(
        n_test - sms_te_target,
        te_weights[other_mask],
        te_min[other_mask],
    )

    # Construct family-specific static distributions.
    n_ubiq = min(12, max(2, n_perms // 12))
    ubiq_idx = rng.choice(n_perms, size=n_ubiq, replace=False)
    fam_perm_probs = np.empty((n_fam, n_perms), dtype=np.float64)
    fam_num_params: list[tuple[np.ndarray, np.ndarray]] = []
    for fi in range(n_fam):
        probs = np.full(n_perms, 0.02 + rng.uniform(0.0, 0.02), dtype=np.float64)
        # Ubiquitous permissions heavily active across families (stronger for SMSreg so IDF matters).
        probs[ubiq_idx] = 0.72 if fi == sms_idx else rng.uniform(0.28, 0.55, size=n_ubiq)
        # Family-specific signature block (weakened slightly for generic families).
        sig_size = min(14, max(3, n_perms // 10))
        sig_cols = rng.choice(n_perms, size=sig_size, replace=False)
        sig_hi = 0.52 if fi in generic_idxs else 0.78
        probs[sig_cols] = np.maximum(probs[sig_cols], rng.uniform(sig_hi - 0.14, sig_hi + 0.10, size=sig_size))
        fam_perm_probs[fi] = np.clip(probs, 0.01, 0.96)

        mu = np.array([
            rng.uniform(0.9, 2.4),   # Activities
            rng.uniform(0.4, 1.5),   # NrServices
            rng.uniform(0.5, 1.7),   # NrIntReceivers
            rng.uniform(1.0, 2.4),   # TotalIntentFilters
            0.0,                     # total_perm (derived)
            rng.uniform(0.3, 1.3),   # nr_custom
        ], dtype=np.float64)
        sigma = np.array([0.65, 0.55, 0.55, 0.60, 0.1, 0.60], dtype=np.float64)
        fam_num_params.append((mu, sigma))

    # Build shared colliding vectors injected across multiple families (both train and test).
    n_collide = min(4, max(2, n_fam // 3))
    col_nums, col_perms = _sample_unique_vectors(
        n_collide,
        np.clip(fam_perm_probs[collision_candidates[0]] * 0.8 + 0.04, 0.01, 0.95),
        fam_num_params[collision_candidates[0]],
        rng,
    )

    # Generate train prototypes & duplicate bursts (~2.75x compression).
    all_num_chunks: list[np.ndarray] = []
    all_perm_chunks: list[np.ndarray] = []
    all_fam_chunks: list[np.ndarray] = []
    all_date_chunks: list[pd.Timestamp] = []

    date_pools = _make_dates_pool(rng)
    june15 = pd.Timestamp("2018-06-15")

    # Split test counts into 2017 / 2018 / 2019-2020 windows.
    n_2017 = int(round(n_test * 0.30))
    n_2018 = int(round(n_test * 0.43))
    n_2019_2020 = n_test - n_2017 - n_2018
    # Concentrated 6/15/2018 campaign spike (~40% of 2018 rows).
    n_june15_target = max(1, int(round(n_2018 * 0.40)))
    # Keep track of indices assigned to 6/15/2018 so SMSreg + a few families dominate the spike.
    non_june15_2018 = n_2018 - n_june15_target

    tr_unique_by_fam: list[tuple[np.ndarray, np.ndarray]] = []
    te_unique_by_fam: list[tuple[np.ndarray, np.ndarray]] = []

    for fi in range(n_fam):
        nt = int(tr_counts[fi])
        # Target ~2.75x train (vec, y) compression while keeping >=6 unique prototypes for StratifiedKFold/SSS.
        u_tr = max(min(nt, 6), int(round(nt / 2.75)))
        u_tr = min(u_tr, nt)
        f_nums, f_perms = _sample_unique_vectors(u_tr, fam_perm_probs[fi], fam_num_params[fi], rng)
        # Inject shared colliding prototypes into collision_candidates.
        if fi in collision_candidates and u_tr >= 2:
            n_inj = min(2, n_collide, u_tr - 1)
            for ci in range(n_inj):
                slot = (collision_candidates.index(fi) + ci) % n_collide
                f_nums[ci] = col_nums[slot]
                f_perms[ci] = col_perms[slot]
        # Ensure exact uniqueness within family after injection.
        tr_unique_by_fam.append((f_nums, f_perms))

        # Slight drift in test: shift a fraction of probabilities gently while keeping family learnable.
        drift_probs = np.clip(fam_perm_probs[fi] * rng.uniform(0.85, 1.15, size=n_perms), 0.01, 0.96)
        ne = int(te_counts[fi])
        # Target ~4.8x test (vec, y) compression (matches KronoDroid's heavy test duplication).
        u_te = max(min(ne, 2), int(round(ne / 4.8)))
        u_te = min(u_te, ne)
        e_nums, e_perms = _sample_unique_vectors(u_te, drift_probs, fam_num_params[fi], rng)
        # Reuse 1-2 train prototypes (exact-seen test vectors) including colliding vectors.
        n_reuse = min(u_tr, u_te, 2 if fi in collision_candidates else 1)
        for ri in range(n_reuse):
            e_nums[ri] = f_nums[ri]
            e_perms[ri] = f_perms[ri]
        te_unique_by_fam.append((e_nums, e_perms))

    # Expand train rows with bursty multiplicities and valid dates.
    for fi, fam_name in enumerate(families):
        nt = int(tr_counts[fi])
        f_nums, f_perms = tr_unique_by_fam[fi]
        mults = _allocate_burst_multiplicities(nt, f_nums.shape[0], rng, skew=0.75)
        rep_idx = np.repeat(np.arange(f_nums.shape[0]), mults)
        rng.shuffle(rep_idx)

        all_num_chunks.append(f_nums[rep_idx])
        all_perm_chunks.append(f_perms[rep_idx])
        all_fam_chunks.append(np.full(nt, fam_name, dtype=object))

        if fi == absent_pre2015_idx:
            # 0 rows in <=2014; all train rows in 2015-2016.
            pool = date_pools["2015_2016"]
            d_idx = rng.integers(0, len(pool), size=nt)
            all_date_chunks.extend(pool[j] for j in d_idx)
        else:
            n_early = int(round(nt * 0.52))
            n_late = nt - n_early
            e_pool = date_pools["le2014"]
            l_pool = date_pools["2015_2016"]
            all_date_chunks.extend(e_pool[j] for j in rng.integers(0, len(e_pool), size=n_early))
            all_date_chunks.extend(l_pool[j] for j in rng.integers(0, len(l_pool), size=n_late))

    # Expand test rows and assign 2017 / 2018 (with 6/15/2018 cluster) / 2019-2020 dates.
    te_num_list: list[np.ndarray] = []
    te_perm_list: list[np.ndarray] = []
    te_fam_list: list[np.ndarray] = []
    for fi, fam_name in enumerate(families):
        ne = int(te_counts[fi])
        e_nums, e_perms = te_unique_by_fam[fi]
        mults = _allocate_burst_multiplicities(ne, e_nums.shape[0], rng, skew=0.45)
        rep_idx = np.repeat(np.arange(e_nums.shape[0]), mults)
        te_num_list.append(e_nums[rep_idx])
        te_perm_list.append(e_perms[rep_idx])
        te_fam_list.append(np.full(ne, fam_name, dtype=object))

    te_nums_all = np.vstack(te_num_list)
    te_perms_all = np.vstack(te_perm_list)
    te_fams_all = np.concatenate(te_fam_list)

    # Bias the 6/15/2018 campaign spike toward SMSreg + top 2 colliding families.
    is_sms = te_fams_all == "SMSreg"
    is_spike_elig = is_sms | (te_fams_all == families[collision_candidates[0]])
    if len(collision_candidates) > 1:
        is_spike_elig = is_spike_elig | (te_fams_all == families[collision_candidates[1]])

    test_dates_arr = np.empty(n_test, dtype=object)
    unassigned = np.ones(n_test, dtype=bool)

    spike_candidates = np.flatnonzero(is_spike_elig)
    if spike_candidates.size >= n_june15_target:
        # Concentrate ~65% of spike in SMSreg if available.
        sms_idx_arr = np.flatnonzero(is_sms)
        n_sms_spike = min(int(round(n_june15_target * 0.65)), sms_idx_arr.size)
        chosen_sms = rng.choice(sms_idx_arr, size=n_sms_spike, replace=False)
        unassigned[chosen_sms] = False
        test_dates_arr[chosen_sms] = june15
        rem_needed = n_june15_target - n_sms_spike
        if rem_needed > 0:
            rem_pool = np.flatnonzero(unassigned & is_spike_elig)
            chosen_rem = rng.choice(rem_pool, size=min(rem_needed, rem_pool.size), replace=False)
            unassigned[chosen_rem] = False
            test_dates_arr[chosen_rem] = june15
    else:
        chosen_all = rng.choice(np.arange(n_test), size=n_june15_target, replace=False)
        unassigned[chosen_all] = False
        test_dates_arr[chosen_all] = june15

    # Distribute remaining test rows across 2017, 2018 (non-6/15), and 2019-2020.
    rem_idx = np.flatnonzero(unassigned)
    rng.shuffle(rem_idx)
    c1 = min(n_2017, rem_idx.size)
    c2 = min(c1 + non_june15_2018, rem_idx.size)
    idx_2017 = rem_idx[:c1]
    idx_2018o = rem_idx[c1:c2]
    idx_1920 = rem_idx[c2:]

    for idx_arr, pool_key in (
        (idx_2017, "2017"),
        (idx_2018o, "2018_other"),
        (idx_1920, "2019_2020"),
    ):
        pool = date_pools[pool_key]
        picks = rng.integers(0, len(pool), size=idx_arr.size)
        for pos, p in zip(idx_arr, picks):
            test_dates_arr[pos] = pool[p]

    all_num_chunks.append(te_nums_all)
    all_perm_chunks.append(te_perms_all)
    all_fam_chunks.append(te_fams_all)
    all_date_chunks.extend(test_dates_arr.tolist())

    all_nums = np.vstack(all_num_chunks)
    all_perms = np.vstack(all_perm_chunks)
    all_fams = np.concatenate(all_fam_chunks)
    all_dates = pd.to_datetime(all_date_chunks)

    # Shuffle row order deterministically so callers cannot rely on sorted block layout.
    perm_order = rng.permutation(len(all_fams))
    all_nums = all_nums[perm_order]
    all_perms = all_perms[perm_order]
    all_fams = all_fams[perm_order]
    all_dates = all_dates[perm_order]

    years = all_dates.year.to_numpy(dtype=np.int64)
    date_strs = np.array([_fmt_mdy(ts) for ts in all_dates], dtype=object)
    windows = np.where((years == 2019) | (years == 2020), "2019-2020", years.astype(str))

    data: dict[str, object] = {"MalFamily": all_fams}
    for j, col in enumerate(NUMERIC_MAPPED_COLS):
        data[col] = all_nums[:, j]
    for j, col in enumerate(perm_cols):
        data[col] = all_perms[:, j]
    data["HighestModDate"] = date_strs
    data["_h_date"] = all_dates
    data["_h_year"] = years
    data["_h_str"] = date_strs
    data["_h_window"] = windows

    df_shared = pd.DataFrame(data)
    kept_fams = sorted(df_shared["MalFamily"].unique().tolist())
    return df_shared, feature_cols, kept_fams
