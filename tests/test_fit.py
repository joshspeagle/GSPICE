import logging
from dataclasses import astuple

import numpy as np
import pytest
from numpy.linalg import LinAlgError
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import ArpackNoConvergence, eigsh

from _golden import checked, same
from gspice import _model, _spectra, fit, infill, pixelwise, scale, snr
from gspice._linalg import low_rank_variances, precision
from oracle import random_spd

EPS = np.finfo(float).eps
NSPEC, NPIX, NGUARD = 200, 12, 2


def spectra(nspec=NSPEC):
    # Continuum-normalized spectra: a smooth signal of rank 3 plus white noise. Rows 10
    # and above have 5% bad pixels, in mask (NaN flux, inf ivar) or with ivar 0 (NaN
    # flux); rows 0 to 9 have none, for the spikes of the tests. At N_s 200, in-sample
    # |z| of the noise stays below 3.6, and the ceiling of design section 4.1 is 13.8.
    rng = np.random.default_rng(0)
    pixels = np.arange(NPIX)
    basis = np.array([np.ones(NPIX), np.cos(pixels / 2), np.sin(pixels / 3)])
    ivar = np.outer(rng.uniform(100, 400, nspec), 1 + 0.5 * np.sin(pixels))
    flux = 1 + 0.05 * rng.standard_normal((nspec, 3)) @ basis
    flux += rng.standard_normal((nspec, NPIX)) / np.sqrt(ivar)
    bad = (rng.random((nspec, NPIX)) < 0.05) & (np.arange(nspec) >= 10)[:, np.newaxis]
    mask = bad & (rng.random((nspec, NPIX)) < 0.5)
    ivar[bad & ~mask] = 0.0
    ivar[mask] = np.inf
    flux[bad] = np.nan
    return flux, ivar, mask


def spike(flux, ivar, s, i, sigma):
    flux[s, i] += sigma / np.sqrt(ivar[s, i])


def recorder():
    calls = []
    return calls, lambda *args: calls.append(args)


@pytest.mark.parametrize("center", [None, 0.9])
@pytest.mark.parametrize("weighted", [False, True])
def test_the_final_fit_is_the_estimator_on_the_final_mask(weighted, center):
    flux, ivar, mask = spectra()
    weights = np.random.default_rng(1).uniform(0.5, 2, NSPEC) if weighted else None
    model, training = fit(
        flux, ivar, mask, nguard=NGUARD, center=center, weights=weights
    )
    rows = ~training.all(axis=1)
    c = 0.0 if center is None else center
    # x_s = a_s (ftilde_s - c) on the final mask, before any mean is subtracted.
    spectra_used = flux[rows], ivar[rows], training[rows]
    X, _, _ = scale(*spectra_used, center=c, refmean=np.zeros(NPIX))
    w = np.ones(len(X)) if weights is None else weights[rows]
    if center is None:
        # np.cov divides by V1 - V2/V1, which is N_s - 1 for unit weights.
        mean = np.average(X, axis=0, weights=w)
        cov = np.cov(X, rowvar=False, aweights=w)
        divisor = w.sum() - w @ w / w.sum()
    else:
        mean = np.zeros(NPIX)
        cov = (X.T * w) @ X / w.sum()
        divisor = w.sum()
    # Each entry sums N_s terms w_s (x_si - m_i)(x_sj - m_j) / divisor, and both
    # computations round each term by about (N_s + 5) eps of w_s A_si A_sj, with
    # A = |x| + |m|; to first order, an error of m does not move S.
    A = np.abs(X) + np.abs(mean)
    tol = 2 * (len(X) + 5) * EPS * (A.T * w) @ A / divisor
    assert np.all(np.abs(model.cov[0] - cov) <= tol)
    # The mean rounds by at most (N_s + 2) eps of sum_s w_s |x_s| / V1 in each.
    assert np.all(
        np.abs(model.mean[0] - mean) <= 2 * (len(X) + 2) * EPS * w @ np.abs(X) / w.sum()
    )
    assert model.n_train == (np.count_nonzero(rows),)
    assert (model.center, model.weighted) == (center, weighted)


def test_equal_weights_give_the_unweighted_fit_and_weight_0_excludes_a_spectrum():
    flux, ivar, mask = spectra()
    model, training = fit(flux, ivar, mask, nguard=NGUARD)
    equal, equal_mask = fit(
        flux, ivar, mask, nguard=NGUARD, weights=np.full(NSPEC, 2.5)
    )
    assert same(
        (equal.mean, equal.cov[0], equal_mask), (model.mean, model.cov[0], training)
    )
    assert equal.weighted is False
    weights = np.ones(NSPEC)
    weights[3] = 0.0
    calls, progress = recorder()
    zero, zero_mask = fit(
        flux, ivar, mask, nguard=NGUARD, weights=weights, progress=progress
    )
    assert zero_mask[3].all()
    assert zero.n_train == (model.n_train[0] - 1,)
    # It is also left out of the three clipping passes, and the fit equals the fit of
    # the other spectra bit for bit.
    assert [total for _, done, total in calls if done == total] == [NSPEC - 1] * 4
    others = [np.delete(array, 3, axis=0) for array in (flux, ivar, mask)]
    rest, rest_mask = fit(*others, nguard=NGUARD)
    assert same(
        (zero.mean, zero.cov[0], np.delete(zero_mask, 3, axis=0)),
        (rest.mean, rest.cov[0], rest_mask),
    )


def test_a_spectrum_that_a_mask_covers_completely_is_dropped_from_later_fits():
    flux, ivar, mask = spectra()
    # Row 0 is good only at pixels 4 to 6, and pass 1 flags its spike at pixel 5 with
    # both neighbours (|z| 12.7 > 10). Row 1 has no good pixel.
    mask[0] = True
    mask[0, 4:7] = False
    spike(flux, ivar, 0, 5, 40.0)
    mask[1] = True
    calls, progress = recorder()
    model, training = fit(
        flux, ivar, mask, nguard=NGUARD, nsigma=(10, 1000), progress=progress
    )
    # The spectra of passes 1 and 2 and of the final fit.
    totals = [total for _, done, total in calls if done == total]
    assert totals == [NSPEC - 1, NSPEC - 2, NSPEC - 2]
    assert model.n_train == (NSPEC - 2,)
    assert training[:2].all()


@pytest.mark.parametrize(("center", "needed"), [(None, NPIX + 1), (0.9, NPIX)])
def test_a_fit_needs_npix_spectra_and_one_more_for_a_mean(center, needed):
    # Row 0 has more than maxbadpix bad pixels.
    flux, ivar, mask = spectra(needed + 1)
    mask[0, :4] = True
    options = {"nguard": NGUARD, "nsigma": (), "center": center, "maxbadpix": 3}
    model, _ = fit(flux, ivar, mask, **options)
    assert model.n_train == (needed,)
    # Row 0 counts once, as removed by maxbadpix, also with weight 0.
    weights = np.ones(needed + 1)
    weights[:2] = 0.0
    message = (
        rf"^fit: the final fit needs at least {needed} spectra for a \S+ model of "
        rf"{NPIX} pixels, got {needed - 1}: of {needed + 1} spectra, maxbadpix "
        r"removed 1, weight 0 removed 1 and full masks removed 0$"
    )
    with pytest.raises(ValueError, match=message):
        fit(flux, ivar, mask, **options, weights=weights)


def test_empty_nsigma_fits_on_the_bad_pixels_without_clipping():
    flux, ivar, mask = spectra()
    # A spike that a clipping pass would flag.
    spike(flux, ivar, 5, 6, 40.0)
    calls, progress = recorder()
    model, training = fit(flux, ivar, mask, nguard=NGUARD, nsigma=(), progress=progress)
    np.testing.assert_array_equal(training, mask | (ivar == 0))
    assert calls == [("fit", NSPEC, NSPEC)]
    assert model.n_train == (NSPEC,)


def test_pixelwise_uses_the_precision_matrix_that_fit_computed(monkeypatch):
    calls = []

    def counted(S):
        calls.append(S)
        return precision(S)

    monkeypatch.setattr(_model, "precision", counted)
    flux, ivar, mask = spectra()
    model, _ = fit(flux, ivar, mask, nguard=NGUARD, nsigma=(10, 8))
    # One per pass, and the last for the returned model.
    assert len(calls) == 3
    pixelwise(model, flux, ivar, mask, nguard=NGUARD)
    assert len(calls) == 3


def test_each_pass_logs_and_a_pass_above_the_in_sample_ceiling_warns(caplog):
    caplog.set_level(logging.DEBUG, logger="gspice")
    # N_s 20, npix 12 and nguard 2: the ceiling is sqrt(19 (20 - 7 - 1) / 20) = 3.38.
    # Row 0 is good only at pixels 4 to 6, and pass 2 flags its spike at pixel 5
    # (|z| 4.0 > 3, the noise below 2.3), so 3 of 240 pixels, and drops it.
    flux, ivar, mask = spectra(20)
    mask[0] = True
    mask[0, 4:7] = False
    spike(flux, ivar, 0, 5, 40.0)
    weights = np.repeat([1.0, 2.0], 10)
    fit(flux, ivar, mask, nguard=NGUARD, nsigma=(20, 3), weights=weights)
    records = [
        (record.levelno, record.getMessage())
        for record in caplog.records
        if record.levelno > logging.DEBUG
    ]
    assert records == [
        (
            logging.WARNING,
            (
                "fit: pass 1 has nsigma 20 above 3.38, the in-sample ceiling of |z| "
                "at N_s = 20"
            ),
        ),
        (
            logging.INFO,
            (
                "fit: pass 1 with nsigma 20 flagged 0% of the pixels of its 20 "
                "spectra; spectra dropped: 0"
            ),
        ),
        (
            logging.INFO,
            (
                "fit: pass 2 with nsigma 3 flagged 1.25% of the pixels of its 20 "
                "spectra; spectra dropped: 1"
            ),
        ),
        # V1^2/V2 = (9 + 2 * 10)^2 / (9 + 4 * 10) = 17.16 for the 19 spectra left.
        (
            logging.INFO,
            (
                "fit: the final fit of 19 spectra is weighted, with V1^2/V2 = 17.16 "
                "effective spectra"
            ),
        ),
    ]
    assert caplog.records[-1].getMessage().startswith("fit: 20 spectra in ")


@pytest.mark.parametrize(
    ("center", "nguard", "ceiling"),
    [
        # 2 nguard + 1 >= npix, so N_k = 0, and sqrt(19 (20 - 0 - 1) / 20) = 4.25.
        (None, NPIX, "4.25"),
        # A constant centre adds no mean to the leverage: sqrt(20 - 7) = 3.61.
        (0.9, NGUARD, "3.61"),
    ],
)
def test_the_ceiling_depends_on_the_centre_and_the_conditioning_pixels(
    center, nguard, ceiling, caplog
):
    caplog.set_level(logging.WARNING, logger="gspice")
    flux, ivar, mask = spectra(20)
    fit(flux, ivar, mask, nguard=nguard, nsigma=(20,), center=center)
    expected = (
        f"fit: pass 1 has nsigma 20 above {ceiling}, the in-sample ceiling of |z| at "
        "N_s = 20"
    )
    assert [record.getMessage() for record in caplog.records] == [expected]


@pytest.mark.parametrize(
    ("nsigma", "covariance"),
    [((10,), "the clipping covariance of pass 1"), ((), "the final covariance")],
)
def test_a_singular_covariance_raises_naming_its_fit_and_n_s(nsigma, covariance):
    flux, ivar, mask = spectra()
    # Pixel 1 repeats pixel 0 in every spectrum, so the covariance is singular.
    for array in (flux, ivar, mask):
        array[:, 1] = array[:, 0]
    with pytest.raises(LinAlgError, match=rf"^fit: {covariance} \(N_s = {NSPEC}\) is "):
        fit(flux, ivar, mask, nguard=NGUARD, nsigma=nsigma)


def test_a_singular_covariance_of_a_bin_raises_naming_the_bin_and_its_n_s():
    # Rows 0 to 99, with 16 times the ivar, form bin 1, where pixel 1 repeats pixel 0.
    flux, ivar, mask = spectra()
    ivar[:100] *= 16
    for array in (flux, ivar, mask):
        array[:100, 1] = array[:100, 0]
    ratio = snr(flux, ivar, mask)
    edge = float(ratio[100:].max() + ratio[:100].min()) / 2
    assert ratio[100:].max() < edge < ratio[:100].min()
    message = (
        rf"^fit: the final covariance of S/N bin 1 \(snr >= {edge}\) \(N_s = 100\) is "
    )
    with pytest.raises(LinAlgError, match=message):
        fit(flux, ivar, mask, nguard=NGUARD, nsigma=(), snr_bins=(edge,))


def test_a_pixel_of_variance_0_raises_naming_its_fit():
    flux, ivar, mask = spectra()
    # Pixel 4 is good and 0 in every spectrum. 2022 also raised LinAlgError.
    flux[:, 4], ivar[:, 4], mask[:, 4] = 0.0, 100.0, False
    message = (
        rf"^fit: the clipping covariance of pass 1 \(N_s = {NSPEC}\) is not positive "
        r"definite: its variance at pixel 4 is 0$"
    )
    with pytest.raises(LinAlgError, match=message):
        fit(flux, ivar, mask, nguard=NGUARD, nsigma=(10,))


@pytest.mark.parametrize("noise", [False, True])
def test_progress_counts_the_spectra_of_each_fit_after_each_chunk(monkeypatch, noise):
    monkeypatch.setattr(_spectra, "CHUNK", 64 * NPIX)
    flux, ivar, mask = spectra()
    calls, progress = recorder()
    options = {"nguard": NGUARD, "nsigma": (10, 8), "noise": noise}
    fit(flux, ivar, mask, **options, progress=progress)
    # Two passes, then the final fit.
    assert calls == [("fit", done, NSPEC) for done in (64, 128, 192, 200)] * 3


def test_inputs_are_unchanged_and_outputs_are_not_shared():
    flux, ivar, mask = spectra()

    def outputs(flux, ivar, mask, weights):
        model, training = fit(flux, ivar, mask, nguard=NGUARD, weights=weights)
        return model.mean, model.cov[0], training

    checked(outputs, flux, ivar, mask, np.linspace(1, 2, NSPEC))


def test_a_low_rank_fit_matches_correlation_whitened_ppca_and_its_variances():
    flux, ivar, mask = spectra()
    dense, training = fit(flux, ivar, mask, nguard=NGUARD, nsigma=())
    model, low_mask = fit(flux, ivar, mask, nguard=NGUARD, nsigma=(), rank=4)
    S, low = dense.cov[0], model.cov[0]
    assert same(
        (model.mean, low_mask, model.n_train), (dense.mean, training, dense.n_train)
    )
    V, values = low.vectors, low.values
    assert V.shape == (NPIX, 4)
    assert values[-1] > 0
    assert np.all(np.diff(values) <= 0)
    assert np.all(np.abs(V.T @ V - np.eye(4)) <= 10 * NPIX * EPS)
    # Correlation-whitened PPCA reference from full eigendecomposition of R.
    diag_S = np.diagonal(S)
    sd = np.sqrt(diag_S)
    R = S / np.outer(sd, sd)
    r_vals, r_vecs = eigenpairs(R, 4)
    tail = (NPIX - float(np.sum(r_vals))) / (NPIX - 4)
    shrunk = r_vals - tail
    B = (sd[:, np.newaxis] * r_vecs) * np.sqrt(shrunk)
    C_ref = B @ B.T + np.diag(diag_S * (1.0 - low_rank_variances(r_vecs, shrunk)))
    c = low.diag + np.square(V) @ values
    # Rescaling through R, tail subtraction, and thin SVD add a few ULPs to diag(S).
    assert np.all(np.abs(c - diag_S) <= 16 * EPS * diag_S)
    C_low = (V * values) @ V.T + np.diag(low.diag)
    top_S = np.linalg.eigvalsh(S)[-1]
    assert np.all(np.abs(C_low - C_ref) <= 10 * NPIX * EPS * top_S)


@pytest.mark.parametrize("noise", [False, True])
def test_the_clipping_passes_of_a_low_rank_fit_use_its_rank_below_npix_spectra(noise):
    # 10 spectra without bad pixels, too few for a dense model of 12 pixels. A pass of
    # the fit flags what pixelwise z of the low-rank model fitted on bad flags, also
    # for a noise model.
    flux, ivar, mask = spectra(10)
    options = {"nguard": NGUARD, "rank": 3}
    first, _ = fit(flux, ivar, mask, **options, nsigma=())
    z = pixelwise(first, flux, ivar, mask, nguard=NGUARD).z
    flagged = _spectra.dilate(np.abs(z) > 2, 1)
    assert 0 < np.count_nonzero(flagged) < flagged.size
    model, training = fit(flux, ivar, mask, **options, nsigma=(2,), noise=noise)
    np.testing.assert_array_equal(training, flagged)
    final, _ = fit(flux, ivar, training, **options, nsigma=(), noise=noise)
    assert same(
        (model.mean, astuple(model.cov[0])), (final.mean, astuple(final.cov[0]))
    )


@pytest.mark.parametrize(("center", "needed"), [(None, 5), (0.9, 4)])
def test_a_low_rank_fit_needs_k_plus_1_spectra_and_one_more_for_a_mean(
    center, needed, caplog
):
    # Rank 3 needs S of rank 4, so that lambda_3 > 0 and d > 0 can hold.
    caplog.set_level(logging.WARNING, logger="gspice")
    flux, ivar, mask = spectra(needed)
    options = {"nguard": NGUARD, "nsigma": (), "center": center, "rank": 3}
    # A clipping pass too: N_s - N_k - 1 < 0 with N_k = 12 - 5, so the ceiling of a
    # dense model is not defined, and no ceiling is derived for a low-rank one.
    model, _ = fit(flux, ivar, mask, **(options | {"nsigma": (20,)}))
    assert model.n_train == (needed,)
    assert caplog.records == []
    message = (
        rf"^fit: the final fit needs at least {needed} spectra for a \S+ model of "
        rf"rank 3, got {needed - 1}: of {needed - 1} spectra, maxbadpix removed 0, "
        r"weight 0 removed 0 and full masks removed 0$"
    )
    with pytest.raises(ValueError, match=message):
        fit(flux[1:], ivar[1:], mask[1:], **options)


@pytest.mark.parametrize(
    ("S", "rank", "message"),
    [
        # Non-positive diagonal entry cannot scale to a correlation matrix.
        (
            np.diag([3.0, 2.0, -1.0]),
            1,
            r"needs S_ii > 0 at every pixel for rank 1, got S_ii <= 0 at pixels 2$",
        ),
        # Indefinite correlation matrix whose top K eigenpairs exceed the trace.
        (
            np.array([[1.0, 1.2, 0.0], [1.2, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            2,
            r"needs tail variance > 0 for rank 2, got tail = -0\.2$",
        ),
        # Identity correlation matrix: lambda_1 = 1 <= tail = 1.
        (
            np.diag([3.0, 2.0, 1.0]),
            1,
            r"needs lambda_K > tail for rank 1, got lambda_1 = 1 <= tail = 1$",
        ),
        # Indefinite off-diagonal pushes the diagonal residual non-positive.
        (
            np.array([[1.0, 1.5, 0.0], [1.5, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            1,
            r"needs d_i > 0 at every pixel for rank 1, got d_i <= 0 at pixels 0, 1$",
        ),
    ],
)
def test_a_low_rank_covariance_needs_valid_correlation_ppca_terms(S, rank, message):
    with pytest.raises(ValueError, match=f"^fit: the final covariance {message}"):
        _model._low_rank(S, rank, "fit: the final covariance")


def test_a_low_rank_fit_needs_no_good_pixel_at_every_pixel():
    # Design section 4.1 sets no such requirement for rank=K: pixel 6 is interpolated in
    # every spectrum.
    flux, ivar, mask = spectra()
    mask[:, 6] = True
    with pytest.raises(ValueError, match="needs a good pixel in one of its"):
        fit(flux, ivar, mask, nguard=NGUARD, nsigma=())
    model, _ = fit(flux, ivar, mask, nguard=NGUARD, nsigma=(), rank=3)
    assert np.all(model.cov[0].diag > 0)


def eigenpairs(S, rank):
    # The reference of the Lanczos route: the K leading pairs of the full eigh of S.
    values, V = np.linalg.eigh(S)
    return values[::-1][:rank], V[:, ::-1][:, :rank]


def with_values(values, seed=0):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((len(values),) * 2))
    S = (Q * values) @ Q.T
    return (S + S.T) / 2


LANCZOS_NPIX, LANCZOS_RANK = 320, 4
# lambda_1 > 1, so that S - V V^T is not a deflation of S.
GEOMETRIC = np.logspace(2, -6, LANCZOS_NPIX)


@pytest.mark.parametrize(
    ("values", "lanczos"),
    [
        # Eigenvalues from 100 to 1e-6, with a gap at K: Lanczos finds them.
        (GEOMETRIC, True),
        # lambda_2 = lambda_3 = lambda_4: a cluster inside the K leading ones, where
        # Lanczos may miss a copy or restart at random, so eigh computes them.
        (np.r_[GEOMETRIC[0], [GEOMETRIC[3]] * 3, GEOMETRIC[4:]], False),
        # lambda_3 to lambda_6 equal: the cluster straddles K, so lambda_K+1 = lambda_K
        # and eigh computes the eigenpairs.
        (np.r_[GEOMETRIC[:2], [GEOMETRIC[3]] * 4, GEOMETRIC[6:]], False),
    ],
    ids=["gap", "cluster-inside", "cluster-across"],
)
def test_the_lanczos_eigenpairs_agree_with_eigh(values, lanczos, caplog):
    caplog.set_level(logging.INFO, logger="gspice")
    S = with_values(values)
    top, V = _model._leading(S, LANCZOS_RANK, "fit")
    assert (caplog.messages == []) == lanczos
    assert same((top, V), _model._leading(S, LANCZOS_RANK, "fit"))
    reference, W = eigenpairs(S, LANCZOS_RANK)
    # Both routes are backward stable: each eigenpair and the orthogonality err by a
    # small multiple of npix eps |S|_2, as in the test of a low-rank fit above.
    tol = 10 * LANCZOS_NPIX * EPS * values[0]
    assert np.all(np.abs(top - reference) <= tol)
    assert np.all(np.linalg.norm(S @ V - V * top, axis=0) <= tol)
    assert np.all(np.abs(V.T @ V - np.eye(LANCZOS_RANK)) <= 10 * LANCZOS_NPIX * EPS)
    if lanczos is not False:
        # By Davis-Kahan, each route's leading subspace errs by at most tol / gap, so
        # each V Lambda V^T by lambda_1 tol / gap, which twice bounds their difference.
        gap = values[LANCZOS_RANK - 1] - values[LANCZOS_RANK]
        difference = (V * top) @ V.T - (W * reference) @ W.T
        assert np.max(np.abs(difference)) <= 2 * values[0] * tol / gap


def test_leading_falls_back_to_eigh_where_lanczos_fails(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="gspice")
    S = with_values(GEOMETRIC)

    def unconverged(*args, **kwargs):
        raise ArpackNoConvergence("no convergence", np.empty(0), np.empty((0, 0)))

    monkeypatch.setattr(sparse.linalg, "eigsh", unconverged)
    top, V = _model._leading(S, LANCZOS_RANK, "fit: the final covariance")
    # The eigh route of main, bit for bit.
    values, W = eigh(S, subset_by_index=(LANCZOS_NPIX - LANCZOS_RANK, LANCZOS_NPIX - 1))
    assert same((V, top), (W[:, ::-1], values[::-1]))
    message = (
        "fit: the final covariance: eigsh did not find the 4 leading eigenpairs; eigh "
        "computes them"
    )
    assert caplog.messages == [message]


def test_a_low_rank_covariance_falls_back_to_eigh_of_r_where_lanczos_fails(
    monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger="gspice")
    S = with_values(GEOMETRIC)
    sd = np.sqrt(np.diagonal(S))
    R = 0.5 * (S / np.outer(sd, sd) + (S / np.outer(sd, sd)).T)
    np.fill_diagonal(R, 1.0)
    r_vals, r_vecs = eigh(
        R, subset_by_index=(LANCZOS_NPIX - LANCZOS_RANK, LANCZOS_NPIX - 1)
    )
    r_vals, r_vecs = r_vals[::-1], r_vecs[:, ::-1]
    shrunk = r_vals - (LANCZOS_NPIX - float(np.sum(r_vals))) / (
        LANCZOS_NPIX - LANCZOS_RANK
    )
    B = (sd[:, np.newaxis] * r_vecs) * np.sqrt(shrunk)
    u_ref, s_ref, _ = np.linalg.svd(B, full_matrices=False)
    d_ref = np.diagonal(S) * (1.0 - low_rank_variances(r_vecs, shrunk))

    def unconverged(*args, **kwargs):
        raise ArpackNoConvergence("no convergence", np.empty(0), np.empty((0, 0)))

    monkeypatch.setattr(sparse.linalg, "eigsh", unconverged)
    low = _model._low_rank(S, LANCZOS_RANK, "fit: the final covariance")
    assert same(astuple(low), (u_ref, np.square(s_ref), d_ref))
    message = (
        "fit: the final covariance: eigsh did not find the 4 leading eigenpairs; eigh "
        "computes them"
    )
    assert caplog.messages == [message]


def test_leading_falls_back_to_eigh_at_a_multiple_eigenvalue(monkeypatch, caplog):
    # lambda_2 = lambda_3 inside the K leading ones: there ARPACK can restart from a
    # random vector of its own, so even exact Lanczos pairs, and lambda_K+1 below
    # lambda_K, go to eigh.
    caplog.set_level(logging.INFO, logger="gspice")
    values = np.r_[GEOMETRIC[:2], GEOMETRIC[1], GEOMETRIC[3:]]
    S = with_values(values)
    exact, V = eigenpairs(S, LANCZOS_RANK)
    results = iter([(exact[::-1], V[:, ::-1]), np.array([values[LANCZOS_RANK]])])
    monkeypatch.setattr(sparse.linalg, "eigsh", lambda *args, **kwargs: next(results))
    _model._leading(S, LANCZOS_RANK, "fit")
    assert len(caplog.messages) == 1


@pytest.mark.parametrize(("npix", "lanczos"), [(320, True), (319, False)])
def test_leading_uses_lanczos_up_to_rank_npix_over_80(npix, lanczos, monkeypatch):
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs["k"])
        return eigsh(*args, **kwargs)

    monkeypatch.setattr(sparse.linalg, "eigsh", spy)
    _model._leading(with_values(GEOMETRIC[:npix]), 4, "fit")
    # The K leading eigenpairs, then the top eigenvalue of the deflated S.
    assert calls == ([4, 1] if lanczos else [])


def test_low_rank_ppca_avoids_noise_double_counting():
    # 1. Exact isotropic oracle: constant-row-norm rank-4 signal plus white noise is
    # recovered to rounding, whereas unshrunk truncation double-counts the noise in
    # the 4-dimensional subspace and errs off the diagonal.
    npix, rank = 40, 4
    p = np.arange(npix)
    modes = np.column_stack(
        [
            np.sqrt(20.0 / npix) * np.cos(2 * np.pi * p / npix),
            np.sqrt(20.0 / npix) * np.sin(2 * np.pi * p / npix),
            np.sqrt(8.0 / npix) * np.cos(4 * np.pi * p / npix),
            np.sqrt(8.0 / npix) * np.sin(4 * np.pi * p / npix),
        ]
    )
    S_iso = modes @ modes.T + np.eye(npix)
    low = _model._low_rank(S_iso, rank, "fit")
    C_ppca = (low.vectors * low.values) @ low.vectors.T + np.diag(low.diag)
    assert np.max(np.abs(C_ppca - S_iso)) <= 1e-12
    vals_raw, vecs_raw = eigenpairs(S_iso, rank)
    d_raw = np.diagonal(S_iso) - low_rank_variances(vecs_raw, vals_raw)
    C_naive = (vecs_raw * vals_raw) @ vecs_raw.T + np.diag(d_raw)
    assert np.max(np.abs(C_naive - S_iso)) > 1e-2

    # 2. Heteroscedastic oracle: varying signal variances and noise variances across
    # pixels, with overspecified rank K > rank_sig; PPCA lowers covariance error,
    # conditional RMSE vs noiseless signal, and held-out chi2 / dof compared to naive
    # unshrunk truncation.
    npix_h, rank_sig, rank_fit, ntest = 80, 5, 15, 1000
    rng = np.random.default_rng(12345)
    B_h = (
        rng.standard_normal((npix_h, rank_sig))
        * np.linspace(0.3, 0.8, npix_h)[:, np.newaxis]
    )
    Sigma_sig = B_h @ B_h.T
    noise_var = np.linspace(0.2, 0.8, npix_h)
    S_het = 0.5 * (
        (Sigma_sig + np.diag(noise_var)) + (Sigma_sig + np.diag(noise_var)).T
    )
    ppca = _model._low_rank(S_het, rank_fit, "fit")
    C_het = (ppca.vectors * ppca.values) @ ppca.vectors.T + np.diag(ppca.diag)
    vals_h, vecs_h = eigenpairs(S_het, rank_fit)
    d_h = np.diagonal(S_het) - low_rank_variances(vecs_h, vals_h)
    C_h_naive = (vecs_h * vals_h) @ vecs_h.T + np.diag(d_h)
    assert np.linalg.norm(C_het - S_het) < 0.65 * np.linalg.norm(C_h_naive - S_het)

    L_sig = rng.standard_normal((ntest, rank_sig))
    truth = L_sig @ B_h.T
    obs = truth + rng.standard_normal((ntest, npix_h)) * np.sqrt(noise_var)
    # Unit-scaled spectra: ivar_i = 1 / noise_var_i gives a_s = mean(1 / noise_var)^{1/2}.
    a_s = np.sqrt(np.mean(1.0 / noise_var))
    ivar = np.broadcast_to(1.0 / noise_var, (ntest, npix_h)).copy()
    gap = np.zeros(npix_h, dtype=bool)
    gap[30:40] = True
    mean0 = np.zeros((1, npix_h))
    scale_sq = a_s**2
    m_ppca = _model.Model(
        mean0,
        (
            _model.LowRank(
                ppca.vectors,
                ppca.values * scale_sq,
                ppca.diag * scale_sq,
            ),
        ),
        (10_000,),
    )
    m_naive = _model.Model(
        mean0,
        (
            _model.LowRank(
                vecs_h,
                vals_h * scale_sq,
                d_h * scale_sq,
            ),
        ),
        (10_000,),
    )
    r_ppca = infill(m_ppca, obs, ivar, replace=gap)
    r_naive = infill(m_naive, obs, ivar, replace=gap)
    rmse_ppca = np.sqrt(np.mean(np.square((r_ppca.flux - truth)[:, gap])))
    rmse_naive = np.sqrt(np.mean(np.square((r_naive.flux - truth)[:, gap])))
    assert rmse_ppca < 0.92 * rmse_naive
    assert abs(float(np.mean(r_ppca.chi2 / 10)) - 1.0) < 0.25 * abs(
        float(np.mean(r_naive.chi2 / 10)) - 1.0
    )


def test_snr_bins_puts_the_edges_at_quantiles_of_the_used_spectra_and_assigns_them():
    # Row 10 has more than maxbadpix bad pixels and row 11 weight 0. Both are left
    # out of the quantiles, and an S/N far above the others would move the top edge.
    flux, ivar, mask = spectra()
    mask[10, :5] = True
    ivar[10:12, ~mask[10]] *= 100
    weights = np.ones(NSPEC)
    weights[11] = 0.0
    options = {"nguard": NGUARD, "nsigma": (), "maxbadpix": 4, "weights": weights}
    model, training = fit(flux, ivar, mask, **options, snr_bins=3)
    ratio = snr(flux, ivar, mask)
    used = np.ones(NSPEC, dtype=bool)
    used[[10, 11]] = False
    edges = tuple(np.quantile(ratio[used], [1 / 3, 2 / 3]))
    assert model.edges == edges
    bins = np.searchsorted(edges, ratio, side="right")
    assert model.n_train == tuple(np.bincount(bins[used]))
    np.testing.assert_array_equal(training.all(axis=1), ~used)
    # A sequence gives the interior edges, and an edge equal to an S/N puts that
    # spectrum in the bin above it.
    given = (float(np.sort(ratio)[60]), 16.0)
    model, _ = fit(flux, ivar, mask, **options, snr_bins=given)
    bins = np.searchsorted(given, ratio, side="right")
    assert model.edges == given
    assert model.n_train == tuple(np.bincount(bins[used]))
    assert np.count_nonzero(bins[used] == 0) == 60
    # A spectrum without a good pixel, which only maxbadpix >= npix lets through to the
    # full-mask check, is left out of the quantiles and the fit like one of weight 0.
    options["maxbadpix"] = NPIX
    weights[12] = 0.0
    model, _ = fit(flux, ivar, mask, **options, snr_bins=3)
    weights[12] = 1.0
    mask[12] = True
    full, training = fit(flux, ivar, mask, **options, snr_bins=3)
    assert same(
        (full.edges, full.n_train, full.mean), (model.edges, model.n_train, model.mean)
    )
    assert training[12].all()


@pytest.mark.parametrize(
    "options",
    [{}, {"center": 0.9, "weights": np.linspace(1, 2, NSPEC)}, {"rank": 3}],
    ids=["dense", "center-weights", "rank"],
)
def test_each_bin_is_the_fit_of_its_spectra_alone(options):
    # Design decision A6: each bin clips and fits its own spectra. Spikes in rows 0
    # to 9 give flags.
    flux, ivar, mask = spectra()
    for s in range(10):
        spike(flux, ivar, s, s, 40.0)
    options = {"nguard": NGUARD, "nsigma": (10, 6)} | options
    weights = options.pop("weights", None)
    calls, progress = recorder()
    model, training = fit(
        flux, ivar, mask, **options, weights=weights, snr_bins=3, progress=progress
    )
    bad = (mask != 0) | (ivar == 0)
    assert np.any(training & ~bad & ~training.all(axis=1)[:, np.newaxis])
    bins = np.searchsorted(model.edges, snr(flux, ivar, mask), side="right")
    single_calls, single_progress = recorder()
    for b in range(3):
        rows = bins == b
        single, single_mask = fit(
            flux[rows],
            ivar[rows],
            mask[rows],
            **options,
            weights=None if weights is None else weights[rows],
            progress=single_progress,
        )
        pair = (model.cov[b], single.cov[0])
        if "rank" in options:
            pair = tuple(map(astuple, pair))
        assert same(*pair)
        assert same(
            (model.mean[b], model.n_train[b], training[rows]),
            (single.mean[0], single.n_train[0], single_mask),
        )
        # pixelwise uses the precision matrix that fit computed for the bin.
        assert same(model._precision(b), single._precision(0))
    # Each fit of a bin counts its own spectra.
    assert calls == single_calls
    assert model.weighted is (weights is not None)


def test_snr_bins_1_gives_the_fit_of_one_bin_bit_for_bit():
    flux, ivar, mask = spectra()
    spike(flux, ivar, 0, 5, 40.0)
    weights = np.linspace(1, 2, NSPEC)
    default, default_mask = fit(flux, ivar, mask, nguard=NGUARD, weights=weights)
    model, training = fit(flux, ivar, mask, nguard=NGUARD, weights=weights, snr_bins=1)
    assert same(
        (model.mean, model.cov, model.n_train, model.edges, model.weighted, training),
        (
            default.mean,
            default.cov,
            default.n_train,
            default.edges,
            default.weighted,
            default_mask,
        ),
    )


def test_a_bin_below_its_requirement_raises_naming_it():
    # Bin 2 holds the 12 spectra of highest S/N, too few for 12 pixels: 11 and one
    # without a good pixel, whose S/N is inf and which maxbadpix removes. One of
    # them has weight 0. The counts leave out the spectra of bin 1 that maxbadpix
    # and weight 0 remove.
    flux, ivar, mask = spectra()
    mask[0, :5] = True
    ratio = snr(flux, ivar, mask)
    mask[1] = True
    ratio[1] = np.inf
    order = np.argsort(ratio)
    edges = (float(ratio[order[20]]), float(ratio[order[188]]))
    assert edges[0] < ratio[0] < edges[1]
    weights = np.ones(NSPEC)
    weights[order[[195, 102]]] = 0.0
    message = (
        rf"^fit: pass 1 of S/N bin 2 \(snr >= {edges[1]}\) needs at least 13 spectra "
        r"for a mean-centered model of 12 pixels, got 10: of 12 spectra, maxbadpix "
        r"removed 1, weight 0 removed 1 and full masks removed 0$"
    )
    calls, progress = recorder()
    with pytest.raises(ValueError, match=message):
        fit(
            flux,
            ivar,
            mask,
            maxbadpix=4,
            weights=weights,
            snr_bins=edges,
            progress=progress,
        )
    # Before bins 0 and 1 clip.
    assert calls == []
    # A bin between two edges names both.
    edges = (float(ratio[order[20]]), float(ratio[order[32]]))
    message = rf"^fit: pass 1 of S/N bin 1 \({edges[0]} <= snr < {edges[1]}\) needs "
    with pytest.raises(ValueError, match=message):
        fit(flux, ivar, mask, snr_bins=edges)


def test_tied_quantiles_leave_a_bin_empty_and_raise_naming_it():
    # 150 copies of row 0 tie the quantiles at 1/3 and 2/3, so bin 1 between them is
    # empty.
    flux, ivar, mask = spectra()
    for array in (flux, ivar, mask):
        array[50:] = array[0]
    tie = snr(flux[:1], ivar[:1], mask[:1])[0]
    message = rf"^fit: pass 1 of S/N bin 1 \({tie} <= snr < {tie}\) needs .* got 0"
    with pytest.raises(ValueError, match=message):
        fit(flux, ivar, mask, nguard=NGUARD, snr_bins=3)


def test_weights_equal_within_each_bin_give_an_unweighted_model():
    # Only the ratios of the weights in a bin matter, so f_s holds (design A13).
    flux, ivar, mask = spectra()
    edges = (float(np.median(snr(flux, ivar, mask))),)
    bins = np.searchsorted(edges, snr(flux, ivar, mask), side="right")
    options = {"nguard": NGUARD, "snr_bins": edges}
    model, training = fit(flux, ivar, mask, **options)
    scaled, scaled_mask = fit(flux, ivar, mask, **options, weights=1.0 + bins)
    assert scaled.weighted is False
    # Unequal weights in one bin make the model weighted.
    weights = np.where(bins == 1, np.linspace(1, 2, NSPEC), 1.0)
    assert fit(flux, ivar, mask, **options, weights=weights)[0].weighted is True
    assert same(
        (scaled.mean, scaled.cov, scaled_mask), (model.mean, model.cov, training)
    )


def test_snr_bins_without_a_used_spectrum_raises_the_requirement_error():
    # No quantiles exist, so the fit has one bin and raises as without snr_bins.
    flux, ivar, mask = spectra()
    message = (
        r"^fit: pass 1 needs at least 13 spectra .* got 0: .* weight 0 removed 200"
    )
    with pytest.raises(ValueError, match=message):
        fit(flux, ivar, mask, weights=np.zeros(NSPEC), snr_bins=3)


def noise_design(nspec, npix, seed):
    # Masks, weights and ivar for the noise-free estimator, fixed for every draw of
    # the data (condition 4 of design section 4.1): 25% bad pixels, with two spectra
    # good at every pixel and one good at both pixels of every pair; weights from 0.5
    # to 2; ivar of each spectrum and pixel from 1 to 10.
    rng = np.random.default_rng(seed)
    bad = rng.random((nspec, npix)) < 0.25
    good = (~bad).astype(float)
    assert (good.sum(axis=0) >= 2).all() and (good.T @ good > 0).all()
    weights = rng.uniform(0.5, 2, nspec)
    ivar = rng.uniform(1, 10, (nspec, npix))
    return bad, weights, ivar


def raw(flux, ivar, bad, weights):
    # The estimator before the eigenvalue floor, on every spectrum.
    rows = np.arange(len(flux))
    return _model._noise_free(flux, ivar, rows, bad, weights, "the final fit", None)


def test_the_noise_free_estimator_is_exactly_unbiased(monkeypatch):
    # Design section 4.1 under its conditions 1 to 4, with per-pixel masks, weights
    # and per-spectrum ivar, and without sampling: Sigma is (q(F) - delta N) / den
    # with q a quadratic form of the data F and N and den fixed. For F of mean m and
    # covariance L L^T, E[q(F)] = q(m) + sum_k (q(m + L e_k) + q(m - L e_k)) / 2 - q(m)
    # exactly, for any distribution. Spectrum s has the covariance
    # C_s = Sigma + diag(1/ivar_s), and the data of the spectra are independent.
    # Chunks of 3 spectra, so that the sums run over chunks.
    nspec, npix = 10, 5
    monkeypatch.setattr(_spectra, "CHUNK", 3 * npix)
    bad, weights, ivar = noise_design(nspec, npix, 3)
    Sigma = 0.5 * random_spd(npix, 10, 4)
    m = np.tile(1 + 0.2 * np.arange(npix), (nspec, 1))
    base = raw(m, ivar, bad, weights)[1]
    total, scale = base.copy(), np.abs(base)
    for s in range(nspec):
        L = np.linalg.cholesky(Sigma + np.diag(1 / ivar[s]))
        for k in range(npix):
            F = m.copy()
            F[s] += L[:, k]
            plus = raw(F, ivar, bad, weights)[1]
            F[s] -= 2 * L[:, k]
            minus = raw(F, ivar, bad, weights)[1]
            total += (plus + minus) / 2 - base
            scale += (np.abs(plus) + np.abs(minus)) / 2 + np.abs(base)
    # Each evaluation rounds by a few eps of the size of its terms, and scale bounds
    # the sum of their sizes over the 2 K + 1 = 101 evaluations: the error measured
    # 5.6 eps scale, and 1e3 eps scale is at most 8e-11 of |Sigma| here.
    assert np.all(np.abs(total - Sigma) <= 1e3 * EPS * scale)


def floored(S):
    values, Q = np.linalg.eigh(S)
    return (Q * np.maximum(values, 0)) @ Q.T


@pytest.mark.parametrize("weighted", [False, True])
def test_a_noise_fit_floors_the_estimator_on_the_final_mask_of_the_clipping(
    weighted, caplog
):
    caplog.set_level(logging.INFO, logger="gspice")
    flux, ivar, mask = spectra()
    spike(flux, ivar, 5, 6, 40.0)
    weights = np.random.default_rng(1).uniform(0.5, 2, NSPEC) if weighted else None
    model, training = fit(flux, ivar, mask, nguard=NGUARD, noise=True, weights=weights)
    logged = [record.getMessage() for record in caplog.records]
    # The passes clip as for a model without noise, with unit weights.
    _, expected_mask = fit(flux, ivar, mask, nguard=NGUARD)
    assert same(training, expected_mask)
    assert training[5, 5:8].all()
    rows = np.flatnonzero(~training.all(axis=1))
    # In units of the largest, as fit passes them.
    w = np.ones(rows.size) if weights is None else weights[rows] / weights[rows].max()
    mean, S, v = _model._noise_free(flux, ivar, rows, training[rows], w, "", None)
    # The floor acts: the estimate has negative eigenvalues, as the signal has rank 3.
    values = np.linalg.eigvalsh(S)
    assert values[0] < 0
    # Both floors round by about npix eps |lambda|_max in each entry.
    tol = 4 * NPIX * EPS * np.abs(values).max()
    assert np.all(np.abs(model.cov[0] - floored(S)) <= tol)
    assert np.linalg.eigvalsh(model.cov[0])[0] >= -tol
    assert same(model.mean[0], mean)
    # mu is the mean of the good pixels with the weights a_s^2 w_s, a_s^2 the mean
    # ivar of the good pixels; each sum rounds by at most N_s eps of its terms.
    good = ~training[rows]
    a2 = np.array([iv[g].mean() for iv, g in zip(ivar[rows], good, strict=True)])
    np.testing.assert_allclose(v, a2 * w / (a2 * w).max(), rtol=4 * EPS)
    vu = v[:, np.newaxis] * good
    expected = (vu * np.where(good, flux[rows], 0)).sum(axis=0) / vu.sum(axis=0)
    assert np.all(np.abs(mean - expected) <= 4 * rows.size * EPS * np.abs(expected))
    assert model.noise and model.n_train == (rows.size,)
    # weighted reports the weights of the user, not a_s^2 w_s, and the log gives the
    # effective count of the weights of the estimator, which differ also without
    # weights of the user.
    assert model.weighted is weighted
    effective = (
        f"fit: the final fit of {rows.size} spectra is weighted, with V1^2/V2 = "
        f"{v.sum() ** 2 / (v @ v):.4g} effective spectra for the weights a_s^2 w_s of "
        f"the noise-free estimator"
    )
    assert effective in logged
    assert model._cache == {}


def test_a_noise_fit_of_rank_k_holds_the_leading_eigenpairs_of_sigma_and_its_tail():
    flux, ivar, mask = spectra()
    spike(flux, ivar, 5, 6, 40.0)
    weights = np.random.default_rng(1).uniform(0.5, 2, NSPEC)
    options = {"nguard": NGUARD, "rank": 3}
    model, training = fit(flux, ivar, mask, noise=True, weights=weights, **options)
    # The passes clip as for a low-rank model without noise, with unit weights.
    _, expected_mask = fit(flux, ivar, mask, **options)
    assert same(training, expected_mask)
    assert training[5, 5:8].all()
    rows = np.flatnonzero(~training.all(axis=1))
    w = weights[rows] / weights[rows].max()
    mean, S, _ = _model._noise_free(flux, ivar, rows, training[rows], w, "", None)
    assert same(model.mean[0], mean)
    assert model.noise and model.weighted and model.n_train == (rows.size,)
    assert model._cache == {}
    low = model.cov[0]
    V, values, d = low.vectors, low.values, low.diag
    # The reference is numpy's eigh, another LAPACK driver. Both are backward stable,
    # so each eigenvalue, residual and orthogonality errs by a small multiple of
    # npix eps |lambda|_max, as in the test of a low-rank fit above. The tail
    # subspace errs by about npix eps |lambda|_max / (lambda_3 - lambda_4), so d by
    # that times max |lambda_k| of the tail, at most twice npix eps |lambda|_max here.
    # The errors measured at most 1.1 npix eps |lambda|_max.
    reference, Q = np.linalg.eigh(S)
    top = reference[::-1]
    tol = 10 * NPIX * EPS * np.abs(reference).max()
    assert V.shape == (NPIX, 3)
    assert top[2] - top[3] >= np.abs(top[3:]).max() / 2
    assert np.all(np.abs(values - top[:3]) <= tol)
    assert np.all(np.linalg.norm(S @ V - V * values, axis=0) <= tol)
    assert np.all(np.abs(V.T @ V - np.eye(3)) <= 10 * NPIX * EPS)
    # d_i = sum_{k>K} max(lambda_k, 0) Q_ik^2: the tail has negative eigenvalues,
    # which the floor drops. Each d_i is >= 0 and rounds as the floor does.
    assert reference[0] < 0
    tail = np.square(Q[:, :-3]) @ np.maximum(reference[:-3], 0)
    assert np.all(np.abs(d - tail) <= tol)
    # So C has the diagonal of Q max(Lambda, 0) Q^T, the dense floor.
    c = d + np.square(V) @ values
    assert np.all(np.abs(c - np.square(Q) @ np.maximum(reference, 0)) <= tol)


def test_a_noise_fit_of_rank_k_needs_lambda_k_positive():
    # The tail of Sigma beyond the signal of rank 3 holds noise of both signs, so
    # lambda_11 < 0.
    flux, ivar, mask = spectra()
    message = (
        rf"^fit: the final covariance \(N_s = {NSPEC}\) needs lambda_K > 0 for rank "
        r"11, got lambda_11 = -\S+$"
    )
    with pytest.raises(ValueError, match=message):
        fit(flux, ivar, mask, nguard=NGUARD, nsigma=(), noise=True, rank=11)


def test_a_noise_fit_needs_two_spectra_at_every_pixel_and_one_at_every_pair():
    # Pixel 3 is good only in row 0, pixel 4 only in rows 1 and 2, and pixel 5 only
    # in rows 0 and 3, so that no spectrum is good at both pixels 4 and 5.
    flux, ivar, mask = spectra(20)
    mask[:, 3:6] = True
    mask[0, [3, 5]] = mask[[1, 2], 4] = mask[3, 5] = False
    flux[~mask & np.isnan(flux)] = 1.0
    ivar[~mask & (ivar == 0)] = 100.0
    options = {"nsigma": (), "noise": True, "maxbadpix": NPIX}
    with pytest.raises(
        ValueError,
        match=(
            r"^fit: the final fit needs two spectra good at every pixel for the "
            r"noise-free covariance, got fewer than two of its 20 spectra, on the final "
            r"mask, at pixels 3: of 20 spectra, maxbadpix removed 0, weight 0 removed "
            r"0 and full masks removed 0$"
        ),
    ):
        fit(flux, ivar, mask, **options)
    mask[1, 3] = False
    with pytest.raises(
        ValueError,
        match=(
            r"^fit: the final fit needs a denominator of the noise-free covariance "
            r"> 0 at every pair of pixels, got <= 0 at the pairs \(4, 5\), where no "
            r"spectrum is good at both pixels, or where weights differ by a factor "
            r"near 1/eps$"
        ),
    ):
        fit(flux, ivar, mask, **options)
    # With a spectrum good at both, the fit holds.
    mask[2, 5] = False
    model, _ = fit(flux, ivar, mask, **options)
    assert np.isfinite(model.cov[0]).all()


@pytest.mark.slow
def test_the_noise_free_estimator_before_the_floor_is_unbiased():
    # Design section 11 (5.3): with per-pixel masks, weights and per-spectrum ivar
    # fixed, and data drawn afresh in each of R sets, the mean of Sigma over the sets
    # equals the true covariance within 4 sigma at every element, sigma the Monte
    # Carlo standard error of the mean. Neither the signal nor the noise is Gaussian:
    # the signal is m + L e with e standardized exponential, and the noise is uniform
    # with variance 1/ivar. The 21 elements of the upper triangle each fail with
    # probability 6.3e-5 at 4 sigma, so all pass with probability above 0.998
    # (Bonferroni); a seed fixes the outcome.
    nspec, npix, R = 30, 6, 20_000
    bad, weights, ivar = noise_design(nspec, npix, 5)
    Sigma = 0.3 * random_spd(npix, 10, 6)
    m = 1 + 0.2 * np.arange(npix)
    L = np.linalg.cholesky(Sigma)
    rng = np.random.default_rng(7)
    total, squares = np.zeros((npix, npix)), np.zeros((npix, npix))
    for _ in range(R):
        signal = m + (rng.exponential(size=(nspec, npix)) - 1) @ L.T
        noise = rng.uniform(-np.sqrt(3), np.sqrt(3), (nspec, npix)) / np.sqrt(ivar)
        S = raw(signal + noise, ivar, bad, weights)[1]
        total += S
        squares += S**2
    mean = total / R
    sem = np.sqrt((squares / R - mean**2) / (R - 1))
    upper = np.triu_indices(npix)
    assert np.all(np.abs(mean - Sigma)[upper] <= 4 * sem[upper])
