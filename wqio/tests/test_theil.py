import numpy
import numpy.testing as nptest
import pytest

from wqio import theil
from wqio.tests import helpers
from wqio.utils import TheilStats


@pytest.fixture
def xy():
    N = 12
    x = numpy.arange(1, 1 + N)
    y = numpy.array(
        [
            8.01975462,
            5.04563433,
            7.29575852,
            7.81281615,
            10.28277921,
            10.96935877,
            10.40494743,
            11.37816252,
            10.86221425,
            10.51920353,
            12.90208785,
            14.15634897,
        ]
    )
    return x, y


@pytest.fixture(params=[(True, True), (True, False), (False, False), (False, True)])
def ts(request, xy):
    return theil.TheilSenFit(xy[0], xy[1], request.param[0], request.param[1])


def test_TheilSenFit_attr(ts):
    assert hasattr(ts, "infl")
    assert hasattr(ts, "effl")
    assert hasattr(ts, "log_infl")
    assert hasattr(ts, "log_effl")


@helpers.seed
def test_TheilSenFit_stats(ts):
    expected = {
        (True, True): TheilStats(
            slope=0.38133424889520207,
            intercept=1.6350912326575155,
            low_slope=0.16821253087446286,
            high_slope=0.550735777966933,
        ),
        (True, False): TheilStats(
            slope=3.7630661898013327,
            intercept=3.4295263953951016,
            low_slope=1.615052807537439,
            high_slope=5.084786656060021,
        ),
        (False, False): TheilStats(
            slope=0.6021444541666665,
            intercept=6.548136527916667,
            low_slope=0.38654581599999993,
            high_slope=0.8729392799999999,
        ),
        (False, True): TheilStats(
            slope=0.06239014306941063,
            intercept=1.9422060209595988,
            low_slope=0.03781976207544716,
            high_slope=0.09183488925940173,
        ),
    }
    assert abs(ts.theil_stats.slope - expected[(ts.log_infl, ts.log_effl)].slope) < 0.0001
    assert abs(ts.theil_stats.intercept - expected[(ts.log_infl, ts.log_effl)].intercept) < 0.0001
    assert abs(ts.theil_stats.low_slope - expected[(ts.log_infl, ts.log_effl)].low_slope) < 0.0001
    assert abs(ts.theil_stats.high_slope - expected[(ts.log_infl, ts.log_effl)].high_slope) < 0.0001
    assert abs(ts.med_slope - expected[(ts.log_infl, ts.log_effl)][0]) < 0.0001
    assert abs(ts.intercept - expected[(ts.log_infl, ts.log_effl)][1]) < 0.0001
    assert abs(ts.low_slope - expected[(ts.log_infl, ts.log_effl)][2]) < 0.0001
    assert abs(ts.high_slope - expected[(ts.log_infl, ts.log_effl)][3]) < 0.0001


def test_TheilSenFit_x_fit(ts):
    expected = {
        True: numpy.array(
            [
                1.00000000,
                1.05202027,
                1.10674664,
                1.16431990,
                1.22488814,
                1.28860715,
                1.35564084,
                1.42616164,
                1.50035095,
                1.57839960,
                1.66050838,
                1.74688847,
                1.83776207,
                1.93336295,
                2.03393701,
                2.13974296,
                2.25105296,
                2.36815334,
                2.49134531,
                2.62094576,
                2.75728807,
                2.90072293,
                3.05161932,
                3.21036537,
                3.37736944,
                3.55306111,
                3.73789230,
                3.93233846,
                4.13689976,
                4.35210240,
                4.57849993,
                4.81667472,
                5.06723944,
                5.33083859,
                5.60815025,
                5.89988773,
                6.20680147,
                6.52968095,
                6.86935670,
                7.22670248,
                7.60263748,
                7.99812872,
                8.41419353,
                8.85190213,
                9.31238046,
                9.79681299,
                10.30644583,
                10.84258990,
                11.40662434,
                12.00000000,
            ]
        ),
        False: numpy.array(
            [
                1.00000000,
                1.22448980,
                1.44897959,
                1.67346939,
                1.89795918,
                2.12244898,
                2.34693878,
                2.57142857,
                2.79591837,
                3.02040816,
                3.24489796,
                3.46938776,
                3.69387755,
                3.91836735,
                4.14285714,
                4.36734694,
                4.59183673,
                4.81632653,
                5.04081633,
                5.26530612,
                5.48979592,
                5.71428571,
                5.93877551,
                6.16326531,
                6.38775510,
                6.61224490,
                6.83673469,
                7.06122449,
                7.28571429,
                7.51020408,
                7.73469388,
                7.95918367,
                8.18367347,
                8.40816327,
                8.63265306,
                8.85714286,
                9.08163265,
                9.30612245,
                9.53061224,
                9.75510204,
                9.97959184,
                10.20408163,
                10.42857143,
                10.65306122,
                10.87755102,
                11.10204082,
                11.32653061,
                11.55102041,
                11.77551020,
                12.00000000,
            ]
        ),
    }
    nptest.assert_array_almost_equal(ts.x_fit, expected[ts.log_infl], decimal=5)


def test_TheilSenFit_errors(ts):
    expected = {
        (True, True): numpy.array(
            [
                0.44681659,
                -0.28088861,
                -0.06673657,
                -0.10796727,
                0.08164554,
                0.07675534,
                -0.03485201,
                0.00364244,
                -0.08767803,
                -0.15994330,
                0.00789832,
                0.06749197,
            ]
        ),
        (True, False): numpy.array(
            [
                4.59022822,
                -0.99225079,
                -0.26791863,
                -0.83342768,
                0.79683142,
                0.79732290,
                -0.34716766,
                0.12355997,
                -0.83561366,
                -1.57510298,
                0.44912283,
                1.37595438,
            ]
        ),
        (False, False): numpy.array(
            [
                0.86947364,
                -2.70679111,
                -1.05881137,
                -1.14389819,
                0.72392041,
                0.80835552,
                -0.35820028,
                0.01287036,
                -1.10522237,
                -2.05037754,
                -0.26963767,
                0.38247899,
            ]
        ),
        (False, True): numpy.array(
            [
                0.07731166,
                -0.44846293,
                -0.14208330,
                -0.13600111,
                0.07631384,
                0.07855894,
                -0.03665561,
                -0.00963122,
                -0.11842712,
                -0.21290496,
                -0.07110845,
                -0.04072452,
            ]
        ),
    }
    nptest.assert_array_almost_equal(ts.errors, expected[(ts.log_infl, ts.log_effl)], decimal=5)


def test_TheilSenFit_MAD(ts):
    expected = {
        (True, True): 1.0824244964865588,
        (True, False): 0.8153752902670126,
        (False, False): 0.8389145774999998,
        (False, True): 1.081052923343382,
    }
    nptest.assert_almost_equal(ts.MAD, expected[(ts.log_infl, ts.log_effl)], decimal=5)


def test_TheilSenFit_BCF(ts):
    expected = {
        (True, True): 0.9607687777606599,
        (True, False): -0.11897181057076929,
        (False, False): -0.4913199674999998,
        (False, True): 0.9567477081643322,
    }
    nptest.assert_almost_equal(ts.BCF, expected[(ts.log_infl, ts.log_effl)], decimal=5)


def test_all_theil(xy):
    all_tsf, best_tsf = theil.all_theil(*xy)
    assert len(all_tsf) == 3
    assert all([isinstance(x, theil.TheilSenFit) for x in all_tsf])
    assert isinstance(best_tsf, theil.TheilSenFit)
    assert (best_tsf.log_infl, best_tsf.log_effl) == (True, False)


def test_all_theil_selection_is_scale_invariant(xy):
    x, y = xy
    _, best_base = theil.all_theil(x, y)
    _, best_scaled = theil.all_theil(x, y * 100.0)
    assert (best_base.log_infl, best_base.log_effl) == (True, False)
    assert (best_scaled.log_infl, best_scaled.log_effl) == (
        best_base.log_infl,
        best_base.log_effl,
    )
