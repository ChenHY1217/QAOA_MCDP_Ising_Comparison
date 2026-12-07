import numpy as np

from rqaoa import contract, correlations, energy, load


def test_correlations():
    J = np.array(
        [
            [0, 0.3, -0.7, 0.2],
            [0.3, 0, 0.4, 0],
            [-0.7, 0.4, 0, 0.8],
            [0.2, 0, 0.8, 0],
        ]
    )
    n = len(J)
    b = 0.27
    g = 0.61

    states = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    psi = np.exp(
        -1j * g * np.einsum("bi,ij,bj->b", states, J, states) / 2
    ) / np.sqrt(2**n)
    for q in range(n):
        psi = np.cos(b) * psi - 1j * np.sin(b) * psi[np.arange(2**n) ^ (1 << q)]

    i, j, c = correlations(J, b, g)
    np.testing.assert_allclose(
        c,
        abs(psi) ** 2 @ (states[:, i] * states[:, j]),
        atol=1e-12,
    )


def test_contraction():
    J = np.array(
        [
            [0, 0.3, -0.7],
            [0.3, 0, 0.4],
            [-0.7, 0.4, 0],
        ]
    )
    for sign in [-1, 1]:
        K, _, off = contract(J, [0, 1, 2], 0, 1, sign)
        for a in [-1, 1]:
            for b in [-1, 1]:
                assert np.isclose(
                    energy(J, np.array([a, sign * a, b])),
                    energy(K, np.array([a, b])) + off,
                )


def test_data():
    J = load("data/10x10_uniform_seed1.txt")

    assert J.shape == (100, 100)
    assert np.count_nonzero(J) == 360
