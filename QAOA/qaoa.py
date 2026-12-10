from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector


def build_qaoa(n, edges, p=1):

    gamma = ParameterVector("gamma", p)
    beta = ParameterVector("beta", p)

    qc = QuantumCircuit(n)

    # Step 1: Initial superposition
    qc.h(range(n))

    for layer in range(p):

        # Step 2: Cost operator U_C
        # exp(-i * gamma * J_ij * Z_i * Z_j)
        for i, j, weight in edges:
            qc.rzz(
                2 * gamma[layer] * weight,
                i,
                j
            )

        # Step 3: Mixer operator U_B
        # exp(-i * beta * X_i)
        for i in range(n):
            qc.rx(2 * beta[layer], i)

    # Step 4: Measurement
    qc.measure_all()

    return qc, gamma, beta