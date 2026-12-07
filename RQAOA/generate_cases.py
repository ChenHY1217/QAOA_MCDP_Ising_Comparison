from pathlib import Path

import numpy as np

from rqaoa import load


J = load(Path(__file__).parent / "data/10x10_uniform_seed1.txt")
for r, c in [
    (2, 5),
    (3, 4),
    (4, 4),
    (4, 5),
    (5, 6),
    (5, 8),
    (5, 10),
    (6, 10),
    (8, 10),
    (10, 10),
]:
    nodes = [i * 10 + j for i in range(r) for j in range(c)]
    K = J[np.ix_(nodes, nodes)]
    a, b = np.where(np.triu(K != 0, 1))
    path = Path(__file__).parent / f"data/{r}x{c}_crop_seed1.txt"
    path.write_text(
        f"{r * c} {len(a)}\n"
        + "".join(f"{i + 1} {j + 1} {K[i, j]:.17g}\n" for i, j in zip(a, b))
    )
    print(path.name, r * c, len(a))
