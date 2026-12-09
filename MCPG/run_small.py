import argparse
import subprocess
import sys
from pathlib import Path

SIZES = ('2x5', '3x4', '4x4', '4x5', '5x6', '5x8')
HERE = Path(__file__).resolve().parent

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=HERE.parent / 'data')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'results' / 'small-isingsmall')
    parser.add_argument('--config', type=Path, default=HERE / 'ising_small.yaml')
    args = parser.parse_args()
    datasets = [args.data_dir / f'{size}_crop_seed1.txt' for size in SIZES]
    for dataset in datasets:
        if not dataset.is_file():
            parser.error(f'Dataset not found: {dataset}')
    for size, dataset in zip(SIZES, datasets):
        print(f'\nRunning {size}', flush=True)
        subprocess.run([sys.executable, str(HERE / 'mcpg.py'), str(args.config.resolve()),
                        str(dataset.resolve()), '--output-dir', str((args.output_dir / size).resolve())], check=True)
