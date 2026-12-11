"""Benchmark lossless compression of existing trusted cube pickle streams."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


CODECS = {
    'gzip-6': (['gzip', '-6', '-c'], ['gzip', '-d', '-c']),
    'gzip-9': (['gzip', '-9', '-c'], ['gzip', '-d', '-c']),
    'zstd-1-t4': (['zstd', '-q', '-1', '-T4', '-c'], ['zstd', '-q', '-d', '-c']),
    'zstd-3-t4': (['zstd', '-q', '-3', '-T4', '-c'], ['zstd', '-q', '-d', '-c']),
    'zstd-6-t4': (['zstd', '-q', '-6', '-T4', '-c'], ['zstd', '-q', '-d', '-c']),
    'lz4-1': (['lz4', '-q', '-1', '-c'], ['lz4', '-q', '-d', '-c']),
}


def run_command(command, source, destination):
    start = time.perf_counter()
    with source.open('rb') as src, destination.open('wb') as dst:
        subprocess.run(command, stdin=src, stdout=dst, check=True)
    return time.perf_counter() - start


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path('/Users/kkreth/PycharmProjects/data/Final_Cubed_OG_Data'))
    parser.add_argument('--seed', type=int, default=20261210)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('results.json'))
    args = parser.parse_args()
    files = sorted(args.input_root.glob('**/*.pkl.gz'))
    if len(files) < args.count:
        parser.error(f'Need {args.count} files, found {len(files)}')
    for executable in ('gzip', 'zstd', 'lz4'):
        if not shutil.which(executable):
            parser.error(f'Missing executable: {executable}')
    selected = random.Random(args.seed).sample(files, args.count)
    results = {'seed': args.seed, 'available_files': len(files), 'input_root': str(args.input_root),
               'platform': platform.platform(), 'cpu_count': os.cpu_count(), 'samples': []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='compression-', dir=args.output.parent) as temp:
        temp = Path(temp)
        raw, encoded, decoded = (temp / name for name in ('raw', 'encoded', 'decoded'))
        for file in selected:
            print(f'Benchmarking {file.relative_to(args.input_root)}', flush=True)
            with gzip.open(file, 'rb') as src, raw.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            original_hash = digest(raw)
            sample = {'file': str(file.relative_to(args.input_root)), 'original_gzip_bytes': file.stat().st_size,
                      'raw_bytes': raw.stat().st_size, 'sha256': original_hash, 'codecs': {}}
            for name, (compress, decompress) in CODECS.items():
                write_seconds = run_command(compress, raw, encoded)
                size = encoded.stat().st_size
                read_seconds = run_command(decompress, encoded, decoded)
                if digest(decoded) != original_hash:
                    raise ValueError(f'Round-trip mismatch: {file} {name}')
                sample['codecs'][name] = {'bytes': size, 'compress_seconds': write_seconds,
                                          'decompress_seconds': read_seconds}
                print(f'  {name}: {size} bytes, {write_seconds:.2f}s write, {read_seconds:.2f}s read', flush=True)
            results['samples'].append(sample)
    args.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()