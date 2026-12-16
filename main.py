import argparse
import hashlib
import json
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from analysis import (
    make_interactive_maps,
    plot_tract_arrival_divergence,
    robustness_checks,
    test_tract_ks_dependence,
)
from data_cleaning import access_measures, build_dataset

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / 'notebooks/sf_income_and_arrival_analysis.ipynb'


def check_source_inputs():
    required = [
        build_dataset.ACS_FILE,
        build_dataset.BLOCK_GROUP_BOUNDARY_FILE,
        build_dataset.BLOCK_POPULATION_FILE,
        build_dataset.ZIP_MONTH_FILE,
    ]
    for name in ['routes.txt', 'trips.txt', 'stop_times.txt', 'stops.txt']:
        required.append(build_dataset.GTFS_DIR / name)
    months = build_dataset.month_range(build_dataset.START_MONTH, build_dataset.END_MONTH)
    for month in months:
        required.append(build_dataset.TRACT_MONTHLY_DIR / f'transit_{month}.csv')
    if not build_dataset.SCHEDULE_FILE.is_file():
        archive_names = {
            'sfmta_2022-09.zip' if month in build_dataset.FALLBACK_MONTHS
            else f'regional_gtfs_{month}.zip'
            for month in months
        }
        required.extend(
            build_dataset.SCHEDULE_SOURCE_DIR / name for name in sorted(archive_names)
        )
    bracket_files = sorted(build_dataset.ACS_BRACKET_DIR.glob('*.parquet'))
    if not bracket_files:
        raise FileNotFoundError(f'No ACS Parquet inputs in {build_dataset.ACS_BRACKET_DIR}')
    required.extend(bracket_files)
    missing = []
    for path in required:
        if not path.is_file():
            missing.append(str(path))
    if missing:
        raise FileNotFoundError('Missing saved source inputs:\n' + '\n'.join(missing))
    print(f'Found {len(required)} saved source inputs, including {len(months)} tract snapshots.')


def check_cleaned_inputs():
    manifest = json.loads((ROOT / 'data/notebook_inputs.json').read_text())
    required = [ROOT / 'data/cleaned/sf_tract_month_transit.csv']
    required.extend(ROOT / item['path'] for item in manifest['files'])
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing cleaned input:\n' + '\n'.join(missing))
    for item in manifest['files']:
        path = ROOT / item['path']
        content = path.read_bytes()
        if path.suffix in {'.csv', '.txt', '.json'}:
            content = content.replace(b'\r\n', b'\n')
        if len(content) != item['bytes']:
            raise ValueError(f'Cleaned input size differs from manifest: {path}')
        if hashlib.sha256(content).hexdigest() != item['sha256']:
            raise ValueError(f'Cleaned input hash differs from manifest: {path}')
    print(f'Verified the cleaned tract-month dataset and {len(manifest["files"])} analysis inputs.')


def run_notebook():
    output = ROOT / 'outputs/sf_income_and_arrival_analysis.executed.ipynb'
    output.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=600,
        kernel_name='python3',
        allow_errors=False,
        resources={'metadata': {'path': str(ROOT)}},
    )
    client.create_kernel_manager()
    client.km.kernel_spec.argv = [
        sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'
    ]
    try:
        client.execute()
    finally:
        nbformat.write(notebook, output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--skip-notebook', action='store_true',
        help='Recreate the analysis outputs without executing the notebook.',
    )
    parser.add_argument(
        '--rebuild-data', action='store_true',
        help='Rebuild the cleaned dataset from separately downloaded raw sources.',
    )
    args = parser.parse_args(argv)

    print('Python:', sys.executable, flush=True)
    if args.rebuild_data:
        print('Check the separately downloaded source inputs.', flush=True)
        check_source_inputs()
        result = build_dataset.main()
        if result is None:
            raise RuntimeError('The dataset is incomplete. Notebook execution was stopped.')
        access_measures.main()
    else:
        print('1/6: Check the committed cleaned inputs.', flush=True)
        check_cleaned_inputs()
    print('2/6: Run the robustness and model checks.', flush=True)
    robustness_checks.main()
    print('3/6: Create the interactive maps.', flush=True)
    make_interactive_maps.main()
    paired_output = ROOT / 'docs/tract-ks-paired-inference.csv'
    print('4/6: Run the paired, dependence-aware KS analysis.', flush=True)
    test_tract_ks_dependence.main(['--output', str(paired_output)])
    print('5/6: Create the KS and arrival-share figures.', flush=True)
    plot_tract_arrival_divergence.main([
        '--output-dir', str(ROOT / 'docs/figures'),
        '--paired-results', str(paired_output),
        '--results-output', str(ROOT / 'outputs/visualizations/tract_ks_kl/tract-ks-kl-results.csv'),
    ])
    if args.skip_notebook:
        print('Analysis outputs are ready. Notebook execution skipped.')
        return
    print('6/6: Execute every cell in the mega notebook.', flush=True)
    output = run_notebook()
    print('Finished. Executed notebook:', output)
    print('Figures are saved under:', ROOT / 'outputs')


if __name__ == '__main__':
    main()
