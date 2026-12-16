import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    report_dir = ROOT / 'outputs/main-smoke'

    with tempfile.TemporaryDirectory(prefix='cp101-main-') as folder:
        workspace = Path(folder)
        shutil.copy2(ROOT / 'main.py', workspace / 'main.py')
        shutil.copytree(ROOT / 'analysis', workspace / 'analysis')
        shutil.copytree(ROOT / 'data_cleaning', workspace / 'data_cleaning')
        shutil.copytree(ROOT / 'notebooks', workspace / 'notebooks')
        shutil.copytree(ROOT / 'data/cleaned', workspace / 'data/cleaned')
        shutil.copy2(
            ROOT / 'data/notebook_inputs.json',
            workspace / 'data/notebook_inputs.json',
        )
        figure_dir = workspace / 'outputs/visualizations'
        figure_dir.mkdir(parents=True)
        for name in [
            'access_and_quality_relationships.png',
            'sidewalk_records_by_service_frequency.png',
        ]:
            shutil.copy2(ROOT / 'outputs/visualizations' / name, figure_dir / name)

        environment = os.environ.copy()
        (workspace / 'runtime').mkdir()
        environment['IPYTHONDIR'] = str(workspace / 'runtime/ipython')
        environment['JUPYTER_RUNTIME_DIR'] = str(workspace / 'runtime/jupyter')
        subprocess.run(
            [sys.executable, str(workspace / 'main.py')],
            cwd=workspace / 'notebooks',
            env=environment,
            check=True,
        )

        notebook = json.loads(
            (workspace / 'outputs/sf_income_and_arrival_analysis.executed.ipynb')
            .read_text(encoding='utf-8')
        )
        cells = [cell for cell in notebook['cells'] if cell['cell_type'] == 'code']
        assert all(cell['execution_count'] is not None for cell in cells)
        for cell in cells:
            assert not any(output['output_type'] == 'error' for output in cell['outputs'])
        figures = list((workspace / 'docs/figures').glob('tract_*.png'))
        assert len(figures) == 6, f'Expected six notebook figures, found {len(figures)}'
        maps = list((workspace / 'docs/maps').glob('*.html'))
        assert len(maps) == 2, f'Expected two interactive maps, found {len(maps)}'
        report_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(workspace / 'outputs', report_dir, dirs_exist_ok=True)

    print('PASS: reproduced the analysis from committed cleaned inputs.')
    print('Executed notebook and figures:', report_dir)


if __name__ == '__main__':
    main()
