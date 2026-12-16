import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import nbformat
from nbclient.exceptions import CellExecutionError

import main as pipeline


class MainTests(unittest.TestCase):
    def test_permanent_snapshots_live_outside_generated_folders(self):
        for path in [
            pipeline.build_dataset.TRACT_MONTHLY_DIR,
            pipeline.build_dataset.ACS_FILE,
            pipeline.build_dataset.BLOCK_POPULATION_FILE,
            pipeline.build_dataset.ZIP_MONTH_FILE,
        ]:
            self.assertTrue(path.is_relative_to(pipeline.build_dataset.RAW_DIR))
        self.assertTrue(
            pipeline.build_dataset.SCHEDULE_FILE.is_relative_to(
                pipeline.build_dataset.CLEANED_DIR
            )
        )

    def test_missing_source_stops_optional_rebuild(self):
        with patch.object(pipeline.build_dataset, 'main') as build, patch.object(
            pipeline.access_measures, 'main'
        ) as access, patch.object(
            pipeline.make_interactive_maps, 'main'
        ) as maps, patch.object(pipeline, 'run_notebook') as run:
            with self.assertRaisesRegex(FileNotFoundError, 'No ACS Parquet inputs'):
                pipeline.main(['--rebuild-data'])
            build.assert_not_called()
            access.assert_not_called()
            maps.assert_not_called()
            run.assert_not_called()

    def test_cleaned_inputs_run_before_notebook(self):
        with patch.object(pipeline, 'check_cleaned_inputs') as check, patch.object(
            pipeline.robustness_checks, 'main'
        ) as checks, patch.object(
            pipeline.make_interactive_maps, 'main'
        ) as maps, patch.object(
            pipeline.test_tract_ks_dependence, 'main'
        ) as paired_ks, patch.object(
            pipeline.plot_tract_arrival_divergence, 'main'
        ) as ks_figures, patch.object(
            pipeline, 'run_notebook', return_value=Path('executed.ipynb')
        ) as run:
            steps = Mock()
            steps.attach_mock(check, 'cleaned')
            steps.attach_mock(checks, 'checks')
            steps.attach_mock(maps, 'maps')
            steps.attach_mock(paired_ks, 'paired_ks')
            steps.attach_mock(ks_figures, 'ks_figures')
            steps.attach_mock(run, 'notebook')
            pipeline.main([])
            self.assertEqual(
                [
                    call.cleaned(), call.checks(), call.maps(),
                    call.paired_ks([
                        '--output', str(pipeline.ROOT / 'docs/tract-ks-paired-inference.csv'),
                    ]),
                    call.ks_figures([
                        '--output-dir', str(pipeline.ROOT / 'docs/figures'),
                        '--paired-results', str(pipeline.ROOT / 'docs/tract-ks-paired-inference.csv'),
                        '--results-output', str(
                            pipeline.ROOT / 'outputs/visualizations/tract_ks_kl/tract-ks-kl-results.csv'
                        ),
                    ]),
                    call.notebook(),
                ],
                steps.mock_calls,
            )

    def test_incomplete_optional_rebuild_stops_notebook_execution(self):
        with patch.object(pipeline, 'check_source_inputs'), patch.object(
            pipeline.build_dataset, 'main', return_value=None
        ), patch.object(
            pipeline.access_measures, 'main'
        ) as access, patch.object(
            pipeline.robustness_checks, 'main'
        ) as checks, patch.object(
            pipeline.make_interactive_maps, 'main'
        ) as maps, patch.object(
            pipeline.test_tract_ks_dependence, 'main'
        ) as paired_ks, patch.object(
            pipeline.plot_tract_arrival_divergence, 'main'
        ) as ks_figures, patch.object(pipeline, 'run_notebook') as run:
            with self.assertRaisesRegex(RuntimeError, 'incomplete'):
                pipeline.main(['--rebuild-data'])
            access.assert_not_called()
            checks.assert_not_called()
            maps.assert_not_called()
            paired_ks.assert_not_called()
            ks_figures.assert_not_called()
            run.assert_not_called()

    def test_skip_notebook_still_runs_analysis(self):
        with patch.object(pipeline, 'check_cleaned_inputs'), patch.object(
            pipeline.robustness_checks, 'main'
        ) as checks, patch.object(
            pipeline.make_interactive_maps, 'main'
        ) as maps, patch.object(
            pipeline.test_tract_ks_dependence, 'main'
        ) as paired_ks, patch.object(
            pipeline.plot_tract_arrival_divergence, 'main'
        ) as ks_figures, patch.object(pipeline, 'run_notebook') as run:
            pipeline.main(['--skip-notebook'])
            checks.assert_called_once()
            maps.assert_called_once()
            paired_ks.assert_called_once()
            ks_figures.assert_called_once()
            run.assert_not_called()

    def test_notebook_failure_is_saved_and_propagated(self):
        notebook = nbformat.v4.new_notebook(
            cells=[nbformat.v4.new_code_cell('raise ValueError(\'intentional test failure\')')]
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'test.ipynb'
            nbformat.write(notebook, source)
            with patch.object(pipeline, 'ROOT', root), patch.object(pipeline, 'NOTEBOOK', source):
                with self.assertRaises(CellExecutionError):
                    pipeline.run_notebook()
            failed = nbformat.read(
                root / 'outputs/sf_income_and_arrival_analysis.executed.ipynb', as_version=4
            )
            self.assertEqual('error', failed.cells[0].outputs[-1].output_type)


if __name__ == '__main__':
    unittest.main()
