"""Public render_report/CLI seams; layout fixtures are NOT experiment results."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PDF_DEPS = all(importlib.util.find_spec(name) for name in ('reportlab', 'pypdf'))
if PDF_DEPS:
    from pypdf import PdfReader
    spec = importlib.util.spec_from_file_location('render_v2_report', Path(__file__).resolve().parents[1] / 'scripts/render_v2_report.py')
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)


@unittest.skipUnless(PDF_DEPS, 'PDF dependencies absent; use data/.venv-v2-report/bin/python')
class ReportTests(unittest.TestCase):
    def test_renders_exact_six_pages_and_unicode_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / 'source.md', root / 'output.pdf'
            source.write_text('\n<!-- pagebreak -->\n'.join(
                f'# QA section {i}\n\nUnicode κ Пример → evidence.\n\n- Layout fixture only.' for i in range(1, 7)))
            renderer.render_report(source, target)
            self.assertTrue(target.is_file(), 'Renderer must publish the six-page PDF')
            reader = PdfReader(target)
            self.assertEqual(len(reader.pages), 6)
            for i, page in enumerate(reader.pages, 1):
                self.assertIn(f'QA section {i}', page.extract_text())
                self.assertIn('Unicode κ Пример → evidence.', page.extract_text())

    def test_renders_four_pages_with_matching_footer(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / 'four.md', Path(tmp) / 'four.pdf'
            source.write_text('<!-- pagebreak -->'.join(f'# Four-page section {i}' for i in range(1, 5)))
            try:
                renderer.render_report(source, target)
            except ValueError as exc:
                self.fail(f'Four explicitly separated pages must render: {exc}')
            pages = PdfReader(target).pages
            self.assertEqual(len(pages), 4)
            for i, page in enumerate(pages, 1):
                self.assertIn(f'Four-page section {i}', page.extract_text())
                self.assertIn(f'{i} / 4', page.extract_text())

    def test_wrong_page_count_or_empty_section_is_rejected_without_output(self):
        cases = ['# One page', '<!-- pagebreak -->'.join(['# Page'] * 5),
                 '<!-- pagebreak -->'.join(['# Page'] * 7),
                 '<!-- pagebreak -->'.join(['# Page'] * 3 + [' ']),
                 '<!-- pagebreak -->'.join(['# Page'] * 5 + [' '])]
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / 'source.md', Path(tmp) / 'output.pdf'
            for text in cases:
                with self.subTest(text=text):
                    source.write_text(text)
                    with self.assertRaisesRegex(ValueError, '6 nonempty'):
                        renderer.render_report(source, target)
                    self.assertFalse(target.exists())

    def test_overflow_rejected_atomically_instead_of_truncated_or_extra_page(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / 'source.md', Path(tmp) / 'output.pdf'
            source.write_text('<!-- pagebreak -->'.join(['# Overflow\n' + ('Too much text. ' * 5000)] + ['# Page'] * 5))
            with self.assertRaisesRegex(ValueError, 'Page 1 overflow'):
                renderer.render_report(source, target)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(tmp).glob('.report-*')), [])

    def test_pipe_table_preserves_headers_cells_and_unicode_bullets(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / 'source.md', Path(tmp) / 'output.pdf'
            source.write_text('<!-- pagebreak -->'.join([
                '# Table QA\n\n| Item | State |\n| :--- | ---: |\n| α | Fixture only |\n\n- No invented results.'] * 6))
            renderer.render_report(source, target)
            text = PdfReader(target).pages[0].extract_text()
            for key in ('Item', 'State', 'α', 'Fixture only', 'No invented results.'):
                self.assertIn(key, text)
            self.assertNotIn('---', text)

    def test_table_preserves_empty_edge_cells_without_false_nonrectangular_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / 'source.md', Path(tmp) / 'output.pdf'
            source.write_text('<!-- pagebreak -->'.join(['# Edge QA\n| First | Last |\n| --- | --- |\n| value ||'] * 6))
            try:
                renderer.render_report(source, target)
            except ValueError as exc:
                self.fail(f'Valid empty edge cell must render: {exc}')
            self.assertIn('value', PdfReader(target).pages[0].extract_text())

    def test_table_only_page_uses_first_visible_cell_for_reopen_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / 'source.md', Path(tmp) / 'output.pdf'
            source.write_text('<!-- pagebreak -->'.join(['|| Visible header |\n| --- | --- |\n| item | body |'] * 6))
            try:
                renderer.render_report(source, target)
            except ValueError as exc:
                self.fail(f'Table with visible cells must render despite blank top-left: {exc}')
            self.assertIn('Visible header', PdfReader(target).pages[0].extract_text())

    def test_dash_only_body_cells_are_preserved_instead_of_treated_as_delimiter(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / 'source.md', Path(tmp) / 'output.pdf'
            source.write_text('<!-- pagebreak -->'.join(['| First | Last |\n| --- | --- |\n| - | - |'] * 6))
            renderer.render_report(source, target)
            text = PdfReader(target).pages[0].extract_text()
            self.assertEqual(text.split().count('-'), 2,
                             'Both literal dash-valued body cells must remain visible')

    def test_existing_and_symlink_targets_cannot_overwrite_source_or_v1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source.md'
            source.write_text('<!-- pagebreak -->'.join(['# Page'] * 6))
            target = root / 'existing.pdf'
            target.write_bytes(b'preserve')
            (root / 'link').symlink_to(root, target_is_directory=True)
            repo = Path(__file__).resolve().parents[1]
            for path in (target, source, root / 'link/new.pdf', repo / 'reports/final/new-qa.pdf'):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'NEW target'):
                    renderer.render_report(source, path)
            self.assertEqual(target.read_bytes(), b'preserve')

    def test_cli_renders_real_six_page_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / 'source.md', Path(tmp) / 'output.pdf'
            source.write_text('<!-- pagebreak -->'.join(['# CLI fixture'] * 6))
            script = Path(__file__).resolve().parents[1] / 'scripts/render_v2_report.py'
            result = subprocess.run([sys.executable, str(script), str(source), str(target)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(len(PdfReader(target).pages), 6)


if __name__ == '__main__':
    unittest.main()
