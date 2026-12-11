"""Offline checks of the release gate in the PyPI workflow."""

import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/publish.yml"


@unittest.skipUnless(WORKFLOW.is_file(), "publish workflow absent")
class Publish(unittest.TestCase):
    def test_publish_requires_matching_version(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        check, publish = workflow.split("  publish:\n")
        self.assertIn("    if: needs.check-version.outputs.publish == 'true'", publish)
        self.assertIn("    needs: check-version", publish)
        self.assertIn("    if: github.ref_type == 'tag' && startsWith(github.ref_name, 'v')", check)
        self.assertIn('uses: actions/setup-python@v5\n        with:\n          python-version: "3.12"',
                      check.split("shell: python")[0])
        self.assertIn("publish: ${{ steps.version.outputs.publish }}", check)
        if sys.version_info < (3, 11):
            self.skipTest("the workflow's Python script uses tomllib")
        script = re.search(r"        shell: python\n        run: \|\n((?:          .*\n)+)", check)
        self.assertIsNotNone(script)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "output"
            (Path(d) / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n')
            for kind, ref, status, allowed in (("tag", "board-kit", 0, ""), ("tag", "V1.2.3", 0, ""),
                                               ("tag", "v1.2.4", 1, ""), ("tag", "v1.2.3", 0, "publish=true"),
                                               ("branch", "main", 0, ""), ("branch", "v1.2.3", 0, "")):
                with self.subTest(kind=kind, ref=ref):
                    out.write_text("")
                    env = dict(os.environ, GITHUB_REF_TYPE=kind, GITHUB_REF_NAME=ref, GITHUB_OUTPUT=str(out))
                    result = subprocess.run([sys.executable, "-c", textwrap.dedent(script[1])], cwd=d,
                                            env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, status, result.stderr)
                    self.assertEqual(out.read_text().strip(), allowed)
