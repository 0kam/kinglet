# Written with Codex (OpenAI) under the author's direction. See paper/README.md.
import unittest

from names.build_taxonomy_synonyms import matches


class TaxonomyMatches(unittest.TestCase):
    def test_uses_only_unique_unmatched_bird_names(self):
        def bird(name, code, group="Aves"):
            return dict(scientific_name=name, ebird_code=code, taxon_group=group)

        def model(label, code):
            return dict(label=label, ebird=code)

        birds = [bird("Current", "ok"), bird("Same", "exact"), bird("New", "split"),
                 bird("Existing", "other"), bird("Name A", "shared"), bird("Name B", "shared"),
                 bird("Ambiguous", "amb"), bird("Frog", "frog", "Amphibia"), bird("Unknown", "")]
        classes = [model("Older", "ok"), model("Same", "exact"), model("Existing", "split"),
                   model("Older A", "shared"), model("One", "amb"), model("Two", "amb"),
                   model("Another frog", "frog"), model("Blank", "")]
        self.assertEqual(list(matches(birds, classes)), [("ok", "Current", "Older", "rename")])
