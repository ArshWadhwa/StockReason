from pathlib import Path


def test_published_archive_claims_match_replay():
    readme = Path('README.md').read_text()
    docs = Path('docs/results.md').read_text()
    for text in (readme, docs):
        assert '46.75%' in text and '₹105.43' in text
        assert '84.33%' in text and '52.66%' in text
        assert '104 columns' in text
        assert '51.52%' not in text
