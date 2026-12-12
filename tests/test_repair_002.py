from pathlib import Path


def test_empty_landing_uses_no_example_recommendations():
    landing = Path('frontend/src/components/LandingHome.tsx').read_text()
    assert '1298.5' not in landing and "'BUY'" not in landing
    assert 'Market data unavailable' in landing
