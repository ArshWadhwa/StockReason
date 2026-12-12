import runpy
import pytest


def test_numbered_training_diagnostic_requires_existing_model(tmp_path):
    main = runpy.run_path('pipeline/06_training.py')['main']
    main.__globals__['MODELS_DIR'] = tmp_path
    with pytest.raises(FileNotFoundError, match='Required'):
        main()
