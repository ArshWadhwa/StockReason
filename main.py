"""StockReason Root Server Entrypoint."""

import argparse
import sys
from pathlib import Path
import uvicorn

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from api.main import app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Serve the saved snapshot with no automatic refresh.")
    args = parser.parse_args()
    app.state.auto_refresh = not args.offline
    print("=" * 60)
    print(">>> Starting StockReason Intelligence API on http://localhost:8000")
    print(">>> Interactive API Docs available at http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
