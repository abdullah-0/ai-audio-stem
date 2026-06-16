import logging


def setup_logging() -> None:
    """Log lifecycle and errors to stdout. Called once from main.py at startup."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
