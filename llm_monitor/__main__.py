"""python3 -m llm_monitor"""

import logging
import sys

from . import config
from .collector import Collector
from .server import make_server
from .store import Store


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        cfg = config.load()
        store = Store(cfg.db, cfg.retention_days)
        collector = Collector(cfg, store)
    except (OSError, ValueError) as e:
        sys.exit(f"llm-monitor: {e}")
    server = make_server(cfg, collector, store)
    collector.start()
    logging.info("http://%s:%s/", cfg.bind, cfg.port)
    if cfg.bind not in ("127.0.0.1", "::1", "localhost"):
        logging.warning("bound to %s: there is no authentication, restrict access with a firewall", cfg.bind)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        collector.stop()


if __name__ == "__main__":
    main()
