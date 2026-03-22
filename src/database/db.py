"""
DB connection manager using SQLAlchemy.
Handles engine creation, session management, and table initialization.
"""

import logging
from urllib.parse import quote_plus
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from src.database.models import Base
from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, config: ConfigLoader):
        db_cfg = config.get_section("database")

        #encodes spl characters like @ % # in psw
        password = quote_plus(db_cfg['password'])

        self.db_url = (
            f"postgresql://{db_cfg['user']}:{password}"
            f"@{db_cfg['host']}:{db_cfg['port']}/{db_cfg['name']}"
        )

        print(f"[DatabaseManager] Connecting to: "
              f"{db_cfg['host']}:{db_cfg['port']}/{db_cfg['name']}")

        self.engine = create_engine(
            self.db_url,
            pool_pre_ping=True,
            echo=False
        )

        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False
        )

        self._init_tables()

    def _init_tables(self):
        try:
            Base.metadata.create_all(self.engine)
            logger.info("Database tables verified/created.")
            print("[DatabaseManager] Tables ready.")
        except Exception as e:
            logger.error(f"Failed to initialize tables: {e}")
            raise

    def get_session(self) -> Session:
        return self.SessionLocal()

    def test_connection(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            print("[DatabaseManager] Connection test passed.")
            return True
        except Exception as e:
            logger.error(f"DB connection test failed: {e}")
            print(f"[DatabaseManager] Connection FAILED: {e}")
            return False

    def close(self):
        self.engine.dispose()
        logger.info("Database engine disposed.")
        print("[DatabaseManager] Connection closed.")