import logging
from datetime import datetime
from sqlalchemy.orm import Session
from src.database.models import VisitorLog

logger = logging.getLogger(__name__)


class VisitorCounter:
    def __init__(self, session: Session):
        self.session = session

        # Set of person_uids seen this session — never double counts
        self.seen_persons: set[str] = set()

        # Track total event count
        self.total_events: int = 0

        # Session start time
        self.session_start: datetime = datetime.utcnow()

        print("[VisitorCounter] Initialized. Unique count: 0")

    def record_entry(self, person_uid: str) -> bool:
        self.total_events += 1
        is_new_unique = person_uid not in self.seen_persons

        if is_new_unique:
            self.seen_persons.add(person_uid)
            logger.info(
                f"New unique visitor: {person_uid} | "
                f"Total unique: {self.unique_count}"
            )

        return is_new_unique

    @property
    def unique_count(self) -> int:
        return len(self.seen_persons)

    def get_summary(self) -> dict:
        duration = (datetime.utcnow() - self.session_start).seconds
        return {
            "unique_visitors": self.unique_count,
            "total_events": self.total_events,
            "duration_seconds": duration,
            "persons_seen": sorted(list(self.seen_persons))
        }

    def save_to_db(self) -> None:
        try:
            log = VisitorLog(
                date=datetime.utcnow(),
                unique_visitor_count=self.unique_count,
                total_events=self.total_events,
                notes=f"Session duration: "
                      f"{(datetime.utcnow() - self.session_start).seconds}s"
            )
            self.session.add(log)
            self.session.commit()
            logger.info(
                f"Visitor log saved: {self.unique_count} unique visitors"
            )
            print(f"[VisitorCounter] Session saved to DB → "
                  f"{self.unique_count} unique visitors")
        except Exception as e:
            self.session.rollback()
            logger.error(f"Failed to save visitor log: {e}")

    def print_summary(self) -> None:
        summary = self.get_summary()
        print("\n" + "=" * 50)
        print("       VISITOR SESSION SUMMARY")
        print("=" * 50)
        print(f"  Unique Visitors   : {summary['unique_visitors']}")
        print(f"  Total Events      : {summary['total_events']}")
        print(f"  Duration          : {summary['duration_seconds']}s")
        print(f"  Persons Seen      : {', '.join(summary['persons_seen'])}")
        print("=" * 50 + "\n")