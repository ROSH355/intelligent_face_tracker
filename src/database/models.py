"""
SQLAlchemy ORM models for the face tracker system
"""

from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Float,
    DateTime, Boolean, ForeignKey, Text
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class Person(Base):
    __tablename__ = "persons"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_uid = Column(String(64), unique=True, nullable=False)  # e.g. "PERSON_001"
    first_seen = Column(DateTime, default=datetime.utcnow)
    last_seen = Column(DateTime, default=datetime.utcnow)
    visit_count = Column(Integer, default=1)
    embedding_path = Column(String(256))   # path to saved .npy embedding file
    crop_image_path = Column(String(256))  # path to first seen face crop

    events = relationship("FaceEvent", back_populates="person")

    def __repr__(self):
        return f"<Person uid={self.person_uid} visits={self.visit_count}>"


class FaceEvent(Base):
    __tablename__ = "face_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_uid = Column(String(64), ForeignKey("persons.person_uid"), nullable=False)
    event_type = Column(String(10), nullable=False)   # "ENTRY" or "EXIT"
    timestamp = Column(DateTime, default=datetime.utcnow)
    frame_number = Column(Integer)
    confidence = Column(Float)
    crop_image_path = Column(String(256))
    bbox_x1 = Column(Integer)
    bbox_y1 = Column(Integer)
    bbox_x2 = Column(Integer)
    bbox_y2 = Column(Integer)

    person = relationship("Person", back_populates="events")

    def __repr__(self):
        return f"<FaceEvent {self.event_type} person={self.person_uid} t={self.timestamp}>"


class VisitorLog(Base):
    __tablename__ = "visitor_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(DateTime, default=datetime.utcnow)
    unique_visitor_count = Column(Integer, default=0)
    total_events = Column(Integer, default=0)
    notes = Column(Text, nullable=True)

    def __repr__(self):
        return f"<VisitorLog date={self.date} visitors={self.unique_visitor_count}>"