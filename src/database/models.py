"""Database models used by the offline autonomous agent platform."""

from sqlalchemy import Column, Integer, String, DateTime, Boolean, Text, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.sql import func
from datetime import datetime

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    email = Column(String, unique=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    last_active = Column(DateTime(timezone=True), server_default=func.now())
    
    # Progress tracking
    total_xp = Column(Integer, default=0)
    level = Column(Integer, default=1)
    streak_days = Column(Integer, default=0)
    
    def to_dict(self):
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_active": self.last_active.isoformat() if self.last_active else None,
            "total_xp": self.total_xp,
            "level": self.level,
            "streak_days": self.streak_days
        }

class UserProgress(Base):
    __tablename__ = "user_progress"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False)
    activity_type = Column(String, nullable=False)  # grammar, vocabulary, conversation, etc.
    activity_data = Column(Text)  # JSON string with activity details
    xp_earned = Column(Integer, default=0)
    completed_at = Column(DateTime(timezone=True), server_default=func.now())
    
    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "activity_type": self.activity_type,
            "activity_data": self.activity_data,
            "xp_earned": self.xp_earned,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None
        }

class VocabularyWord(Base):
    __tablename__ = "vocabulary_words"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False)
    word = Column(String, nullable=False)
    definition = Column(Text)
    example_sentence = Column(Text)
    learned_at = Column(DateTime(timezone=True), server_default=func.now())
    review_count = Column(Integer, default=0)
    last_reviewed = Column(DateTime(timezone=True))
    mastery_level = Column(Integer, default=1)  # 1-5 scale
    
    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "word": self.word,
            "definition": self.definition,
            "example_sentence": self.example_sentence,
            "learned_at": self.learned_at.isoformat() if self.learned_at else None,
            "review_count": self.review_count,
            "last_reviewed": self.last_reviewed.isoformat() if self.last_reviewed else None,
            "mastery_level": self.mastery_level
        }

class Achievement(Base):
    __tablename__ = "achievements"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False)
    achievement_name = Column(String, nullable=False)
    achievement_type = Column(String, nullable=False)  # level_up, streak, perfect_quiz, etc.
    description = Column(Text)
    xp_reward = Column(Integer, default=0)
    unlocked_at = Column(DateTime(timezone=True), server_default=func.now())
    
    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "achievement_name": self.achievement_name,
            "achievement_type": self.achievement_type,
            "description": self.description,
            "xp_reward": self.xp_reward,
            "unlocked_at": self.unlocked_at.isoformat() if self.unlocked_at else None
        }

class ConversationSession(Base):
    __tablename__ = "conversation_sessions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False)
    session_type = Column(String, nullable=False)  # conversation, pronunciation, etc.
    duration_minutes = Column(Integer, default=0)
    transcript = Column(Text)  # JSON string of conversation
    feedback = Column(Text)
    xp_earned = Column(Integer, default=0)
    started_at = Column(DateTime(timezone=True), server_default=func.now())
    ended_at = Column(DateTime(timezone=True))
    
    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "session_type": self.session_type,
            "duration_minutes": self.duration_minutes,
            "transcript": self.transcript,
            "feedback": self.feedback,
            "xp_earned": self.xp_earned,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None
        }
