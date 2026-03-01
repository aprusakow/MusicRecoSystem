from flask_login import UserMixin
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), index=True, unique=True)
    password = db.Column(db.String(128))
    ratings_given = db.relationship('Rating', backref='user', lazy=True)
    preferred_genres = db.Column(db.String(256), default='')

    def __repr__(self):
        return f'<User {self.username}>'


class Track(db.Model):
    track_id = db.Column(db.String(128), primary_key=True)
    track_name = db.Column(db.String(256))
    artists = db.Column(db.String(256))
    popularity = db.Column(db.Integer)
    explicit = db.Column(db.Boolean)
    track_genre = db.Column(db.String(128))
    danceability = db.Column(db.Float)
    energy = db.Column(db.Float)
    key = db.Column(db.Integer)
    loudness = db.Column(db.Float)
    mode = db.Column(db.Integer)
    speechiness = db.Column(db.Float)
    acousticness = db.Column(db.Float)
    instrumentalness = db.Column(db.Float)
    liveness = db.Column(db.Float)
    valence = db.Column(db.Float)
    tempo = db.Column(db.Float)
    track_URI = db.Column(db.String(256))

    def __repr__(self):
        return f'<Track {self.track_name} - {self.artists}>'


class Rating(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    track_id = db.Column(db.String(128), db.ForeignKey('track.track_id'), nullable=False)
    rating = db.Column(db.Integer, nullable=False)

    def __repr__(self):
        return f'<Rating {self.user_id} {self.track_id} {self.rating}>'


class Metrics(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    algorithm = db.Column(db.String(80), nullable=False)
    tracks_rated = db.Column(db.Integer, nullable=False)
    k = db.Column(db.Integer, nullable=False)
    precision = db.Column(db.Float)
    recall = db.Column(db.Float)
    map = db.Column(db.Float)
    ndcg = db.Column(db.Float)
    satisfaction = db.Column(db.Integer)

    def __repr__(self):
        return f"<Metrics user_id={self.user_id}, tracks_rated={self.tracks_rated}>"