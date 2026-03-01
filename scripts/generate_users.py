import random
import logging
from collections import defaultdict
from app import app, db
from models import User, Track, Rating
from sqlalchemy import text

# ============================================================================
# KONFIGURACJA
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

BATCH_SIZE = 50
TARGET_TOTAL = 50
TARGET_PREFERRED = 25

# Parametry dobrane empirycznie, żeby uzyskać odpowiedni rozkład ocen
MOOD_SCORE_THRESHOLD = 0.65
MOOD_SCORE_MULTIPLIER = 2.2


# ============================================================================
# DEFINICJE NASTROJÓW
# ============================================================================

# Zakresy dobrane intuicyjnie

MOOD_PROFILES = {
    'sad': {
        'valence':      (0.0, 0.35),
        'energy':       (0.0, 0.45),
        'acousticness': (0.4, 1.0),
    },
    'happy': {
        'valence':      (0.65, 1.0),
        'energy':       (0.5, 1.0),
        'danceability': (0.5, 1.0),
    },
    'energetic': {
        'energy':   (0.75, 1.0),
        'tempo':    (120, 220),
        'loudness': (-10, 0),
    },
    'mellow': {
        'energy':       (0.0, 0.45),
        'acousticness': (0.4, 1.0),
        'valence':      (0.3, 0.7),
    },
    'dark': {
        'valence':      (0.0, 0.35),
        'energy':       (0.5, 1.0),
        'acousticness': (0.0, 0.4),
    },
    'intense': {
        'energy':   (0.75, 1.0),
        'loudness': (-8, 0),
        'valence':  (0.0, 0.5),
    },
    'romantic': {
        'valence':      (0.4, 0.8),
        'energy':       (0.0, 0.55),
        'acousticness': (0.3, 1.0),
    },
    'focus': {
        'instrumentalness': (0.3, 1.0),
        'energy':           (0.3, 0.7),
        'speechiness':      (0.0, 0.1),
    },
    'acoustic': {
        'acousticness':     (0.6, 1.0),
        'instrumentalness': (0.0, 0.6),
    },
    'electronic': {
        'acousticness':     (0.0, 0.2),
        'instrumentalness': (0.4, 1.0),
        'danceability':     (0.55, 1.0),
    },
}

ALL_MOODS   = list(MOOD_PROFILES.keys())


# ============================================================================
# PROFIL UŻYTKOWNIKA
# ============================================================================

def create_user_profile(all_genres):
    """
    Losuje unikalny profil użytkownika na podstawie preferencji gatunkowych i dominującego nastroju.

    Parametry losowane per użytkownik:
      - 1 dominujący nastrój

    Args:
        all_genres: Lista wszystkich gatunków dostępnych w bazie.

    Returns:
        dict: Profil użytkownika.
    """
    # 75% użytkowników ma 1 preferowany gatunek, 25% ma 2-4
    num_genres = 1 if random.random() < 0.75 else random.randint(2, 4)
    preferred_genres = random.sample(all_genres, min(num_genres, len(all_genres)))
    dominant_mood    = random.choice(ALL_MOODS)

    return {
        'preferred_genres': preferred_genres,
        'dominant_mood':    dominant_mood
    }


# ============================================================================
# OBLICZANIE OCENY
# ============================================================================

def _mood_score(track, mood_name):
    """
    Oblicza stopień dopasowania utworu do danego nastroju (0.0-1.0).

    Dla każdej cechy zdefiniowanej w profilu nastroju sprawdzane jest,
    czy wartość utworu mieści się w preferowanym zakresie. Cechy spoza
    zakresu nie są dyskwalifikowane - otrzymują ocenę częściową malejącą
    wraz z odległością od granicy. Wynik końcowy to średnia po wszystkich
    sprawdzonych cechach, jeśli znajduje się poniżej wartości
    MOOD_SCORE_THRESHOLD, w przeciwnym przypadku jest redukowany do 0.0.

    Args:
        track:     Obiekt Track z bazy danych.
        mood_name: Nazwa nastroju z MOOD_PROFILES.

    Returns:
        float: Dopasowanie 0.0-1.0.
    """

    profile = MOOD_PROFILES[mood_name]
    hits = 0.0

    for feature, (low, high) in profile.items():
        value = getattr(track, feature, None)
        if value is None:
            continue

        if low <= value <= high:
            hits += 1.0
        else:
            boundary = low if value < low else high
            # Normalizacja odległości dla cech o różnych skalach
            if feature == 'loudness':
                dist = abs(value - boundary) / 20
            elif feature == 'tempo':
                dist = abs(value - boundary) / 60
            else:
                dist = abs(value - boundary)
            hits += max(0.0, 1.0 - dist * 2)
    score = hits / len(profile)
    return score if score >= MOOD_SCORE_THRESHOLD else 0.0


def calculate_rating(track, profile):
    """
    Oblicza ocenę utworu (1-5) na podstawie profilu użytkownika.

    Ocena końcowa składa się z dwóch składników:

      r = genre_score + MOOD_SCORE_MULTIPLIER * mood_score

      Gdzie:
        genre_score = 3.0 jeśli gatunek utworu należy do preferowanych, 1.0 w przeciwnym razie
        MOOD_SCORE_MULTIPLIER = waga nastroju (dobrana empirycznie, aby uzyskać odpowiedni rozkład ocen)
        mood_score  = wynik dopasowania cech audio do dominującego nastroju , (0.0-1.0), lub 0.0 jeśli
                      wynik spada poniżej progu MOOD_SCORE_THRESHOLD

    Wynik r jest zaokrąglany w dół do najbliższej liczby całkowitej - w rezultacie oceny są rozłożone w zakresie 1-5,
    przy czym utwory z preferowanych gatunków mogą otrzymać oceny 3-5, a pozostałe 1-3, w zależności od dopasowania nastroju.

    Args:
        track:   Obiekt Track.
        profile: Profil użytkownika z create_user_profile().

    Returns:
        int: Ocena 1-5.
    """

    mood = _mood_score(track, profile['dominant_mood'])
    genre_score = 3.0 if track.track_genre in profile['preferred_genres'] else 1.0
    r = genre_score + MOOD_SCORE_MULTIPLIER * mood
    return int(r)

# ============================================================================
# INDEKS GATUNKÓW
# ============================================================================

def _build_tracks_by_genre_index(all_tracks):
    """
    Buduje indeks {genre: [tracks]} raz dla wszystkich użytkowników,
    żeby unikać filtrowania listy 9400 elementów per użytkownik.

    Returns:
        dict: {genre: list[Track]}
    """
    index = defaultdict(list)
    for track in all_tracks:
        if track.track_genre:
            index[track.track_genre].append(track)
    return dict(index)


# ============================================================================
# BUDOWANIE OCEN DLA UŻYTKOWNIKA
# ============================================================================

def _build_ratings_for_user(user_id, profile, tracks_by_genre, all_tracks):
    """
    Przygotowuje listę obiektów Rating dla użytkownika (bez zapisu do bazy).

    25 ocen pochodzi z preferowanych gatunków, 25 z pozostałych.
    Jeśli preferowanych jest mniej niż 25, brakujące miejsca
    są uzupełniane z pozostałych gatunków.

    Args:
        user_id:         ID użytkownika.
        profile:         Profil użytkownika z create_user_profile().
        tracks_by_genre: Prebudowany indeks {genre: [tracks]}.
        all_tracks:      Lista wszystkich utworów.

    Returns:
        list[Rating]: Lista obiektów Rating gotowych do bulk insert.
    """
    preferred_genres = set(profile['preferred_genres'])

    preferred_tracks = []
    for genre in preferred_genres:
        preferred_tracks.extend(tracks_by_genre.get(genre, []))

    preferred_track_ids = {t.track_id for t in preferred_tracks}
    other_tracks = [t for t in all_tracks if t.track_id not in preferred_track_ids]

    actual_preferred = min(TARGET_PREFERRED, len(preferred_tracks))
    actual_other     = min(TARGET_TOTAL - actual_preferred, len(other_tracks))

    if actual_preferred < TARGET_PREFERRED:
        logger.warning(
            f"Użytkownik {user_id}: tylko {actual_preferred}/{TARGET_PREFERRED} "
            f"preferowanych utworów (gatunki: {list(preferred_genres)})"
        )

    selected = (
        random.sample(preferred_tracks, actual_preferred) +
        random.sample(other_tracks, actual_other)
    )

    return [
        Rating(
            user_id=user_id,
            track_id=track.track_id,
            rating=calculate_rating(track, profile)
        )
        for track in selected
    ]


# ============================================================================
# POKRYCIE WSZYSTKICH UTWORÓW
# ============================================================================

def ensure_all_tracks_rated(all_tracks, all_genres, existing_user_count):
    """
    Tworzy dodatkowych użytkowników, aż każdy utwór ma przynajmniej jedną ocenę.

    Coverage user:
      - zawsze ma 50 ocen,
      - zachowuje logikę 25 preferred + 25 other,
      - najpierw losuje z utworów bez ocen (unrated),
      - brakujące dobiera z już ocenionych (rated).
    """

    logger.info("\n=== Sprawdzanie pokrycia wszystkich utworów ===")

    rated_ids = set(
        row.track_id
        for row in db.session.execute(
            text("SELECT DISTINCT track_id FROM rating")
        ).fetchall()
    )

    unrated = [t for t in all_tracks if t.track_id not in rated_ids]

    logger.info(f"Utworów bez ocen: {len(unrated)}/{len(all_tracks)}")

    if not unrated:
        logger.info("Wszystkie utwory mają przynajmniej jedną ocenę!")
        return existing_user_count

    coverage_count = 0
    max_iterations = len(all_tracks) + 10

    unrated_set  = set(unrated)
    rated_tracks = [t for t in all_tracks if t.track_id in rated_ids]

    while unrated and coverage_count < max_iterations:
        profile = create_user_profile(all_genres)
        username = f"coverage_user_{existing_user_count + coverage_count + 1:04d}"

        user = User(
            username=username,
            password="password123",
            preferred_genres=",".join(profile['preferred_genres'])
        )
        db.session.add(user)
        db.session.flush()

        preferred_genres = set(profile['preferred_genres'])


        unrated_preferred = [t for t in unrated if t.track_genre in preferred_genres]
        unrated_other = [t for t in unrated if t.track_genre not in preferred_genres]

        selected = []

        take_pref_unrated = min(TARGET_PREFERRED, len(unrated_preferred))
        take_other_unrated = min(TARGET_TOTAL - TARGET_PREFERRED,
                                 len(unrated_other))

        if take_pref_unrated > 0: selected.extend(random.sample(unrated_preferred, take_pref_unrated))
        if take_other_unrated > 0: selected.extend(random.sample(unrated_other, take_other_unrated))

        selected_ids = {t.track_id for t in selected}

        rated_preferred = [
            t for t in rated_tracks
            if t.track_genre in preferred_genres and t.track_id not in selected_ids
        ]
        rated_other = [
            t for t in rated_tracks
            if t.track_genre not in preferred_genres and t.track_id not in selected_ids
        ]

        missing_pref = TARGET_PREFERRED - sum(1 for t in selected if t.track_genre in preferred_genres)
        if missing_pref > 0:
            take = min(missing_pref, len(rated_preferred))
            if take > 0: selected.extend(random.sample(rated_preferred, take))

        missing_other = (TARGET_TOTAL - TARGET_PREFERRED) - sum(
            1 for t in selected if t.track_genre not in preferred_genres)
        if missing_other > 0:
            take = min(missing_other, len(rated_other))
            if take > 0: selected.extend(random.sample(rated_other, take))

        ratings = [
            Rating(user_id=user.id, track_id=t.track_id, rating=calculate_rating(t, profile))
            for t in selected
        ]
        db.session.bulk_save_objects(ratings)
        db.session.commit()


        newly_rated = [t for t in selected if t in unrated_set]
        unrated_set  -= set(newly_rated)
        rated_tracks += newly_rated
        unrated       = list(unrated_set)


        coverage_count += 1

    if unrated:
        logger.warning(
            f"Osiągnięto limit iteracji ({max_iterations}), "
            f"pozostało {len(unrated)} nieocenionych utworów!"
        )

    logger.info(f"\nUtworzona łączna liczba coverage users: {coverage_count}")
    return existing_user_count + coverage_count

# ============================================================================
# GŁÓWNA FUNKCJA
# ============================================================================

def generate_synthetic_users(num_users=500):
    """
    Generuje syntetycznych użytkowników z ocenami.

    Użytkownicy i oceny commitowane są w batchach po BATCH_SIZE,
    co redukuje liczbę transakcji bazodanowych.

    Args:
        num_users: Docelowa liczba syntetycznych użytkowników.
    """

    logger.info("=" * 70)
    logger.info("GENEROWANIE SYNTETYCZNYCH UŻYTKOWNIKÓW")
    logger.info(f"Batch size: {BATCH_SIZE}")
    logger.info("=" * 70)

    all_tracks = Track.query.all()
    all_genres = list({t.track_genre for t in all_tracks if t.track_genre})

    logger.info(f"Załadowano {len(all_tracks)} utworów z bazy")
    logger.info(f"Gatunków: {len(all_genres)}")
    logger.info(f"Nastrojów: {len(ALL_MOODS)} ({', '.join(ALL_MOODS)})")

    tracks_by_genre = _build_tracks_by_genre_index(all_tracks)
    logger.info(f"Zbudowano indeks gatunków: {len(tracks_by_genre)} gatunków")
    logger.info(f"\n=== Generowanie {num_users} użytkowników (batch={BATCH_SIZE}) ===")

    user_count      = 0
    pending_ratings = []

    for i in range(num_users):
        profile  = create_user_profile(all_genres)
        username = f"synth_user_{i + 1:04d}"

        user = User(
            username=username,
            password="password123",
            preferred_genres=",".join(profile['preferred_genres'])
        )
        db.session.add(user)
        db.session.flush()

        pending_ratings.extend(
            _build_ratings_for_user(user.id, profile, tracks_by_genre, all_tracks)
        )
        user_count += 1

        if (i + 1) % BATCH_SIZE == 0:
            db.session.bulk_save_objects(pending_ratings)
            db.session.commit()
            pending_ratings = []
            logger.info(f"  Postęp: {i + 1}/{num_users} użytkowników")

    # Ostatni niepełny batch
    if pending_ratings:
        db.session.bulk_save_objects(pending_ratings)
        db.session.commit()
        logger.info(f"  Postęp: {num_users}/{num_users} użytkowników")

    logger.info(f"Utworzono {user_count} użytkowników")

    total_users = ensure_all_tracks_rated(all_tracks, all_genres, user_count)

    # Podsumowanie przez raw SQL - szybsze niż ORM przy dużych danych
    total_ratings = db.session.execute(
        text("SELECT COUNT(*) FROM rating")
    ).scalar()

    rating_distribution = db.session.execute(
        text("SELECT rating, COUNT(*) as cnt FROM rating GROUP BY rating ORDER BY rating")
    ).fetchall()

    logger.info("\n" + "=" * 70)
    logger.info("PODSUMOWANIE")
    logger.info("=" * 70)
    logger.info(f"Łączna liczba użytkowników : {total_users}")
    logger.info(f"Łączna liczba ocen         : {total_ratings}")
    logger.info(f"Średnia ocen na użytkownika: {total_ratings / total_users:.1f}")
    logger.info("\nRozkład ocen:")
    for row in rating_distribution:
        count = row.cnt
        bar   = "=" * (count * 40 // total_ratings)
        logger.info(f"  {row.rating}  {bar}  {count:6d}  ({count / total_ratings * 100:.1f}%)")
    logger.info("=" * 70)
    logger.info("ZAKOŃCZONO POMYŚLNIE")


# ============================================================================
# URUCHOMIENIE
# ============================================================================

if __name__ == '__main__':
    with app.app_context():
        response = input("Czy usunąć istniejących użytkowników i oceny? (tak/nie): ")

        if response.lower() in ['tak', 'yes', 't', 'y']:
            logger.info("Usuwanie starych danych...")
            db.session.execute(text("DELETE FROM rating"))
            db.session.execute(text("DELETE FROM user"))
            db.session.commit()
            logger.info("Usunięto stare dane")

        num_users = int(input("Ile użytkowników wygenerować? (domyślnie 500): ") or "500")
        generate_synthetic_users(num_users=num_users)