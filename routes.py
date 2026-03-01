import logging
import pandas as pd
import random
from flask import (
    Blueprint, flash, jsonify, redirect, render_template, request, session,
    url_for, current_app
)
from werkzeug.security import check_password_hash, generate_password_hash
from recommendations import (
    collaborative_filtering, content_based_filtering, hybrid_recommendation
)
from models import Rating, Track, User, Metrics, db

# ============================================================================
# KONFIGURACJA
# ============================================================================

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

bp = Blueprint("main", __name__)

TRACKS_TO_RATE = 50
MILESTONE_RATINGS = [5, 15, 30, 50]
PREFERRED_TRACKS_RATIO = 0.6


# ============================================================================
# FUNKCJE POMOCNICZE
# ============================================================================

def _generate_random_tracks(user, rated_tracks, tracks_needed):
    """
    Generuje losową listę utworów do oceny.

    60% utworów pochodzi z preferowanych gatunków użytkownika,
    40% z pozostałych gatunków. Lista jest następnie tasowana.

    Args:
        user: Obiekt użytkownika.
        rated_tracks: Zbiór ID utworów już ocenionych.
        tracks_needed: Liczba utworów do wygenerowania.

    Returns:
        list: Lista obiektów Track.
    """
    preferred_genres = user.preferred_genres.split(",") if user.preferred_genres else []
    random_tracks = []

    num_preferred = int(tracks_needed * PREFERRED_TRACKS_RATIO)
    preferred_tracks = [
        track for genre in preferred_genres
        for track in Track.query.filter(Track.track_genre == genre).all()
        if track.track_id not in rated_tracks
    ]
    if preferred_tracks:
        random_tracks.extend(
            random.sample(preferred_tracks, min(num_preferred, len(preferred_tracks)))
        )

    num_other = tracks_needed - len(random_tracks)
    if num_other > 0:
        other_tracks = [
            track for track in Track.query.filter(
                Track.track_genre.notin_(preferred_genres)
            ).all()
            if track.track_id not in rated_tracks
        ]
        if other_tracks:
            random_tracks.extend(
                random.sample(other_tracks, min(num_other, len(other_tracks)))
            )

    random.shuffle(random_tracks)
    return random_tracks


def _generate_recommendations(user_id, user_count, tracks):
    """
    Generuje rekomendacje przy użyciu trzech algorytmów.

    W obecnej wersji progamu działają wszystkie trzy algorytmy, ale
    w przypadu zbudowania bazy od nowa i dodania nowych użytkowników,
    dodano warunek minimalnej liczby użytkowników dla CF i Hybrid (domślnie 3):
    Content-Based Filtering jest zawsze dostępny.
    Collaborative Filtering i Hybrid wymagają minimalnej liczby użytkowników.

    Args:
        user_id: ID użytkownika.
        user_count: Liczba użytkowników w systemie.
        tracks: Lista wszystkich utworów.

    Returns:
        tuple: (content_based_recs, collaborative_recs, hybrid_recs)
    """
    user_ratings = [(r.user_id, r.track_id, r.rating) for r in Rating.query.all()]
    random_tracks_ids = session.get("random_tracks", [])

    content_based_recs = content_based_filtering(
        user_id, tracks, random_tracks_ids=random_tracks_ids
    )
    content_based_recs = [(track, 'content_based') for track in content_based_recs]

    collaborative_recs = []
    hybrid_recs = []

    min_users = current_app.config.get("MIN_USERS_FOR_COLLABORATIVE", 5)
    if user_count >= min_users:
        cf_result = collaborative_filtering(
            user_id, user_ratings, tracks, random_tracks_ids=random_tracks_ids
        )
        collaborative_recs = [(track, 'collaborative') for track in cf_result]

        try:
            hybrid_result = hybrid_recommendation(user_id, random_tracks_ids=random_tracks_ids)
            hybrid_recs = [(track, 'hybrid') for track in hybrid_result]
        except Exception as e:
            logging.error(f"Błąd generowania rekomendacji Hybrid: {e}")
            flash(f"Error generating hybrid recommendations: {e}", "error")

    for algo, key in [('CBF', 'cbf_metrics'), ('CF', 'cf_metrics'), ('Hybrid', 'hybrid_metrics')]:
        metrics = session.get(key, {})
        if metrics:
            logging.info(f"Metryki {algo}: {metrics}")

    return content_based_recs, collaborative_recs, hybrid_recs


def _calculate_next_milestone(rated_tracks_count):
    """
    Oblicza następny milestone do osiągnięcia.

    Args:
        rated_tracks_count: Liczba ocenionych utworów.

    Returns:
        int: Liczba ocen wymagana do następnego milestone.
    """
    for milestone in MILESTONE_RATINGS:
        if rated_tracks_count < milestone:
            return milestone
    return TRACKS_TO_RATE


# ============================================================================
# ENDPOINTTY - AUTENTYKACJA I STRONY PODSTAWOWE
# ============================================================================

@bp.route("/")
def index():
    """Wyświetla stronę główną aplikacji."""
    return render_template("index.html")


@bp.route("/register", methods=["GET", "POST"])
def register():
    """
    Obsługuje rejestrację nowego użytkownika.

    Użytkownik wybiera 1–4 preferowane gatunki muzyczne.
    Po pomyślnej rejestracji następuje przekierowanie na stronę logowania.
    """
    genres = [g[0] for g in db.session.query(Track.track_genre).distinct().all()]

    if request.method == "GET":
        session.pop('_flashes', None)
        return render_template("register.html", genres=genres)

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "").strip()
    preferred_genres = request.form.getlist("preferred_genres")

    if not username or not password:
        flash("Please enter both username and password", "error")
        return render_template("register.html", genres=genres)

    if not preferred_genres:
        flash("Please select at least one preferred genre", "error")
        return render_template("register.html", genres=genres)

    if len(preferred_genres) > 4:
        flash("Please select at most 4 preferred genres", "error")
        return render_template("register.html", genres=genres)

    if User.query.filter_by(username=username).first():
        flash("Username already exists", "error")
        return render_template("register.html", genres=genres)

    new_user = User(
        username=username,
        password=generate_password_hash(password),
        preferred_genres=",".join(preferred_genres)
    )
    db.session.add(new_user)
    db.session.commit()

    session.pop('_flashes', None)
    flash("Registration successful! Please log in.", "success")
    return redirect(url_for("main.login"))


@bp.route("/login", methods=["GET", "POST"])
def login():
    """
    Obsługuje logowanie użytkownika.

    Po pomyślnym logowaniu użytkownik jest przekierowywany
    na stronę z ocenianiem utworów i rekomendacjami.
    """
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            session["user_id"] = user.id
            session["username"] = user.username
            flash("Login successful!", "success")
            return redirect(url_for("main.recommendations"))

        flash("Invalid username or password", "error")

    return render_template("login.html")


@bp.route("/logout")
def logout():
    """Wylogowuje użytkownika i czyści sesję."""
    session.clear()
    return redirect(url_for("main.index"))


# ============================================================================
# ENDPOINTY - OCENIANIE UTWORÓW I REKOMENDACJE
# ============================================================================

@bp.route("/recommendations", methods=["GET", "POST"])
def recommendations():
    """
    Główny endpoint obsługujący cykl oceniania utworów i generowania rekomendacji.

    Użytkownik ocenia utwory muzyczne w 4 etapach. Po osiągnięciu milestones
    (5, 15, 30, 50 ocen) generowane są rekomendacje trzema algorytmami.
    Lista utworów do oceny jest generowana raz na początku sesji.
    """
    user_id = session.get("user_id")
    if not user_id:
        return redirect(url_for("main.login"))

    user = User.query.get(user_id)
    rated_tracks_count = len(user.ratings_given)
    rated_tracks = {rating.track_id: rating.rating for rating in user.ratings_given}

    return_to_rating = request.args.get("return_to_rating", default=False, type=bool)
    show_recommendations = request.args.get("show_recommendations", default=False, type=bool)

    if return_to_rating:
        session.pop("show_recommendations", None)
        show_recommendations = False
        logging.debug("Reset: powrót do oceniania utworów")

    if request.method == "POST":
        data = request.get_json()
        if data and data.get('get_recommendations'):
            session["show_recommendations"] = True
            return jsonify({'success': True})

    random_tracks_ids = session.get("random_tracks", [])
    total_tracks = session.get("total_tracks", 0)
    current_track_index = (
        request.args.get("current_track_index", type=int)
        or session.get("current_track_index", 0)
    )
    session["current_track_index"] = current_track_index

    if not random_tracks_ids:
        tracks_needed = TRACKS_TO_RATE - rated_tracks_count

        if tracks_needed > 0:
            random_tracks = _generate_random_tracks(user, rated_tracks, tracks_needed)

            if random_tracks:
                random_tracks_ids = [track.track_id for track in random_tracks]
                total_tracks = len(random_tracks)
                current_track_index = 0

                session["random_tracks"] = random_tracks_ids
                session["total_tracks"] = total_tracks
                session["current_track_index"] = current_track_index

                logging.info(f"Wygenerowano listę {total_tracks} utworów dla user_id={user_id}")
            else:
                flash("No more tracks to rate.", "info")
        else:
            flash("You have rated the maximum number of songs!", "info")

    track = None
    existing_rating = None
    if not show_recommendations and random_tracks_ids and current_track_index < total_tracks:
        track_id = random_tracks_ids[current_track_index]
        track = Track.query.get(track_id)

        if track:
            existing_rating = Rating.query.filter_by(
                user_id=user_id, track_id=track.track_id
            ).first()
            logging.info(
                f"Wyświetlany utwór #{current_track_index + 1}/{total_tracks}: "
                f"'{track.track_name}' (gatunek: {track.track_genre})"
            )
        else:
            logging.error(f"Nie znaleziono utworu o ID {track_id}")

    collaborative_recs = []
    content_based_recs = []
    hybrid_recs = []

    if show_recommendations:
        user_count = User.query.count()
        tracks = Track.query.all()
        content_based_recs, collaborative_recs, hybrid_recs = _generate_recommendations(
            user_id, user_count, tracks
        )

    is_at_milestone = rated_tracks_count in MILESTONE_RATINGS
    show_get_recommendations = is_at_milestone and not show_recommendations and not return_to_rating
    next_milestone = _calculate_next_milestone(rated_tracks_count)

    logging.debug(
        f"Stan: oceniono={rated_tracks_count}, milestone={is_at_milestone}, "
        f"show_recs={show_recommendations}, index={current_track_index}/{total_tracks}"
    )

    return render_template(
        "recommendations.html",
        track=track,
        existing_rating=existing_rating,
        current_track_index=current_track_index,
        total_tracks=total_tracks,
        rated_tracks_count=rated_tracks_count,
        tracks_to_rate=TRACKS_TO_RATE,
        next_milestone=next_milestone,
        show_recommendations=show_recommendations,
        show_get_recommendations=show_get_recommendations,
        show_rate_more_songs_button=show_recommendations and is_at_milestone,
        collaborative_recommendations=collaborative_recs,
        content_based_recommendations=content_based_recs,
        hybrid_recommendations=hybrid_recs,
    )


@bp.route("/rate_track", methods=["POST"])
def rate_track():
    """
    Zapisuje ocenę utworu przez użytkownika.

    Po zapisaniu sprawdza, czy osiągnięto milestone. Jeśli tak, zatrzymuje
    proces oceniania. W przeciwnym razie przekierowuje do następnego utworu.

    Returns:
        JSON z informacją o sukcesie i opcjonalnym URL przekierowania.
    """

    user_id = session.get("user_id")
    if not user_id:
        logging.warning("Próba oceny utworu przez niezalogowanego użytkownika")
        return jsonify({"success": False, "message": "You must be logged in."}), 401

    track_id = request.form.get("track_id")
    rating_value = request.form.get("rating")

    existing_rating = Rating.query.filter_by(user_id=user_id, track_id=track_id).first()

    if existing_rating:
        existing_rating.rating = rating_value
        logging.debug(f"Aktualizacja oceny: {rating_value}")
    else:
        db.session.add(Rating(user_id=user_id, track_id=track_id, rating=rating_value))
        logging.debug(f"Nowa ocena: {rating_value}")

    try:
        db.session.commit()

        current_track_index = session.get("current_track_index", 0)
        rated_count = Rating.query.filter_by(user_id=user_id).count()

        if rated_count in MILESTONE_RATINGS:
            logging.debug(f"Osiągnięto milestone: {rated_count} ocen")
            return jsonify({"success": True, "message": "Rating saved successfully."}), 200

        next_track_index = current_track_index + 1
        logging.debug(f"Przekierowanie do utworu #{next_track_index}")

        return jsonify({
            "success": True,
            "message": "Rating saved successfully.",
            "redirect": url_for('main.recommendations', current_track_index=next_track_index)
        })

    except Exception as e:
        logging.error(f"Błąd zapisu oceny: {e}")
        db.session.rollback()
        return jsonify({"success": False, "message": f"Database error: {e}"}), 500


@bp.route('/submit_feedback', methods=['POST'])
def submit_feedback():
    """
    Zapisuje opinię użytkownika o jakości rekomendacji.

    Zapisuje zarówno ocenę satysfakcji (1–5) jak i powiązane metryki
    algorytmu (precision, recall, MAP, NDCG) dla różnych wartości K.

    Returns:
        JSON z informacją o sukcesie operacji.
    """
    user_id = session.get("user_id")
    if not user_id:
        return jsonify({"success": False, "message": "You must be logged in."}), 401

    algorithm = request.form.get("algorithm")
    satisfaction = request.form.get("satisfaction", type=int)

    if not algorithm or satisfaction is None:
        return jsonify({"success": False, "message": "Invalid data provided."}), 400

    metrics_map = {
        'content_based': 'cbf_metrics',
        'collaborative': 'cf_metrics',
        'hybrid': 'hybrid_metrics',
    }
    metrics_key = metrics_map.get(algorithm)
    metrics_all_k = session.get(metrics_key, {})
    tracks_rated = Rating.query.filter_by(user_id=user_id).count()

    logging.debug(f"Feedback: user={user_id}, algo={algorithm}, satisfaction={satisfaction}")

    try:
        for k, metrics in metrics_all_k.items():
            existing = Metrics.query.filter_by(
                user_id=user_id,
                algorithm=algorithm,
                tracks_rated=tracks_rated,
                k=int(k)
            ).first()

            if existing:
                existing.satisfaction = satisfaction
            else:
                db.session.add(Metrics(
                    user_id=user_id,
                    algorithm=algorithm,
                    tracks_rated=tracks_rated,
                    k=int(k),
                    precision=metrics.get('precision'),
                    recall=metrics.get('recall'),
                    map=metrics.get('map'),
                    ndcg=metrics.get('ndcg'),
                    satisfaction=satisfaction
                ))

        db.session.commit()
        logging.info(f"Zapisano feedback dla {algorithm} (user_id={user_id})")

        return jsonify({"success": True, "message": "Thank you for your feedback!"}), 200

    except Exception as e:
        db.session.rollback()
        logging.error(f"Błąd zapisu feedback: {e}")
        return jsonify({"success": False, "message": f"Database error: {e}"}), 500




# ============================================================================
# ENDPOINTY - IMPORT DANYCH (ADMINISTRACYJNY)
# ============================================================================

@bp.route("/import_data")
def import_data():
    """
    Importuje dane utworów z pliku CSV do bazy danych.

    Endpoint administracyjny do jednorazowego załadowania danych.
    Pomija duplikaty i obsługuje błędy konwersji typów.

    Returns:
        str: Podsumowanie importu (liczba zaimportowanych, pominiętych, błędów).
    """
    csv_file = "spotify_data.csv"

    try:
        df = pd.read_csv(csv_file)
        logging.info(f"Wczytano {len(df)} wierszy z {csv_file}")

        imported_count = 0
        skipped_count = 0
        error_count = 0

        for index, row in df.iterrows():
            try:
                track_id = str(row["track_id"]).strip()

                if Track.query.filter_by(track_id=track_id).first():
                    skipped_count += 1
                    continue

                popularity = int(float(row["popularity"])) if pd.notna(row["popularity"]) else 0
                key = int(float(row["key"])) if pd.notna(row["key"]) else 0
                mode = int(float(row["mode"])) if pd.notna(row["mode"]) else 0

                db.session.add(Track(
                    track_id=track_id,
                    track_name=row["track_name"],
                    artists=row["artists"],
                    popularity=popularity,
                    explicit=bool(row["explicit"]),
                    track_genre=row["track_genre"],
                    danceability=float(row["danceability"]),
                    energy=float(row["energy"]),
                    key=key,
                    loudness=float(row["loudness"]),
                    mode=mode,
                    speechiness=float(row["speechiness"]),
                    acousticness=float(row["acousticness"]),
                    instrumentalness=float(row["instrumentalness"]),
                    liveness=float(row["liveness"]),
                    valence=float(row["valence"]),
                    tempo=float(row["tempo"]),
                    track_URI=row["track_URI"]
                ))
                imported_count += 1

            except Exception as e:
                logging.error(f"Błąd importu wiersza {index}: {e}")
                db.session.rollback()
                error_count += 1

        db.session.commit()

        message = (
            f"Import zakończony! "
            f"Zaimportowano: {imported_count}, "
            f"Pominięto: {skipped_count}, "
            f"Błędy: {error_count}"
        )
        logging.info(message)
        return message

    except FileNotFoundError:
        return f"File not found: {csv_file}"
    except Exception as e:
        logging.error(f"Błąd odczytu CSV: {e}")
        return f"Error reading CSV file: {e}"